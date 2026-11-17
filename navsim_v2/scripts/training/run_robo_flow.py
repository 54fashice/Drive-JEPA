"""Frozen-source preflight, fresh 20-epoch training and automatic full navtest."""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def run_logged(command, log, cwd):
    print('Running', json.dumps(command), 'log', str(log), flush=True)
    with log.open('w') as stream:
        subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def selected_checkpoint(directory, epochs):
    import torch
    paths = list((directory/'checkpoints').glob('best_epoch=*.ckpt'))
    if len(paths) != 1:
        raise RuntimeError(f'Expected exactly one best checkpoint: {paths}')
    last = torch.load(directory/'checkpoints/last.ckpt', map_location='cpu', mmap=True, weights_only=False)
    if last['epoch'] != epochs-1:
        raise RuntimeError('Requested training epochs not completed')
    del last
    payload = torch.load(paths[0], map_location='cpu', mmap=True, weights_only=False)
    score = None
    for callback in payload['callbacks'].values():
        if isinstance(callback, dict) and callback.get('monitor') == 'val/score_epoch':
            score = float(callback['best_model_score'])
    if score is None or not math.isfinite(score):
        raise RuntimeError('Missing finite validation score')
    result = dict(checkpoint=str(paths[0]), best_epoch_zero_based=int(payload['epoch']),
                  validation_score=score, validation_score_percent=score*100)
    del payload
    with (directory/'csv/version_0/metrics.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row.get('val/score_epoch') and int(float(row['epoch'])) == result['best_epoch_zero_based']:
                result['best_epoch_metrics'] = {k: float(v) for k,v in row.items() if k.startswith('val/') and v}
    write_json(directory/'best_checkpoint.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    run = args.run_dir.resolve()
    if (run/'pipeline_status.json').exists():
        raise RuntimeError('Refusing to overwrite a previous run')
    run.mkdir(parents=True, exist_ok=True)
    state = dict(phase='source_verification', started_at=now(), epochs=20,
        batch_size_per_gpu=32, world_size=2, workers_per_gpu=16, prefetch_factor=1,
        initialization='Merged-three-dataset encoder only; all predictor/planner modules freshly initialized',
        safety_stage=False, test_set_scheduled=not args.preflight_only, test_set_evaluated=False,
        baseline_commit='840530e', architecture='RoboJEPA + FlowR2A + World4Scorer + conservative CLOVER',
        precision='16-mixed backbone; BF16 flow', pretrained_predictor_loaded=False)
    def report(phase):
        state.update(phase=phase, updated_at=now())
        write_json(run/'pipeline_status.json', state)
    try:
        report('source_verification')
        pretrained = Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/vitl_merge_3dataset_e50.pt'
        pretrain_hash = digest(pretrained)
        if pretrain_hash != '4649182770ef68f84a001780c6579435345948fd80f186fa3616ab078ced668f':
            raise RuntimeError('Unexpected encoder initialization file')
        state['pretrained_checkpoint'] = str(pretrained)
        provenance = json.loads((root/'navsim_v2/navsim/agents/drive_jepa_perception_based/robo_flow/vendor/provenance.json').read_text())
        for package in provenance.values():
            for entry in package['files'].values():
                if digest(root/entry['destination']) != entry['vendored_sha256']:
                    raise RuntimeError('Vendored official module changed')
            extracted = package.get('extracted_methods')
            if extracted and digest(root/extracted['file']) != extracted['sha256']:
                raise RuntimeError('Extracted official methods changed')
        asset = root/'navsim_v2/data/8192.npy'
        if digest(asset) != 'cc44a31e75a53406db59f026f0358de97931e726f10254542f98d2a87a38ad35':
            raise RuntimeError('Unexpected trajectory vocabulary')
        hashes = {}
        for folder in ('navsim_v2/navsim', 'navsim_v2/scripts', 'navsim_v2/vjepa2'):
            for source in sorted((root/folder).rglob('*')):
                if not source.is_file() or {'.git','__pycache__'}.intersection(source.parts):
                    continue
                if source.suffix not in ('.py','.sh','.yaml','.json') and source.name not in ('LICENSE','NOTICE'):
                    continue
                relative = source.relative_to(root)
                target = run/'code/source'/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                hashes[str(relative)] = digest(target)
        frozen = run/'code/source/navsim_v2'
        (frozen/'data').symlink_to(root/'navsim_v2/data', target_is_directory=True)
        write_json(run/'code/manifest.json', dict(source_sha256=hashes,
            pretrained_checkpoint_sha256=pretrain_hash, vocabulary_sha256=digest(asset), provenance=provenance))
        state['execution_code'] = str(frozen)
        os.environ.update(TORCHINDUCTOR_CACHE_DIR='/tmp/drive_jepa_inductor', OMP_NUM_THREADS='4',
                          OPENBLAS_NUM_THREADS='1', WANDB_MODE='offline', PYTHONUNBUFFERED='1',
                          NAVSIM_DEVKIT_ROOT=str(frozen), PYTHONPATH=f'{frozen}:{frozen / "vjepa2"}')
        import torch
        if torch.cuda.device_count() != 2:
            raise RuntimeError('This experiment requires two visible GPUs')
        # Parent does not initialize CUDA, so both training ranks own their devices.
        checks = run/'checks'; checks.mkdir()
        report('unit_checks')
        run_logged([sys.executable, '-m', 'unittest', 'navsim.test.test_robo_flow',
                    'navsim.test.test_outcome_clover',
                    'navsim.test.test_single_step_rope_ego_mlp', '-v'], checks/'unit.log', frozen)
        common = ['bash', str(frozen/'scripts/training/train_robo_flow.sh'),
                  'trainer.params.num_sanity_val_steps=0', '+trainer.params.enable_progress_bar=false',
                  '++trainer.params.log_every_n_steps=10']
        report('ddp_preflight')
        directory = checks/'ddp'; directory.mkdir()
        run_logged(common + [f'output_dir={directory}', 'trainer.params.max_epochs=1',
                    'trainer.params.limit_train_batches=2', 'trainer.params.limit_val_batches=2',
                    'agent.config.distill_warmup_epochs=0', 'agent.config.distill_ramp_epochs=1',
                    '++trainer.params.log_every_n_steps=1'], directory/'console.log', frozen)
        preflight = selected_checkpoint(directory, 1)
        run_logged([sys.executable, str(frozen/'scripts/test_robo_flow_reload.py'),
                    '--checkpoint', preflight['checkpoint']], checks/'reload.log', frozen)
        state['preflight'] = preflight
        for checkpoint in (directory/'checkpoints').glob('*.ckpt'):
            checkpoint.unlink()
        state['preflight_weights_deleted'] = True
        if args.preflight_only:
            report('preflight_completed')
            return
        report('training')
        directory = run/'joint'; directory.mkdir()
        command = common + [f'output_dir={directory}', f'experiment_name=robo_flow/{run.name}/joint']
        write_json(directory/'command.json', dict(command=command))
        run_logged(command, directory/'console.log', frozen)
        state['result'] = selected_checkpoint(directory, 20)
        state['training_completed_at'] = now()
        for name, checksum in hashes.items():
            if digest(run/'code/source'/name) != checksum:
                raise RuntimeError(f'Frozen source changed: {name}')
        report('navtest')
        evaluation = run/'navtest'; evaluation.mkdir()
        os.environ.update(ROBO_FLOW_CHECKPOINT=state['result']['checkpoint'], CUDA_VISIBLE_DEVICES='0')
        data = Path(os.environ['OPENSCENE_DATA_ROOT'])
        command = ['bash', str(frozen/'scripts/evaluation/eval_robo_flow.sh'),
                   f'output_dir={evaluation}', f'navsim_log_path={data / "test_navsim_logs/test"}',
                   f'sensor_blobs_path={data / "test_sensor_blobs/test"}']
        write_json(evaluation/'command.json', dict(command=command))
        run_logged(command, evaluation/'console.log', frozen)
        summaries = list(evaluation.glob('*_summary.csv'))
        if len(summaries) != 1:
            raise RuntimeError('Missing unique full navtest summary')
        with summaries[0].open() as stream:
            rows = list(csv.DictReader(stream))
        if (len(rows) != 1 or int(rows[0]['num_total_scenarios']) != 12146
                or int(rows[0]['num_successful_scenarios']) != 12146
                or int(rows[0]['num_failed_scenarios']) != 0
                or not math.isfinite(float(rows[0]['average_score_valid_only']))):
            raise RuntimeError('Incomplete or invalid navtest')
        state.update(navtest_result=rows[0], test_set_evaluated=True, completed_at=now())
        report('completed')
    except Exception as error:
        state.update(failed_phase=state['phase'], error=repr(error))
        report('failed')
        raise


if __name__ == '__main__':
    main()

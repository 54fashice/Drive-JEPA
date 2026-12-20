"""Freeze the implemented system, train once, then evaluate both official-v2.2 modes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime,timezone


def checksum(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--preflight-checkpoint',type=Path,required=True,
                   help='Completed two-rank real-data preflight checkpoint, reloaded before training')
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args();root=Path(__file__).resolve().parents[3];out=a.run_dir.resolve()
    if (out/'pipeline_status.json').exists():raise FileExistsError('Refusing to overwrite an existing experiment')
    out.mkdir(parents=True,exist_ok=True)
    state=dict(architecture='Factorized retrieval + outcome-conditioned ECFR + shared outcome verification + causal planning memory',
               epochs=a.epochs,batch_per_gpu=32,world_size=2,workers_per_gpu=16,prefetch_factor=1,
               initialization='merged-three-dataset encoder only',pretrained_planner=False,
               baseline_native_EPDMS=91.46036089502527,baseline_inertial_EPDMS=92.04885418711984)
    def status(phase,**extra):
        state.update(phase=phase,updated_at=datetime.now(timezone.utc).isoformat(),**extra)
        temp=out/'pipeline_status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(out/'pipeline_status.json')
    def run(command,log,cwd,env):
        print('RUN',list(map(str,command)),flush=True)
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as f:subprocess.run(list(map(str,command)),cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        status('freeze_and_verify')
        pretrained=Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/vitl_merge_3dataset_e50.pt'
        digest=checksum(pretrained)
        if digest!='4649182770ef68f84a001780c6579435345948fd80f186fa3616ab078ced668f':raise ValueError('Unexpected encoder initialization')
        # Fixed reference assets are shared with the frozen source, but are
        # verified before training and again before final evaluation.
        import importlib.util
        spec=importlib.util.spec_from_file_location('outcome_setup',root/'navsim_v2/scripts/setup_outcome_planner.py')
        setup=importlib.util.module_from_spec(spec);spec.loader.exec_module(setup)
        assets={str(root/'navsim_v2/data/sparsedrive'/name):digest for name,digest in setup.ASSETS.items()}
        for name,expected in assets.items():
            if checksum(Path(name))!=expected:raise ValueError(f'Unexpected trajectory asset: {name}')
        frozen=out/'code/source';hashes={}
        extensions={'.py','.sh','.yaml','.json','.so','.cpp','.cu','.h'}
        for name in ('navsim_v2/navsim','navsim_v2/scripts','navsim_v2/vjepa2'):
            for current,dirs,files in os.walk(root/name):
                dirs[:]=[d for d in dirs if d not in ('.git','__pycache__','build')]
                for filename in files:
                    source=Path(current)/filename
                    if source.suffix not in extensions and filename not in ('LICENSE','NOTICE'):continue
                    relative=source.relative_to(root);destination=frozen/relative
                    destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
                    hashes[str(relative)]=checksum(destination)
        source=frozen/'navsim_v2';(source/'data').symlink_to(root/'navsim_v2/data',target_is_directory=True)
        (out/'code/manifest.json').write_text(json.dumps(dict(sources_sha256=hashes,pretrained_sha256=digest,
                    assets_sha256=assets,history_index_sha256=checksum(Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/outcome_planner_history.json')),indent=2)+'\n')
        env=dict(os.environ);env.update(PYTHONPATH=f'{source}:{source/"vjepa2"}',NAVSIM_DEVKIT_ROOT=str(source),
                    OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',WANDB_MODE='offline',PYTHONUNBUFFERED='1')
        status('strict_preflight_reload',execution_source=str(source))
        run([sys.executable,source/'scripts/test_outcome_planner_reload.py','--checkpoint',a.preflight_checkpoint],out/'checks/reload.log',source,env)
        run([sys.executable,'-m','unittest','navsim.test.test_outcome_planner','-v'],out/'checks/unit.log',source,env)
        # The checkpoint above is ONLY validated. It is never passed to training.
        if a.preflight_only:status('preflight_completed');return
        status('training')
        joint=out/'joint';joint.mkdir()
        command=['bash',source/'scripts/training/train_outcome_planner.sh',f'output_dir={joint}',
                 f'trainer.params.max_epochs={a.epochs}','trainer.params.num_sanity_val_steps=0',
                 '+trainer.params.enable_progress_bar=false','++trainer.params.log_every_n_steps=10']
        (joint/'command.json').write_text(json.dumps(list(map(str,command)),indent=2))
        run(command,joint/'console.log',source,env)
        import torch
        best=list((joint/'checkpoints').glob('best_epoch=*.ckpt'))
        if len(best)!=1:raise ValueError(f'Expected one validation-selected best checkpoint: {best}')
        payload=torch.load(joint/'checkpoints/last.ckpt',map_location='cpu',mmap=True,weights_only=False)
        if payload['epoch']!=a.epochs-1:raise ValueError('Full training has not completed')
        del payload
        payload=torch.load(best[0],map_location='cpu',mmap=True,weights_only=False)
        score=next(float(v['best_model_score']) for v in payload['callbacks'].values() if isinstance(v,dict) and v.get('monitor')=='val/score_epoch')
        result=dict(checkpoint=str(best[0]),epoch_zero_based=int(payload['epoch']),validation_score=score)
        del payload
        (out/'best_checkpoint.json').write_text(json.dumps(result,indent=2)+'\n')
        for relative,digest in hashes.items():
            if checksum(frozen/relative)!=digest:raise ValueError(f'Frozen source changed: {relative}')
        for name,expected in assets.items():
            if checksum(Path(name))!=expected:raise ValueError(f'Trajectory asset changed: {name}')
        status('official_v22_evaluation',best=result)
        run([sys.executable,source/'scripts/evaluation/score_outcome_planner_v22.py','--checkpoint',best[0],
             '--out',out/'navtest_v22'],out/'navtest_v22/pipeline.log',source,env)
        scores=json.loads((out/'navtest_v22/results.json').read_text())
        status('completed',test_results=scores)
    except BaseException as error:
        status('failed',error=repr(error));raise


if __name__=='__main__':main()

"""Resume an interrupted frozen-source experiment and retain final v2.2 scoring."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--precision',choices=('bf16-mixed','16-mixed'),default='bf16-mixed')
    args=p.parse_args();r=args.run_dir.resolve();recovery=r/'recovery_bf16'
    verification=json.loads((recovery/'validation.json').read_text())
    if not verification['real_images_and_simulation'] or len(verification['steps'])<3:
        raise ValueError('Require three real forward/backward recovery checks first')
    state=json.loads((r/'pipeline_status.json').read_text())
    if state['phase']!='failed':raise ValueError('Only resume an interrupted run')
    (recovery/'previous_pipeline_status.json').write_text(json.dumps(state,indent=2)+'\n')
    def status(phase,**kwargs):
        state.update(phase=phase,updated_at=datetime.now(timezone.utc).isoformat(),**kwargs)
        temporary=r/'pipeline_status.tmp';temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(r/'pipeline_status.json')
    def run(command,log,source,env):
        with log.open('w') as f:subprocess.run(list(map(str,command)),cwd=source,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        source=Path(state['execution_source'])
        manifest=json.loads((r/'code/manifest.json').read_text())
        for relative,expected in manifest['sources_sha256'].items():
            if digest(r/'code/source'/relative)!=expected:raise ValueError(f'Frozen source modified: {relative}')
        # Preserve the exact recovery point. The source/architecture remain frozen;
        # the precision override is explicit and stored with the resumed command.
        checkpoint=r/'joint/checkpoints/last.ckpt'
        saved=recovery/'epoch12_last.ckpt'
        status('preparing_numerical_recovery')
        if not saved.exists():shutil.copy2(checkpoint,saved)
        import torch
        torch.set_num_threads(4)
        payload=torch.load(saved,map_location='cpu',mmap=True,weights_only=False)
        bad=[k for k,v in payload['state_dict'].items() if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all()]
        if bad:raise ValueError(f'Nonfinite checkpoint parameters: {bad}')
        for group in payload['optimizer_states']:
            for entry in group['state'].values():
                if any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in entry.values()):raise ValueError('Nonfinite optimizer state')
        info=dict(resume_checkpoint=str(saved),completed_epoch_zero_based=int(payload['epoch']),
                  resumed_global_step=int(payload['global_step']),precision_before='16-mixed',precision_after=args.precision,
                  optimizer_restored=True,architecture_changed=False)
        del payload
        env=dict(os.environ);env.update(PYTHONPATH=f'{source}:{source/"vjepa2"}',NAVSIM_DEVKIT_ROOT=str(source),
                    OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',WANDB_MODE='offline',PYTHONUNBUFFERED='1')
        command=['bash',source/'scripts/training/train_outcome_planner.sh',f'output_dir={r/"joint"}',
                 'trainer.params.max_epochs=20','trainer.params.num_sanity_val_steps=0',
                 '+trainer.params.enable_progress_bar=false','++trainer.params.log_every_n_steps=10',
                 f'trainer.params.precision={args.precision}',f'resume_ckpt_path={saved}']
        (recovery/'command.json').write_text(json.dumps(list(map(str,command)),indent=2)+'\n')
        state['previous_error']=state.pop('error',None)
        status('training',numerical_recovery=info)
        run(command,recovery/'training.log',source,env)
        payload=torch.load(r/'joint/checkpoints/last.ckpt',map_location='cpu',mmap=True,weights_only=False)
        if payload['epoch']!=19:raise ValueError('Training stopped before requested epoch 20')
        del payload
        candidates=[]
        for ckpt in (r/'joint/checkpoints').glob('best_epoch=*.ckpt'):
            payload=torch.load(ckpt,map_location='cpu',mmap=True,weights_only=False)
            score=next(float(v['best_model_score']) for v in payload['callbacks'].values() if isinstance(v,dict) and v.get('monitor')=='val/score_epoch')
            candidates.append(dict(checkpoint=str(ckpt),epoch_zero_based=int(payload['epoch']),validation_score=score));del payload
        if not candidates:raise ValueError('No validation-selected checkpoint')
        best=max(candidates,key=lambda x:x['validation_score'])
        (r/'best_checkpoint.json').write_text(json.dumps(best,indent=2)+'\n')
        status('official_v22_evaluation',best=best)
        evaluation=r/'navtest_v22';evaluation.mkdir(exist_ok=True)
        run([sys.executable,source/'scripts/evaluation/score_outcome_planner_v22.py','--checkpoint',best['checkpoint'],'--out',evaluation],evaluation/'pipeline.log',source,env)
        status('completed',test_results=json.loads((evaluation/'results.json').read_text()))
    except BaseException as error:
        status('failed',error=repr(error));raise


if __name__=='__main__':main()

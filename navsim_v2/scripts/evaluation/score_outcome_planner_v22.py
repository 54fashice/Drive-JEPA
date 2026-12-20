"""Two independent online exports, then pinned official NAVSIM-v2.2 scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys


def run(command,log,cwd,env):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as f:subprocess.run(list(map(str,command)),cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--official-devkit',type=Path,default=Path('/workspace/Drive-JEPA/exp/navsim_v22/2026.11.17.official_w4s/official'))
    p.add_argument('--export-shards',type=int,default=2);p.add_argument('--score-shards',type=int,default=8)
    a=p.parse_args();root=Path(__file__).resolve().parents[2];a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    script=a.official_devkit/'navsim/planning/script'
    for name in ('score_one_stage_shard.py','score_one_stage_aggregate.py'):
        if not (script/name).is_file():raise FileNotFoundError(f'Use the previously verified pinned NAVSIM-v2.2 scoring bundle: {script/name}')
    results={}
    for mode in ('native','inertial'):
        directory=a.out/mode;directory.mkdir(exist_ok=True)
        def export(shard):
            env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']=str(shard%2)
            run([sys.executable,root/'scripts/evaluation/export_outcome_planner.py','--checkpoint',a.checkpoint,
                 '--out',directory,'--mode',mode,'--shard',shard,'--shards',a.export_shards],
                 directory/f'export_{shard}.log',root,env)
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(export,range(a.export_shards)))
        predictions={}
        for shard in range(a.export_shards):
            with (directory/f'shard_{shard}.pkl').open('rb') as f:part=pickle.load(f)
            if set(part)&set(predictions):raise ValueError('Duplicate exported scenes')
            predictions.update(part)
        if len(predictions)!=12146:raise ValueError(f'Incomplete navtest export: {len(predictions)}/12146')
        submission=directory/'submission.pkl'
        with submission.open('wb') as f:pickle.dump(dict(predictions=[predictions],first_stage_predictions=[predictions]),f,protocol=4)
        env=dict(os.environ);env.update(PYTHONPATH=str(a.official_devkit),NAVSIM_DEVKIT_ROOT=str(a.official_devkit),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        scoring=directory/'official_score';scoring.mkdir(exist_ok=True)
        common=[f'experiment_name=outcome_planner_{mode}','traffic_agents=non_reactive',
                f'metric_cache_path={os.environ["NAVSIM_EXP_ROOT"]}/Drive-JEPA-cache/metric_cache_v2',
                f'output_dir={scoring}','navsim_log_path=/workspace/navsim-data/test_navsim_logs/test',
                'original_sensor_path=/workspace/navsim-data/test_sensor_blobs/test',f'+submission_file_path={submission}']
        def score(shard):
            run([sys.executable,script/'score_one_stage_shard.py',*common,f'+shard_idx={shard}',f'+shard_count={a.score_shards}'],scoring/f'shard_{shard}.log',script,env)
        with ThreadPoolExecutor(max_workers=a.score_shards) as pool:list(pool.map(score,range(a.score_shards)))
        run([sys.executable,script/'score_one_stage_aggregate.py',*common,f'+rows_glob={scoring}/shard_*.pkl'],scoring/'aggregate.log',script,env)
        files=sorted(scoring.glob('*.csv'))
        rows=list(csv.DictReader(files[-1].open()));scenes=[r for r in rows if len(r['token'])==16]
        if len(scenes)!=12146 or {r['token'] for r in scenes}!=set(predictions) or not all(r['valid'].lower()=='true' for r in scenes):
            raise ValueError('Official evaluator reported missing/failed scenes')
        average=next(r for r in rows if r['token']=='average_all_frames')
        results[mode]=dict(count=len(scenes),EPDMS=100*float(average['score']),csv=str(files[-1]),metrics=average)
        (a.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        print(mode,results[mode]['EPDMS'],flush=True)


if __name__=='__main__':main()

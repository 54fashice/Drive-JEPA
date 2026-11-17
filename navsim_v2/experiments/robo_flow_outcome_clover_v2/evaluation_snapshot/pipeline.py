"""Frozen inference, official W4S reranking and unmodified NAVSIM v2.2 scoring."""
import concurrent.futures,csv,hashlib,json,os,pickle,subprocess,sys,time
from pathlib import Path
W=Path(os.environ['W']);SOURCE=Path(os.environ['SOURCE']);OFFICIAL=W/'official';SCRIPT=OFFICIAL/'navsim/planning/script'
CURRENT=Path(os.environ['CURRENT']);BASE=Path(os.environ['BASE']);NS=8;EXPORT_SHARDS=4
MODELS={
 'current':dict(config=CURRENT/'navtest/code/hydra/config.yaml',checkpoint=CURRENT/'joint/checkpoints/best_epoch=18.ckpt',expected=CURRENT/'navtest/2026.11.12.13.43.56.csv',gpu='0'),
 'rope_ego':dict(config=BASE/'test_navtest_best17/2026.09.24.16.28.39/code/hydra/config.yaml',checkpoint=BASE/'checkpoints/best_epoch=17.ckpt',expected=BASE/'test_navtest_best17/2026.09.24.16.28.39/2026.09.24.19.24.52.csv',gpu='1')}

def status(**kwargs):
 temp=W/'status.json.tmp';temp.write_text(json.dumps(dict(updated=time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),**kwargs),indent=2));temp.replace(W/'status.json')

def run(cmd,log,env,cwd):
 log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
 print('RUN',str(log),flush=True)
 with log.open('w') as f:
  p=subprocess.run([str(c) for c in cmd],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=cwd)
 if p.returncode:raise RuntimeError(f'Command failed ({p.returncode}): {log}\n{log.read_text()[-5000:]}')

def parallel(jobs,workers):
 with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
  fs=[ex.submit(run,*j) for j in jobs]
  for f in concurrent.futures.as_completed(fs):f.result()

def env_for(source,gpu=''):
 e=dict(os.environ);e.update(PYTHONPATH=str(source)+(':'+str(source/'vjepa2') if source==SOURCE else ''),NAVSIM_DEVKIT_ROOT=str(source),CUDA_VISIBLE_DEVICES=gpu)
 return e

def score(name,tag,submission,env):
 d=W/name/f'score_{tag}';d.mkdir(parents=True,exist_ok=True)
 common=[f'experiment_name={name}_{tag}','traffic_agents=non_reactive',f'metric_cache_path={os.environ["CACHE"]}',f'output_dir={d}',
  'navsim_log_path=/workspace/navsim-data/test_navsim_logs/test','original_sensor_path=/workspace/navsim-data/test_sensor_blobs/test',f'+submission_file_path={submission}']
 parallel([([sys.executable,SCRIPT/'score_one_stage_shard.py',*common,f'+shard_idx={i}',f'+shard_count={NS}'],d/f'shard_{i}.log',env,SCRIPT) for i in range(NS)],NS)
 run([sys.executable,SCRIPT/'score_one_stage_aggregate.py',*common,f'+rows_glob={d}/shard_*.pkl'],d/'aggregate.log',env,SCRIPT)
 files=sorted(d.glob('*.csv'));assert files, d
 rows=list(csv.DictReader(files[-1].open()));scenes=[r for r in rows if len(r['token'])==16]
 expected={r['token'] for r in csv.DictReader(MODELS[name]['expected'].open()) if len(r['token'])==16}
 assert len(scenes)==len(expected)==12146
 assert {r['token'] for r in scenes}==expected
 assert all(r['valid'].lower()=='true' for r in scenes),f'Failed scene in {d}'
 avg=next(r for r in rows if r['token']=='average_all_frames')
 summary={'n':len(scenes),'valid':len(scenes),'EPDMS':100*float(avg['score']),'csv':str(files[-1]),'metrics':{k:100*float(v) for k,v in avg.items() if k not in ['','token','valid']}}
 (d/'summary.json').write_text(json.dumps(summary,indent=2));print('SCORE',name,tag,summary['EPDMS'],flush=True)
 return summary

def main():
 status(stage='export',state='running')
 jobs=[]
 for name,m in MODELS.items():
  (W/name).mkdir(exist_ok=True)
  for i in range(EXPORT_SHARDS):
   jobs.append(([sys.executable,W/'tools/export_pool.py','--config',m['config'],'--checkpoint',m['checkpoint'],'--out',W/name,'--shard',str(i),'--shards',str(EXPORT_SHARDS)],W/name/f'export_{i}.log',env_for(SOURCE,m['gpu']),SOURCE))
 parallel(jobs,8)
 for name,m in MODELS.items():
  run([sys.executable,W/'tools/merge_pool.py','--out',W/name,'--expected',m['expected']],W/name/'merge.log',env_for(SOURCE),SOURCE)
 official_env=env_for(OFFICIAL)
 results={}
 for name,m in MODELS.items():
  results[name]={};status(stage='official_native_score',model=name,state='running',results=results)
  results[name]['native']=score(name,'native',W/name/'sub_native.pkl',official_env)
  status(stage='candidate_lqr',model=name,state='running',results=results)
  parallel([([sys.executable,W/'tools/simulate_candidates.py','--pool',W/name/'pool.pkl','--metric-cache',os.environ['CACHE'],'--out-dir',W/name/'sims','--shard-idx',str(i),'--shard-count',str(NS)],W/name/f'sims/sim_{i}.log',official_env,SCRIPT) for i in range(NS)],NS)
  assert len(list((W/name/'sims').glob('shard_*.pkl')))==NS
  status(stage='official_rerank',model=name,state='running',results=results)
  run([sys.executable,W/'tools/rerank.py','--pool',W/name/'pool.pkl','--sims-dir',W/name/'sims','--out-dir',W/name/'subs'],W/name/'rerank.log',official_env,SCRIPT)
  for tag in ['lam0','lam1']:
   status(stage='official_score',model=name,arm=tag,state='running',results=results)
   results[name][tag]=score(name,tag,W/name/f'subs/sub_{tag}.pkl',official_env)
 (W/'results.json').write_text(json.dumps(results,indent=2));status(stage='complete',state='completed',results=results)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  status(stage='failed',state='failed',error=str(e));raise

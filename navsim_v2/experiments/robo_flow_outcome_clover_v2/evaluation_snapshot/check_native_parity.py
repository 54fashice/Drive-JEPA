import csv,json,os,pickle
from pathlib import Path
import numpy as np
np.bool=np.bool_
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
w=Path(os.environ['W']);current=Path(os.environ['CURRENT']);base=Path(os.environ['BASE'])
checks=[('current',current/'navtest/code/hydra/config.yaml',current/'navtest/2026.11.12.13.43.56.csv'),('rope_ego',base/'test_navtest_best17/2026.09.24.16.28.39/code/hydra/config.yaml',base/'test_navtest_best17/2026.09.24.16.28.39/2026.09.24.19.24.52.csv')]
report={}
for name,config,old_csv in checks:
 cfg=OmegaConf.load(config);sim=instantiate(cfg.simulator);scorer=instantiate(cfg.scorer)
 traffic=instantiate(cfg.traffic_agents_policy,sim.proposal_sampling);cache=MetricCacheLoader(Path(cfg.metric_cache_path))
 old={r['token']:r for r in csv.DictReader(old_csv.open())};pool={}
 for p in (w/f'smoke_{name}/logs').glob('*.pkl'):
  with p.open('rb') as f:pool.update(pickle.load(f))
 diffs=[]
 for token,e in pool.items():
  row,_=pdm_score(cache.get_from_token(token),Trajectory(e['native_trajectory']),sim.proposal_sampling,sim,scorer,traffic)
  vals=row.iloc[0]['weighted_metrics'].copy();weights=row.iloc[0]['weighted_metrics_array'].copy()
  ec=float(old[token]['two_frame_extended_comfort'] or 'nan');idx=WeightedMetricIndex.TWO_FRAME_EXTENDEND_COMFORT
  if np.isnan(ec):vals[idx]=0;weights[idx]=0
  else:vals[idx]=ec
  score=float(row.iloc[0]['multiplicative_metrics_prod']*(vals*weights).sum()/weights.sum())
  diffs.append(abs(score-float(old[token]['score'])))
 assert len(diffs)==4
 report[name]={'tested':len(diffs),'max_score_difference':max(diffs)}
 assert max(diffs)<1e-5,report
print(report,flush=True)
(w/'native_parity.json').write_text(json.dumps(report,indent=2))

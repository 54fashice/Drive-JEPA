import argparse,pickle,csv,json
from pathlib import Path
import numpy as np
from navsim.common.dataclasses import Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--expected',required=True);a=p.parse_args()
w=Path(a.out);pool={}
for path in sorted((w/'logs').glob('*.pkl')):
 with path.open('rb') as f:d=pickle.load(f)
 assert not (pool.keys()&d.keys()),path
 pool.update(d)
expected={r['token'] for r in csv.DictReader(open(a.expected)) if len(r['token'])==16}
assert set(pool)==expected,(len(pool),len(expected),len(expected-set(pool)))
samp=TrajectorySampling(num_poses=8,time_horizon=4.,interval_length=.5)
native={t:Trajectory(poses=e['native_trajectory'],trajectory_sampling=samp) for t,e in pool.items()}
for name,value in [('pool.pkl',pool),('sub_native.pkl',{'predictions':[native],'first_stage_predictions':[native]})]:
 with (w/name).open('wb') as f:pickle.dump(value,f,protocol=4)
print('MERGED',len(pool),flush=True)

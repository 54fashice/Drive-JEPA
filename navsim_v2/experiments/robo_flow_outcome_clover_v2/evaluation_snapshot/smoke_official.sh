#!/bin/bash
set -euo pipefail
source /workspace/Drive-JEPA/exp/navsim_v22/2026.11.17.official_w4s/tools/environment.sh
export PYTHONPATH=$W/official NAVSIM_DEVKIT_ROOT=$W/official CUDA_VISIBLE_DEVICES=
cd "$W/official/navsim/planning/script"
python - <<'PY'
import os,pickle
from pathlib import Path
w=Path(os.environ['W'])/'smoke_current'
d={}
for p in (w/'logs').glob('*.pkl'):
 with p.open('rb') as f:d.update(pickle.load(f))
assert len(d)==4
with (w/'pool.pkl').open('wb') as f:pickle.dump(d,f,protocol=4)
PY
python "$W/tools/simulate_candidates.py" --pool "$W/smoke_current/pool.pkl" --metric-cache "$CACHE" --out-dir "$W/smoke_current/sims" --shard-idx 0 --shard-count 1
python "$W/tools/rerank.py" --pool "$W/smoke_current/pool.pkl" --sims-dir "$W/smoke_current/sims" --out-dir "$W/smoke_current/subs"
for tag in lam0 lam1; do
 SD=$W/smoke_current/score_$tag
 python score_one_stage_shard.py experiment_name=smoke_v22 traffic_agents=non_reactive metric_cache_path="$CACHE" output_dir="$SD" "+submission_file_path=$W/smoke_current/subs/sub_$tag.pkl" +shard_idx=0 +shard_count=1
 python score_one_stage_aggregate.py experiment_name=smoke_v22 traffic_agents=non_reactive metric_cache_path="$CACHE" output_dir="$SD" "+rows_glob=$SD/shard_*.pkl" navsim_log_path=/workspace/navsim-data/test_navsim_logs/test original_sensor_path=/workspace/navsim-data/test_sensor_blobs/test
 done
python - <<'PY'
import csv,os,json
from pathlib import Path
w=Path(os.environ['W'])
for tag in ['lam0','lam1']:
 p=next((w/f'smoke_current/score_{tag}').glob('*.csv'))
 rows=[r for r in csv.DictReader(p.open()) if len(r['token'])==16]
 assert len(rows)==4 and all(r['valid'].lower()=='true' for r in rows)
(w/'smoke_passed.json').write_text(json.dumps({'official_v22':True,'candidate_lqr_consistency':True,'official_rerank':True,'scored_scenes_per_arm':4}))
print('OFFICIAL_SMOKE_PASSED',flush=True)
PY

"""Export causal online selections for official v2.2 one-stage scoring.

Each selection mode runs its own chronological rollout. A reranked previous
plan affects the next frame's neural context AND subsequent candidate pool.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import random
import numpy as np
np.bool=np.bool_
import torch
from hydra import compose,initialize_config_dir
from hydra.utils import instantiate
from navsim.common.dataloader import SceneLoader,MetricCacheLoader
from navsim.agents.drive_jepa_perception_based.score_module.compute_navsim_score import before_score_proposals


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('native','inertial','framewise'),required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(root/'navsim/planning/script/config/pdm_scoring'),version_base=None):
        cfg=compose(config_name='default_run_pdm_score',overrides=[
            'agent=drive_jepa_outcome_planner_agent','train_test_split=navtest',
            'experiment_name=export_outcome_planner',
            'navsim_log_path=/workspace/navsim-data/test_navsim_logs/test',
            'sensor_blobs_path=/workspace/navsim-data/test_sensor_blobs/test'])
    cfg.agent.checkpoint_path=a.checkpoint
    # Dataclass fields require + only in CLI Hydra; structured compose is complete here.
    agent=instantiate(cfg.agent)
    agent._config.evaluation_selection=a.mode
    agent.initialize();agent.cuda().eval()
    sensor=agent.get_sensor_config();sensor.cam_f0=[2,3]
    caches=MetricCacheLoader(Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/metric_cache_v2')
    filt=instantiate(cfg.train_test_split.scene_filter)
    logs=sorted(filt.log_names)[a.shard::a.shards]
    predictions={};count=0;history_calls=0
    for log in logs:
        filt.log_names=[log]
        loader=SceneLoader(data_path=Path(cfg.navsim_log_path),sensor_blobs_path=Path(cfg.sensor_blobs_path),
                           synthetic_scenes_path=Path(cfg.synthetic_scenes_path),scene_filter=filt,sensor_config=sensor)
        tokens=set(loader.tokens)&set(caches.tokens)
        meta={t:caches.get_from_token(t) for t in tokens}
        ordered=sorted(tokens,key=lambda t:(meta[t].timepoint.time_s,t))
        previous=None;last_time=None
        agent._previous_plan=None;agent._previous_time=None;agent._previous_log=None
        for token in ordered:
            cache=meta[token];dt=cache.timepoint.time_s-last_time if last_time is not None else 0.
            if abs(dt-.5)>.02:previous=None
            inp=loader.get_agent_input_from_token(token)
            # Match established fp32 test protocol; mixed precision is training only.
            trajectory=agent.compute_trajectory(inp,previous,cache,dt)
            history_calls+=int(previous is not None)
            if not np.isfinite(trajectory.poses).all():raise ValueError(f'Nonfinite plan {token}')
            predictions[token]=trajectory
            previous=before_score_proposals(cache,trajectory.poses[None],cache.ego_state)[1]
            last_time=cache.timepoint.time_s;count+=1
            if a.limit and count>=a.limit:break
        print(f'{a.mode}: {count} scenes after {log}',flush=True)
        if a.limit and count>=a.limit:break
    destination=a.out/f'shard_{a.shard}.pkl'
    with destination.open('wb') as f:pickle.dump(predictions,f,protocol=4)
    (a.out/f'shard_{a.shard}.json').write_text(json.dumps(dict(mode=a.mode,count=count,history_calls=history_calls,smoke=bool(a.limit)),indent=2))


if __name__=='__main__':main()

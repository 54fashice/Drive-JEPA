"""Export original singleton, causal inference and raw candidate pools; no oracle labels."""
import argparse, concurrent.futures, csv, json, os, pickle, random, time
from pathlib import Path
import numpy as np
np.bool = np.bool_
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.common.dataloader import SceneLoader, MetricCacheLoader
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array


def save(obj, path):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as f: pickle.dump(obj,f,protocol=4)
    temp.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--out',required=True);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args(); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(1)
    cfg=OmegaConf.load(a.config);cfg.agent.checkpoint_path=a.checkpoint
    agent=instantiate(cfg.agent);agent.initialize();agent.eval();agent.cuda()
    # Feature construction consumes observed history only; no future image targets.
    sensor=agent.get_sensor_config();sensor.cam_f0=[2,3]
    filt=instantiate(cfg.train_test_split.scene_filter)
    logs=sorted(filt.log_names)[a.shard::a.shards]
    cache=MetricCacheLoader(Path(cfg.metric_cache_path))
    simulator=instantiate(cfg.simulator)
    captured={}
    def capture(module,inputs,output):
        logits=output['pred_logit'][0,:,-1].float()
        captured.clear()
        captured.update(proposals=output['proposals'][0].detach().float().cpu().numpy(),
            pdm_score=torch.nn.functional.logsigmoid(logits).detach().cpu().numpy(),
            raw_prob=logits.sigmoid().detach().cpu().numpy(),
            native_score=output['pdm_score'][0].detach().float().cpu().numpy(),
            native_trajectory=output['trajectory'][0].detach().float().cpu().numpy())
    handle=agent._pad_model.register_forward_hook(capture)
    count=0;start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as load_pool:
        for log in logs:
            dest=out/'logs'/f'{log}.pkl'
            if dest.exists():
                with dest.open('rb') as f:count+=len(pickle.load(f))
                continue
            filt.log_names=[log]
            loader=SceneLoader(sensor_blobs_path=Path(cfg.sensor_blobs_path),data_path=Path(cfg.navsim_log_path),
                synthetic_scenes_path=Path(cfg.synthetic_scenes_path),scene_filter=filt,sensor_config=sensor)
            tokens=set(loader.tokens)&set(cache.tokens)
            meta={t:cache.get_from_token(t) for t in tokens}
            ordered=sorted(tokens,key=lambda t:(meta[t].timepoint.time_s,t))
            previous=None;previous_time=0.;pool={}
            futures={i:load_pool.submit(loader.get_agent_input_from_token,t) for i,t in enumerate(ordered[:4])}
            for i,t in enumerate(ordered):
                inp=futures.pop(i).result()
                if i+4<len(ordered):futures[i+4]=load_pool.submit(loader.get_agent_input_from_token,ordered[i+4])
                mc=meta[t];dt=mc.timepoint.time_s-previous_time
                if dt>0.55:previous=None
                trajectory=agent.compute_trajectory(inp,previous,mc,dt)
                e=dict(captured)
                chosen=int(e['pdm_score'].argmax())
                e['chosen_idx']=chosen;e['trajectory']=e['proposals'][chosen]
                assert np.allclose(e['native_trajectory'],trajectory.poses,rtol=0,atol=0)
                assert np.isfinite(e['proposals']).all() and np.isfinite(e['pdm_score']).all()
                e['log_name']=log;e['time_s']=float(mc.timepoint.time_s)
                pool[t]=e
                # Exactly the original evaluation's [reference, selected] LQR history.
                states=np.stack([get_trajectory_as_array(mc.trajectory,simulator.proposal_sampling,mc.ego_state.time_point),
                    get_trajectory_as_array(transform_trajectory(trajectory,mc.ego_state),simulator.proposal_sampling,mc.ego_state.time_point)])
                previous=simulator.simulate_proposals(states,mc.ego_state)[1]
                previous_time=mc.timepoint.time_s;count+=1
                if count%25==0:print(f'EXPORT shard={a.shard} count={count} elapsed={time.time()-start:.1f}s',flush=True)
                if a.limit and count>=a.limit:
                    save(pool,dest);print(f'EXPORT_SMOKE_DONE count={count}',flush=True);return
            save(pool,dest)
            (out/f'progress_{a.shard}.json').write_text(json.dumps({'count':count,'elapsed_seconds':time.time()-start,'last_log':log}))
    handle.remove();print(f'EXPORT_DONE shard={a.shard} count={count} elapsed={time.time()-start:.1f}s',flush=True)

if __name__=='__main__':main()

"""Real-image, real-simulator integration, gradient and checkpoint checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time
import torch
from torch.utils.data import default_collate
from navsim.agents.drive_jepa_perception_based.outcome_planner.agent import OutcomePlannerAgent
from navsim.agents.drive_jepa_perception_based.outcome_planner.config import OutcomePlannerConfig
from navsim.agents.drive_jepa_perception_based.robo_flow.agent import LazyMetricPaths
from navsim.agents.drive_jepa_perception_based.outcome_planner.history import CausalHistoryDataset
from navsim.planning.training.dataset import load_feature_target_from_pickle


def cuda(x):
    if torch.is_tensor(x):return x.cuda()
    if isinstance(x,dict):return {k:cuda(v) for k,v in x.items()}
    return x


def grad(module):
    values=[p.grad.float().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.


class CompleteTrainingGraph(torch.nn.Module):
    # Lightning DDP wraps training_step INCLUDING compute_loss. Matching that
    # boundary matters: the factual head is intentionally loss-only.
    def __init__(self,agent):
        super().__init__();self.agent=agent
    def forward(self,features,targets):
        prediction=self.agent(features)
        return prediction,self.agent.compute_loss(features,targets,prediction)


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--steps',type=int,default=3)
    p.add_argument('--checkpoint',default='')
    p.add_argument('--precision',choices=('float16','bfloat16'),default='float16')
    p.add_argument('--distributed',action='store_true')
    args=p.parse_args()
    rank=int(os.environ.get('LOCAL_RANK',0))
    if args.distributed:
        torch.cuda.set_device(rank)
        torch.distributed.init_process_group('nccl')
    torch.manual_seed(0);torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    cfg=OutcomePlannerConfig(history_dropout=0.)
    agent=OutcomePlannerAgent(cfg,1e-4,args.checkpoint or 'integration-only')
    if args.checkpoint:agent.initialize()
    amp_dtype=getattr(torch,args.precision)
    root=Path('/workspace/Drive-JEPA/exp/train_drive_jepa_perception_based_cache_v3_future4')
    mapping=LazyMetricPaths('/workspace/Drive-JEPA/exp/Drive-JEPA-cache/train_metric_cache_v2_pruned')
    index=json.loads(Path(cfg.history_index).read_text())['frames']
    pair=None
    for log in sorted(root.iterdir()):
        for sample in sorted(log.iterdir()):
            entry=index.get(sample.name)
            if entry and (log/entry['previous']/'pad_feature.gz').is_file() and sample.name in mapping.raw_paths and entry['previous'] in mapping.raw_paths:
                pair=(sample,entry);break
        if pair:break
    if pair is None:raise RuntimeError('No cached adjacent real scene')
    sample,entry=pair
    f=load_feature_target_from_pickle(sample/'pad_feature.gz');t=load_feature_target_from_pickle(sample/'pad_target.gz')
    previous=load_feature_target_from_pickle(sample.parent/entry['previous']/'pad_feature.gz')
    f['previous_features']={k:previous[k] for k in ('camera_feature_1','camera_feature_2','lidar2img','ego_status')}
    f['history_valid']=torch.tensor(True);f['previous_to_current']=torch.tensor(entry['previous_to_current'],dtype=torch.float32)
    t['previous_token']=entry['previous']
    agent.train_metric_cache_paths=agent.test_metric_cache_paths=mapping
    agent.persistent_pool=ProcessPoolExecutor(max_workers=4)
    features=cuda(default_collate([f]*args.batch_size));targets=cuda(default_collate([t]*args.batch_size))
    original=features['lidar2img'].clone()
    agent.cuda().train();model=agent._pad_model;model.training_epoch.fill_(6)
    forward=agent
    if args.distributed:
        forward=torch.nn.parallel.DistributedDataParallel(CompleteTrainingGraph(agent),device_ids=[rank],find_unused_parameters=True)
    optimizer=agent.get_optimizers()
    if args.checkpoint:
        payload=torch.load(args.checkpoint,map_location='cpu',mmap=True,weights_only=False)
        optimizer.load_state_dict(payload['optimizer_states'][0]);del payload
    scaler=torch.amp.GradScaler('cuda',init_scale=1,enabled=amp_dtype==torch.float16)
    calls=[];hook=model._backbone.target_encoder.register_forward_pre_hook(lambda *a:calls.append(True))
    groups=dict(encoder=model._backbone.img_backbone,world=model._backbone.predictor,
                retriever=model.retriever,scorer=model.scorer,repair=model.refiner,
                history=model.scorer.history_encoder,temporal=model.scorer.temporal_head,
                visual=model.scorer.future_predictor.realized_head)
    steps=[];torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        started=time.perf_counter();optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=amp_dtype):
            if args.distributed:
                prediction,losses=forward(features,targets)
            else:
                prediction=forward(features)
                losses=agent.compute_loss(features,targets,prediction)
        assert prediction['proposals'].shape==(args.batch_size,64,8,3)
        values={k:float(v.detach()) if torch.is_tensor(v) else float(v) for k,v in losses.items()}
        assert all(torch.isfinite(torch.tensor(v)) for v in values.values()),values
        scaler.scale(losses['loss']).backward();scaler.unscale_(optimizer)
        gradients={k:grad(v) for k,v in groups.items()}
        assert all(0<v<float('inf') for v in gradients.values()),gradients
        bad=[k for k,v in agent.named_parameters() if v.grad is not None and not torch.isfinite(v.grad).all()]
        assert not bad,bad
        assert all(v.grad is None for v in model._backbone.target_encoder.parameters())
        torch.nn.utils.clip_grad_norm_(agent.parameters(),1.)
        scaler.step(optimizer);scaler.update();agent.update_target_encoder_ema()
        torch.cuda.synchronize()
        steps.append(dict(step=step,seconds=time.perf_counter()-started,losses=values,gradients=gradients))
        print(json.dumps(steps[-1]),flush=True)
        del prediction,losses
    assert len(calls)==args.steps
    agent.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=amp_dtype):
        first=agent(features);second=agent(features)
        torch.testing.assert_close(first['trajectory'],second['trajectory'],rtol=0,atol=0)
        # Forward cannot consume supervision: remove the nested causal context,
        # then check the regular no-history deployment path too.
        no_history={k:v for k,v in features.items() if k not in ('previous_features','history_valid','previous_to_current')}
        assert torch.isfinite(agent(no_history)['trajectory']).all()
    torch.testing.assert_close(original,features['lidar2img'],rtol=0,atol=0)
    assert len(calls)==args.steps
    # Strict self reload checks every model parameter/buffer; run DDP separately.
    agent.load_state_dict(agent.state_dict(),strict=True)
    hook.remove();agent.persistent_pool.shutdown(wait=True)
    report=dict(scene=str(sample),previous_token=entry['previous'],batch_size=args.batch_size,
                target_encoder_calls=len(calls),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                parameters_including_ema=sum(p.numel() for p in model.parameters()),steps=steps,
                real_images_and_simulation=True,no_future_inputs_at_inference=True)
    if rank==0:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    if args.distributed:
        torch.distributed.barrier();torch.distributed.destroy_process_group()
    print('PASSED',args.report,flush=True)


if __name__=='__main__':main()

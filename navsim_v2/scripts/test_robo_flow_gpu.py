"""Real cached driving images and native simulation; no synthetic loss substitutes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import torch
from torch.utils.data import default_collate
from navsim.agents.drive_jepa_perception_based.robo_flow.agent import RoboFlowAgent, LazyMetricPaths
from navsim.agents.drive_jepa_perception_based.robo_flow.config import RoboFlowConfig
from navsim.planning.training.dataset import load_feature_target_from_pickle


def cuda(value):
    if torch.is_tensor(value): return value.cuda()
    if isinstance(value,dict): return {k:cuda(v) for k,v in value.items()}
    if isinstance(value,list): return [cuda(v) for v in value]
    return value


def grad(module):
    norms=[p.grad.float().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--world-only',action='store_true')
    args=parser.parse_args()
    torch.manual_seed(0);torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    cfg=RoboFlowConfig(reward_flow_enabled=not args.world_only)
    cfg.distill_warmup_epochs=0
    cfg.distill_ramp_epochs=1
    agent=RoboFlowAgent(cfg,1e-4,'integration-only')
    model=agent._pad_model
    payload=torch.load('/workspace/Drive-JEPA/exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt',map_location='cpu',mmap=True,weights_only=False)
    expected={k.removeprefix('module.').removeprefix('backbone.'):v for k,v in payload['target_encoder'].items()}
    actual=model._backbone.img_backbone.state_dict()
    for key in ('patch_embed.proj.weight','blocks.0.attn.qkv.weight','norm.weight'):
        candidate=key if key in actual else 'backbone.'+key
        torch.testing.assert_close(actual[candidate],expected[key],rtol=0,atol=0)
        torch.testing.assert_close(model._backbone.target_encoder.state_dict()[key],expected[key],rtol=0,atol=0)
    del payload,expected,actual
    sample=Path('/workspace/Drive-JEPA/exp/train_drive_jepa_perception_based_cache_v3_future4/2021.10.06.19.27.33_veh-28_00805_01736/30a5ca89bfc258c5')
    f=load_feature_target_from_pickle(sample/'pad_feature.gz'); t=load_feature_target_from_pickle(sample/'pad_target.gz')
    paths=LazyMetricPaths('/workspace/Drive-JEPA/exp/Drive-JEPA-cache/train_metric_cache_v2_pruned')
    agent.train_metric_cache_paths=agent.test_metric_cache_paths={t['token']:paths[t['token']]}
    agent.persistent_pool=ProcessPoolExecutor(max_workers=16)
    features=cuda(default_collate([f]*args.batch_size)); targets=cuda(default_collate([t]*args.batch_size))
    metadata=features['lidar2img'].clone()
    agent.cuda().train();opt=agent.get_optimizers();scaler=torch.amp.GradScaler('cuda',init_scale=1)
    teacher=[];hook=model._backbone.target_encoder.register_forward_pre_hook(lambda *a:teacher.append(True))
    groups=dict(encoder=model._backbone.img_backbone,predictor=model._backbone.predictor,
        state_head=model._backbone.predictor.state_proj,scorer=model.scorer,
        outcome=model.scorer.future_predictor,realized=model.scorer.future_predictor.realized_head,
        geometry=model._trajectory_head[0],future=model.future_cross_attn)
    if cfg.reward_flow_enabled: groups.update(flow=model.reward_flow.diff_decoder,reward=model.reward_flow.reward_cond_encoder)
    steps=[];torch.cuda.reset_peak_memory_stats()
    for i in range(3):
        opt.zero_grad(set_to_none=True);torch.cuda.synchronize();start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.float16):
            pred=agent(features);losses=agent.compute_loss(features,targets,pred)
        assert pred['rollout_latents'].shape==(args.batch_size,2,512,1024)
        assert pred['proposals'].shape==(args.batch_size,32,8,3)
        assert pred['pred_logit'].shape==(args.batch_size,32,9)
        assert len(pred['proposal_list'])==4
        values={k:float(v.detach()) if torch.is_tensor(v) else float(v) for k,v in losses.items()}
        assert all(torch.isfinite(torch.tensor(v)) for v in values.values()),values
        scaler.scale(losses['loss']).backward();scaler.unscale_(opt)
        grads={k:grad(v) for k,v in groups.items()}
        assert all(0<v<float('inf') for v in grads.values()),grads
        invalid=[n for n,p in agent.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not invalid, invalid
        assert all(p.grad is None for p in model._backbone.target_encoder.parameters())
        assert all(p.grad is None for p in model.distill_teacher.parameters())
        before=model.distill_teacher['scorer'].pred_score.mlp[-1].weight.detach().clone()
        torch.nn.utils.clip_grad_norm_(agent.parameters(),1);scaler.step(opt);scaler.update();agent.update_target_encoder_ema()
        expected=before.lerp(model.scorer.pred_score.mlp[-1].weight.detach(),1-cfg.distill_ema_momentum)
        torch.testing.assert_close(model.distill_teacher['scorer'].pred_score.mlp[-1].weight,expected)
        torch.cuda.synchronize()
        steps.append(dict(step=i,seconds=time.perf_counter()-start,losses=values,gradients=grads))
        print('STEP',json.dumps(steps[-1]),flush=True)
        del pred,losses
    assert len(teacher)==3
    agent.eval()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        pred=agent(features);repeat=agent(features)
    torch.testing.assert_close(pred['trajectory'],repeat['trajectory'],rtol=0,atol=0)
    assert len(teacher)==3 and torch.isfinite(pred['trajectory']).all()
    torch.testing.assert_close(metadata,features['lidar2img'],rtol=0,atol=0)
    hook.remove()
    report=dict(batch_size=args.batch_size,world_only=args.world_only,parameters=sum(p.numel() for p in model.parameters()),
        peak_gib=torch.cuda.max_memory_allocated()/2**30,steps=steps,encoder_only_initialization=True,
        no_future_images_in_inference=True,target_calls=3,note='Repeated real scene; functional check, not full dataset performance')
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2)+'\n')
    agent.persistent_pool.shutdown(wait=True)
    print('PASSED',args.report,flush=True)


if __name__=='__main__':main()

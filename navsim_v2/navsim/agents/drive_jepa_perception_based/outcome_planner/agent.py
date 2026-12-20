"""Joint training with exact candidate outcomes and verified repair supervision."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..drive_jepa_agent import DriveJEPAAgent
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import Trajectory
from ..robo_flow.agent import RoboFlowAgent, LazyMetricPaths, DistillationEpoch
from ..robo_flow.distillation import balanced_score_losses
from ..robo_flow.targets import RoboFlowTargetBuilder
from .model import OutcomePlannerModel
from .history import CausalHistoryDataset, extended_comfort_labels
from .vendor.maneuverflow.frenet_geometry import trajectory_to_frenet_residual
from .vendor.maneuverflow.trajectory_codec import trajectory_to_flow_state


class FrozenCritic(nn.Module):
    def __init__(self,scorer):
        super().__init__(); self.scorer=scorer
    def forward(self,paths,memory,ego,history):
        logits,_=self.scorer.score_candidates(paths,memory,ego,history,detach_paths=False)
        return self.scorer.utility(logits)


class OutcomePlannerAgent(RoboFlowAgent):
    def __init__(self,config,lr,checkpoint_path=''):
        AbstractAgent.__init__(self,config.trajectory_sampling)
        self._config,self._lr,self._checkpoint_path=config,lr,checkpoint_path
        self._pad_model=OutcomePlannerModel(config)
        self.anchors=np.load('./data/8192.npy',allow_pickle=False)[:,4::5].copy()
        self.bce_logit_loss=nn.BCEWithLogitsLoss()
        if not checkpoint_path:
            self.persistent_pool=ProcessPoolExecutor(max_workers=16)
            self.train_metric_cache_paths=self.test_metric_cache_paths=LazyMetricPaths(
                Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/train_metric_cache_v2_pruned')
        self._previous_plan=None
        self._previous_time=None
        self._previous_log=None
        counts=dict(total=sum(p.numel() for p in self.parameters()),
            trainable=sum(p.numel() for p in self.parameters() if p.requires_grad))
        print('[OutcomePlanner] parameters',counts,flush=True)

    def name(self): return 'drive_jepa_perception_based_outcome_planner_agent'
    def get_target_builders(self): return [RoboFlowTargetBuilder(self._config)]
    def get_training_callbacks(self): return [DistillationEpoch()]
    def prepare_datasets(self,train,val):
        return CausalHistoryDataset(train,self._config.history_index),CausalHistoryDataset(val,self._config.history_index)

    @torch.no_grad()
    def update_target_encoder_ema(self):
        DriveJEPAAgent.update_target_encoder_ema(self)

    def initialize(self):
        payload=torch.load(self._checkpoint_path,map_location='cpu',mmap=True,weights_only=False)
        state={k.removeprefix('agent.'):v for k,v in payload['state_dict'].items()}
        if int(state.get('_pad_model.outcome_planner_format_version',-1))!=1:
            raise ValueError('Expected a complete OutcomePlanner checkpoint, not baseline planner weights')
        self.load_state_dict(state,strict=True)

    def compute_trajectory(self,agent_input,past_ego_simulated_states=None,metric_cache=None,observation_interval=None):
        self.eval(); features={}
        for builder in self.get_feature_builders():features.update(builder.compute_features(agent_input))
        device=next(self.parameters()).device
        features={k:v[None].to(device) for k,v in features.items()}
        # The caller resets simulator history on every log boundary/gap. Follow
        # that reset, and independently validate timestamps and log identity.
        now=metric_cache.timepoint.time_s if metric_cache is not None else None
        log=metric_cache.log_name if metric_cache is not None else None
        valid=(past_ego_simulated_states is not None and self._previous_plan is not None
               and log==self._previous_log and now is not None and self._previous_time is not None
               and abs(now-self._previous_time-.5)<.02)
        features['history_valid']=torch.tensor([valid],device=device)
        if valid:
            from .history import align_previous
            # Last observed pose is zero; preceding pose is already in current ego frame.
            pose=features['ego_status'][:,-2,:3]
            features['previous_plan']=align_previous(self._previous_plan.to(device),pose)
        features.update(past_ego_simulated_states=past_ego_simulated_states,
                        metric_cache=metric_cache,observation_interval=observation_interval)
        with torch.inference_mode():prediction=self(features)
        self._previous_plan=prediction['trajectory'].detach().clone()
        self._previous_time,self._previous_log=now,log
        return Trajectory(prediction['trajectory'][0].float().cpu().numpy(),self._trajectory_sampling)

    def compute_loss(self,features,targets,prediction):
        cfg,model=self._config,self._pad_model
        paths=prediction['proposals']; b,count=paths.shape[:2]; n=count//2
        bank=self.sample_bank(targets['token'],paths)
        pool=torch.cat((paths,bank,targets['trajectory'][:,None].to(paths)),1)
        _,_,labels,states,valid,areas,_=self.compute_score(targets,pool,test=False)
        labels=labels.detach()
        _,_,agent_ce,agent_l1,area_loss=self.score_loss(
            prediction['pred_logit'],prediction['pred_agents_states'],prediction['pred_area_logit'],
            labels[:,:count],states[:,:count],valid[:,:count],areas[:,:count])
        sub,final,per_metric=balanced_score_losses(prediction['pred_logit'],labels[:,:count])
        memory,ego=prediction['outcome_context']; history=prediction['history_tokens']
        bank_logits,_=model.scorer.score_candidates(bank,memory,ego,history)
        bank_sub,bank_final,_=balanced_score_losses(bank_logits,labels[:,count:-1])
        base_sub,base_final,_=balanced_score_losses(prediction['base_pred_logit'],labels[:,:n])
        retrieval=model.retriever.losses(prediction['retrieval'],targets['trajectory'].float())
        retrieved=prediction['retrieval']; ids=retrieved['selected_indices']
        retrieved_metric=retrieved['metric_logits'].gather(1,ids[...,None].expand(-1,-1,8))
        # SparseDrive metric order: NC,DAC,DDC,TLC,TTC,EP,LK,HC.
        metric_target=labels[:,:n,[0,1,3,2,5,4,6,7]]
        retrieval_outcome=F.binary_cross_entropy_with_logits(retrieved_metric.float(),metric_target.float())
        # Outcome after possible repair teaches which coarse action is promising.
        route_target=(torch.maximum(labels[:,:n,-1],labels[:,n:count,-1])/.1).softmax(1).detach()
        route_logits=retrieved['logits'].gather(1,ids).float()
        retrieval_outcome=retrieval_outcome-(route_target*route_logits.log_softmax(1)).sum(1).mean()

        # Each repair learns a LOCAL, simulator-verified better expert. Logged GT
        # is only a training target and is never placed in deployment attention.
        base=paths[:,:n].detach(); repaired=paths[:,n:count]
        experts=torch.cat((base,bank,targets['trajectory'][:,None].to(paths)),1).detach()
        expert_labels=torch.cat((labels[:,:n],labels[:,count:]),1)
        distance=(base[:,:,None,:,:2]-experts[:,None,:,:,:2]).norm(dim=-1).mean(-1)
        eligible=(expert_labels[...,:4]>=.99).all(-1)
        better=expert_labels[:,None,:,-1]>labels[:,:n,None,-1]+cfg.pair_margin
        usable=eligible[:,None]&better&(distance<cfg.repair_radius)
        nearest=distance.masked_fill(~usable,float('inf')).argmin(-1)
        target=experts[torch.arange(b,device=paths.device)[:,None],nearest]
        target=torch.where(usable.any(-1)[...,None,None],target,base)
        desired=trajectory_to_frenet_residual(base.float(),target.float())
        bounds=desired.new_tensor([cfg.ecfr_max_ds,cfg.ecfr_max_dl,cfg.ecfr_max_dpsi])
        desired=desired.clamp(-bounds,bounds)
        repair_loss=F.smooth_l1_loss(prediction['repair']['frenet_residuals'].float()/bounds,desired/bounds)
        delta=torch.cat(((repaired[...,:2]-targets['trajectory'][:,None,:,:2].to(repaired))/20,
                         torch.atan2((repaired[...,2:3]-targets['trajectory'][:,None,:,2:3].to(repaired)).sin(),
                                     (repaired[...,2:3]-targets['trajectory'][:,None,:,2:3].to(repaired)).cos())), -1)
        imitation=delta.abs().sum(-1).mean(-1).amin(1).mean()

        utility=model.scorer.utility(prediction['pred_logit'])
        difference=labels[:,n:count,-1]-labels[:,:n,-1]
        sign=difference.sign(); active=difference.abs()>cfg.pair_margin
        pair=F.softplus(-sign*(utility[:,n:count]-utility[:,:n]))
        pair=(pair*active).sum()/active.sum().clamp_min(1)
        target_rank=(labels[:,:count,-1]/.1).softmax(1)
        listwise=-(target_rank*utility.log_softmax(1)).sum(1).mean()
        # Freeze critic PARAMETERS on this path while retaining d(score)/d(plan).
        # Real outcome labels independently train the critic on detached paths.
        progress_factor=min(1.,max(0.,(int(model.training_epoch)-1)/4.))
        improvement=paths.new_zeros(())
        if progress_factor>0:
            # Isolate this surrogate objective to the repair network. Its normal
            # imitation path still trains the shared world/outcome features;
            # this extra path cannot alter the evidence to inflate its score.
            improvement_paths=model.refiner(trajectory_to_flow_state(base,cfg),
                {'memory_tokens':prediction['repair_evidence'].detach()},
                base_hypotheses=base)['refined_hypotheses']
            critic=FrozenCritic(model.scorer)
            frozen={k:v.detach() for k,v in critic.named_parameters()}
            with torch.autocast(device_type=paths.device.type,
                    enabled=torch.is_autocast_enabled(paths.device.type),
                    dtype=torch.get_autocast_dtype(paths.device.type),cache_enabled=False):
                estimated=torch.func.functional_call(critic,frozen,(improvement_paths,memory.detach(),ego.detach(),history.detach()))
            base_estimate=model.scorer.utility(prediction['base_pred_logit']).detach()
            improvement=F.softplus(base_estimate-estimated).mean()

        temporal=paths.new_zeros(())
        hvalid=prediction['history_valid']
        if hvalid.any():
            jobs=[]; rows=[]
            for i in hvalid.nonzero(as_tuple=False).flatten().tolist():
                jobs.append(self.persistent_pool.submit(extended_comfort_labels,(
                    self.train_metric_cache_paths[targets['token'][i]],
                    self.train_metric_cache_paths[targets['previous_token'][i]],
                    paths[i].detach().float().cpu().numpy(),
                    prediction['previous_plan_raw'][i].float().cpu().numpy())))
                rows.append(i)
            ec=torch.as_tensor(np.stack([job.result() for job in jobs]),device=paths.device)
            temporal=F.binary_cross_entropy_with_logits(prediction['temporal_logits'][rows].float(),ec)

        teacher=model.encode_future_targets(features,targets)
        losses=model.world_losses(features,targets,prediction,teacher=teacher)
        realized=model.realized_future_loss(targets,prediction,teacher)
        total=(cfg.sub_score_weight*(sub+.5*base_sub)+cfg.final_score_weight*(final+.5*base_final)
               +cfg.bank_score_weight*(cfg.sub_score_weight*bank_sub+cfg.final_score_weight*bank_final)
               +cfg.retrieval_weight*retrieval+cfg.retrieval_outcome_weight*retrieval_outcome
               +cfg.refinement_weight*repair_loss+cfg.trajectory_weight*imitation
               +cfg.pairwise_weight*pair+cfg.listwise_weight*listwise
               +cfg.improvement_weight*progress_factor*improvement+cfg.temporal_weight*temporal
               +cfg.pred_ce_weight*agent_ce+cfg.pred_l1_weight*agent_l1+cfg.pred_area_weight*area_loss
               +cfg.pred_aux_weight*losses['pred_aux_loss']+cfg.rollout_state_weight*losses['rollout_state_loss']
               +cfg.rollout_command_weight*losses['rollout_command_loss']+cfg.outcome_visual_weight*realized)
        selected=prediction['pdm_score'].detach().argmax(1)
        score=labels[:,:count,-1].gather(1,selected[:,None]).mean()
        losses.update(loss=total,score=score,best_score=labels[:,:count,-1].amax(1).mean(),
            sub_score_loss=sub,final_score_loss=final,bank_sub_score_loss=bank_sub,bank_final_score_loss=bank_final,
            retrieval_loss=retrieval,retrieval_outcome_loss=retrieval_outcome,refinement_loss=repair_loss,
            imitation_loss=imitation,pairwise_loss=pair,listwise_loss=listwise,improvement_loss=improvement,
            improvement_factor=paths.new_tensor(progress_factor),temporal_loss=temporal,
            outcome_visual_loss=realized,pred_ce_loss=agent_ce,pred_l1_loss=agent_l1,pred_area_loss=area_loss,
            repair_improved_fraction=(difference>cfg.pair_margin).float().mean(),
            repair_worsened_fraction=(difference< -cfg.pair_margin).float().mean(),
            base_oracle=labels[:,:n,-1].amax(1).mean(),refined_oracle=labels[:,n:count,-1].amax(1).mean(),
            history_fraction=hvalid.float().mean(),verified_repair_targets=usable.any(-1).float().mean(),
            candidate_selection_gap=labels[:,:count,-1].amax(1).mean()-score,
            simulated_candidates=paths.new_tensor(pool.shape[1]))
        return losses

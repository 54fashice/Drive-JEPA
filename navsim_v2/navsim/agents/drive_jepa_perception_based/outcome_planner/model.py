"""Predict driving outcomes, repair candidate actions, then verify them again."""
import torch
from torch import nn
from torch.nn import functional as F
from ..drive_jepa_model import DriveJEPAModel
from ..robo_flow.model import RoboFlowModel
from ..robo_flow.backbone import RoboFlowEncoder
from .retrieval import FactorizedRetriever
from .scorer import PlannerScorer
from .history import align_previous
from .vendor.maneuverflow.ecfr import EvidenceCoupledFrenetRefiner
from .vendor.maneuverflow.trajectory_codec import trajectory_to_flow_state


class OutcomePlannerModel(RoboFlowModel):
    def __init__(self,config):
        # Construct exactly the active architecture, with no unused old refiner,
        # generator, or downstream EMA copy. Only the encoder has initial weights.
        nn.Module.__init__(self)
        self._config=config
        self._backbone=RoboFlowEncoder(config)
        self.transform=DriveJEPAModel.make_transform(self)
        self.hist_encoding=nn.Linear(11,config.tf_d_model)
        self.retriever=FactorizedRetriever(config)
        self.scorer=PlannerScorer(config)
        self.refiner=EvidenceCoupledFrenetRefiner(config)
        self.register_buffer('outcome_planner_format_version',torch.tensor(1))
        self.register_buffer('training_epoch',torch.tensor(0))
        from navsim.planning.simulation.planner.pdm_planner.simulation_v2.pdm_simulator import PDMSimulator
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        self._simulator=PDMSimulator(TrajectorySampling(num_poses=40,interval_length=.1))

    def train(self,mode=True):
        nn.Module.train(self,mode)
        self._backbone.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_distillation_teacher(self):
        # EMA target encoder is updated by the agent; there is no planner teacher.
        return

    def predict_previous(self,features):
        b=len(features['ego_status']); device=features['ego_status'].device
        plan=torch.zeros(b,8,3,device=device)
        valid=features.get('history_valid',torch.zeros(b,device=device,dtype=torch.bool)).bool()
        if valid.any():
            previous={k:v[valid] for k,v in features['previous_features'].items()}
            # Batch-local one-step causal unroll; no labels or future images enter.
            was_training=self.training
            self.eval()
            try:
                # Do not let no-grad FP16 parameter casts enter the subsequent
                # trainable forward's autocast cache (checkpoint replay must match).
                with torch.no_grad(), torch.autocast(device_type=device.type,
                        enabled=torch.is_autocast_enabled(device.type),
                        dtype=torch.get_autocast_dtype(device.type), cache_enabled=False):
                    result=self._forward_current(previous,None,None)
            finally: self.train(was_training)
            plan[valid]=result['trajectory'].to(plan)
        return plan.detach(),valid

    def forward(self,features):
        b=len(features['ego_status']); device=features['ego_status'].device
        if 'previous_features' in features:
            previous,valid=self.predict_previous(features)
            history=align_previous(previous,features['previous_to_current'])
        else:
            previous=None
            history=features.get('previous_plan')
            valid=features.get('history_valid',torch.zeros(b,device=device,dtype=torch.bool)).bool()
        if history is None: history=torch.zeros(b,8,3,device=device)
        if self.training:
            valid=valid & (torch.rand(b,device=device)>=self._config.history_dropout)
        result=self._forward_current(features,history,valid)
        if self.training:
            result['previous_plan_raw']=previous
            result['history_valid']=valid
        return result

    @staticmethod
    def coarse_tokens(tokens):
        b,_,d=tokens.shape
        return F.adaptive_avg_pool2d(tokens.transpose(1,2).reshape(b,d,16,32),(2,4)).flatten(2).transpose(1,2)

    def _forward_current(self,features,history,valid):
        video=torch.stack((self.transform(features['camera_feature_2']),self.transform(features['camera_feature_1'])),1)
        metadata=dict(features); metadata['lidar2img']=metadata['lidar2img'][:,1:2]
        self._backbone(video,img_metas=metadata)
        raw=self._backbone._last_raw_tokens
        future,states=self._backbone.rollout(raw,features['ego_status'])
        projected=self._backbone.future_projector(future)
        observed=self._backbone.projector(raw)
        context=torch.cat([self.pool_context(observed)]+[self.pool_context(projected[:,i]) for i in range(2)],1)
        ego=self.hist_encoding(features['ego_status'][:,-1])
        base,retrieval=self.retriever(observed,projected.flatten(1,2),ego,features)
        b,n=base.shape[:2]
        if history is None: history=base.new_zeros(b,8,3)
        if valid is None: valid=torch.zeros(b,device=base.device,dtype=torch.bool)
        history_tokens=self.scorer.history_tokens(history,valid)
        base_logits,base_states=self.scorer.score_candidates(base,context,ego,history_tokens)
        evidence=torch.cat([self.coarse_tokens(observed)]+[self.coarse_tokens(projected[:,i]) for i in range(2)]+[history_tokens],1)
        memory=torch.cat((base_states[:,:,None],evidence[:,None].expand(-1,n,-1,-1)),2)
        repaired=self.refiner(trajectory_to_flow_state(base,self._config),{'memory_tokens':memory},base_hypotheses=base)
        refined=repaired['refined_hypotheses']
        # Re-evaluate in one common candidate-attention context. No GT/bank query
        # is appended, so training and inference use the same deployment pool.
        paths=torch.cat((base,refined),1)
        logits,candidate_states=self.scorer.score_candidates(paths,context,ego,history_tokens)
        temporal_logits=self.scorer.temporal_head(candidate_states).squeeze(-1)
        utility=self.scorer.utility(logits)
        utility=utility+self._config.temporal_selection_weight*valid[:,None]*F.logsigmoid(temporal_logits.float())
        scores=utility.exp()
        if features.get('past_ego_simulated_states') is not None:
            scores=self.calibrate_score(features,paths,scores)
        ids=scores.argmax(1)
        agents,areas=self.scorer.auxiliary(paths,candidate_states,ego)
        result=dict(proposals=paths,proposal_list=[refined],native_proposals=base,
            pred_logit=logits,pred_agents_states=agents,pred_area_logit=areas,
            bev_semantic_map=None,agent_states=None,agent_labels=None,
            pdm_score=scores,selection_utility=utility,
            trajectory=paths[torch.arange(b,device=paths.device),ids],z_pred=future[:,0],
            rollout_latents=future,rollout_states=states)
        if self.training:
            result.update(rollout_context=raw,outcome_context=(context,ego),
                history_tokens=history_tokens,retrieval=retrieval,
                repair=repaired,repair_evidence=memory,base_pred_logit=base_logits,
                temporal_logits=temporal_logits,
                candidate_states=candidate_states)
        return result

    def calibrate_score(self,features,proposals,scores):
        mode=self._config.evaluation_selection
        if mode == 'native':
            return DriveJEPAModel.calibrate_score(self,features,proposals,scores)
        if mode == 'framewise': return scores
        if mode != 'inertial': raise ValueError(f'Unknown selection mode: {mode}')
        # Official World4Scorer rule: log utility + log(.01 + .99 * EC).
        # Selection is run ONLINE: the next scene receives this mode's own plan.
        import numpy as np
        from navsim.evaluate.pdm_score import fast_transform_trajectory
        from navsim.common.dataclasses import Trajectory
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
        if len(proposals)!=1: raise ValueError('Sequential calibration requires singleton scenes')
        cache=features['metric_cache']; initial=cache.ego_state
        poses=np.stack([fast_transform_trajectory(Trajectory(p.float().cpu().numpy()),
                       self._simulator.proposal_sampling,initial) for p in proposals[0]])
        extended=np.zeros((*poses.shape[:-1],11),dtype=poses.dtype);extended[...,:3]=poses
        current=self._simulator.simulate_proposals(extended,initial)
        k=int(round(float(features['observation_interval'])/.1))
        if k<=0 or k>=current.shape[1]: return scores
        previous=np.broadcast_to(features['past_ego_simulated_states'][None,k:],current[:,:-k].shape)
        ec=ego_is_two_frame_extended_comfort(current[:,:-k],previous,np.arange(current.shape[1]-k)*.1)
        factor=torch.as_tensor(.01+.99*ec,device=scores.device,dtype=scores.dtype)[None]
        return scores*factor

    def realized_future_loss(self,targets,prediction,teacher):
        context,ego=prediction['outcome_context']
        _,states=self.scorer.score_candidates(targets['trajectory'][:,None],context.detach(),ego.detach(),prediction['history_tokens'].detach())
        estimate=self.scorer.future_predictor.realized_head(states[:,0]).float()
        desired=teacher[:,-1].float().mean(1).detach()
        valid=targets['has_future_frame_seq'][:,:2].bool().all(1)
        loss=1-F.cosine_similarity(estimate,desired,dim=-1)
        return (loss*valid).sum()/valid.sum().clamp_min(1)

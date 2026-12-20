"""Shared World4Scorer trunk for prediction, repair evidence and re-evaluation."""
import torch
from torch import nn
from ..robo_flow.outcome import OutcomeScorer


class PlannerScorer(OutcomeScorer):
    def __init__(self,config):
        super().__init__(config)
        d=config.tf_d_model
        self.history_encoder=nn.Sequential(nn.Linear(4,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.history_time=nn.Parameter(torch.randn(1,8,d)*.02)
        self.missing_history=nn.Parameter(torch.zeros(1,8,d))
        self.temporal_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
        self.waypoint_encoder=nn.Sequential(nn.Linear(4,d),nn.GELU(),nn.Linear(d,d))
        self.config=config

    def history_tokens(self,paths,valid):
        x=torch.cat((paths[...,:2]/20,paths[...,2:3].sin(),paths[...,2:3].cos()),-1)
        encoded=self.history_encoder(x.float())+self.history_time
        return torch.where(valid[:,None,None],encoded,self.missing_history.expand(len(paths),-1,-1))

    def score_candidates(self,paths,memory,ego,history=None,detach_paths=True):
        encoded=self.trajectory_encoding(paths.detach() if detach_paths else paths).float()
        query=self.trajectory_embed(encoded)
        if history is not None: memory=torch.cat((memory,history),1)
        states=self.future_predictor(query,memory)
        logits=self.pred_score(states+ego[:,None])
        return logits,states

    def auxiliary(self,paths,states,ego):
        b,n,t=paths.shape[:3]
        agents=areas=None
        if self.training:
            if self.agent_pred:
                agents=self.pred_col_agent(states+ego[:,None]).reshape(b,n,t,-1,2,9)
            if self.area_pred:
                xyh=torch.cat((paths[...,:2]/20,paths[...,2:3].sin(),paths[...,2:3].cos()),-1)
                point_states=states[:,:,None]+self.waypoint_encoder(xyh.float())+ego[:,None,None]
                areas=self.pred_area(point_states)
        return agents,areas

    def utility(self,logits):
        # Native-v2 factors in their audited order: NC,DAC,TLC,DDC,EP,TTC,LK,HC,total.
        p=logits.float().sigmoid().clamp(1e-5,1-1e-5)
        component=p[...,:4].log().sum(-1)+((5*p[...,4]+5*p[...,5]+2*p[...,6]+2*p[...,7])/14).log()
        w=self.config.score_component_mix
        return (1-w)*p[...,-1].log()+w*component

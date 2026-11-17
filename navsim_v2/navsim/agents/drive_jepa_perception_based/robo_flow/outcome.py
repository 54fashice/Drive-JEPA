"""World4Scorer's complete candidate predictor with native driving heads."""
import copy
import torch
from torch import nn
from omegaconf import OmegaConf
from ..score_module.scorer import Scorer
from ..bevformer.transformer_decoder import MLP
from .vendor.world4scorer.shared_future_predictor import SharedFuturePredictor
from .vendor.world4scorer.layers.utils.mlp import MLP as TrajectoryEmbedder


class OutcomeScorer(Scorer):
    def __init__(self, config):
        base = copy.copy(config)
        base.use_scorer_future = False
        super().__init__(base)
        self.score_num = 9
        self.pred_score = MLP(config.tf_d_model, config.tf_d_ffn, self.score_num)
        self.trajectory_embed = TrajectoryEmbedder(8 * 4, config.tf_d_model, config.tf_d_model)
        # Preserve the official four-layer trunk, including candidate self-attention.
        official = OmegaConf.create(dict(tf_d_model=config.tf_d_model,
            scorer_ref_num=config.outcome_layers, refiner_num_heads=1,
            refiner_ls_values=0.0, realized_emb_dim=1024))
        self.future_predictor = SharedFuturePredictor(official)

    @staticmethod
    def trajectory_encoding(paths):
        # No heading discontinuity, and driving coordinates in consistent units.
        return torch.cat((paths[..., :2] / 20, paths[..., 2:3].sin(),
                          paths[..., 2:3].cos()), -1).flatten(-2)

    def score_candidates(self, paths, memory, ego):
        query = self.trajectory_embed(self.trajectory_encoding(paths.detach()).float())
        states = self.future_predictor(query, memory)
        logits = self.pred_score(states + ego[:, None])
        return logits, states

    def forward(self, proposals, bev_feature, scene_features, ego):
        logits, states = self.score_candidates(proposals, scene_features, ego)
        agents, areas = None, None
        if self.training:
            batch, count, steps = proposals.shape[:3]
            if self.agent_pred:
                agents = self.pred_col_agent(states + ego[:, None]).reshape(batch, count, steps, -1, 2, 9)
            if self.area_pred:
                areas = self.pred_area(bev_feature)
        return logits, agents, areas, None, None, None

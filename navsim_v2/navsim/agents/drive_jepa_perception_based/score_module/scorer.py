import torch
import torch.nn as nn

from ..bevformer.transformer_decoder import MLP, MyTransformeDecoder
from ..drive_jepa_config import DriveJEPAConfig
from .map_head import MapHead


class FutureAwareScorer(nn.Module):
    """Cross-attention: proposal features attend to predicted future tokens before scoring."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, proposal_feature, future_feature):
        """
        proposal_feature: [B, proposal_num, D]
        future_feature: [B, N_future, D]
        """
        attn_out, _ = self.cross_attn(query=proposal_feature, key=future_feature, value=future_feature)
        return self.norm(proposal_feature + self.dropout(attn_out))


# Ordering of the 6 score logits returned by the scorer. Must remain aligned
# with `target_scores[..., -6:]` produced by compute_navsim_score.after_score_proposals,
# whose 9-dim layout is:
#   [nac, dac, tlc, ddc, progress, ttc, lk, comfort, final]
# i.e. the last 6 are: ddc, progress, ttc, lk, comfort, final.
SCORER_METRIC_NAMES = ("ddc", "progress", "ttc", "lk", "comfort", "final")


class Scorer(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()

        self.proposal_num = config.proposal_num
        self.score_num = 6
        self.metric_names = SCORER_METRIC_NAMES

        self.use_scorer_future = getattr(config, "use_scorer_future", False)
        if self.use_scorer_future:
            self.future_scorer_attn = FutureAwareScorer(
                d_model=config.tf_d_model, num_heads=config.tf_num_head, dropout=config.tf_dropout
            )

        # ---- A: Multi-expert scoring heads ----
        self.use_multi_expert_scorer = getattr(config, "use_multi_expert_scorer", False)
        self.use_log_space_pdm = getattr(config, "use_log_space_pdm", False)
        self.use_imi_head = getattr(config, "trajectory_imi_weight", 0.0) > 0.0

        if self.use_multi_expert_scorer:
            # One independent MLP head per sub-metric (incl. final). Each: [B, P, 1].
            self.metric_heads = nn.ModuleDict({
                name: MLP(config.tf_d_model, config.tf_d_ffn, 1) for name in self.metric_names
            })
            self.pred_score = None  # not used in multi-expert mode
        else:
            self.pred_score = MLP(config.tf_d_model, config.tf_d_ffn, self.score_num)
            self.metric_heads = None

        # Imitation head: a single logit per proposal for trajectory imitation CE.
        if self.use_imi_head:
            self.imi_head = MLP(config.tf_d_model, config.tf_d_ffn, 1)
        else:
            self.imi_head = None

        self.agent_pred = config.agent_pred

        if self.agent_pred:
            self.pred_col_agent = MLP(config.tf_d_model, config.tf_d_ffn, 2 * 40 * 9)

        self.area_pred = config.area_pred

        if self.area_pred:
            self.pred_area = MLP(config.tf_d_model, config.tf_d_ffn, 5 * 2)

        self.bev_map = config.bev_map
        self.bev_agent = config.bev_agent

        if config.bev_agent:
            self._agent_head = MyTransformeDecoder(config, config.num_bounding_boxes, 6, trajenc=False)

        if config.bev_map:
            self.map_head = MapHead(config)

    @staticmethod
    def combine_sub_scores_log_space(sub_logits: dict) -> torch.Tensor:
        """gtrs-style log-space weighted aggregation of sub-score logits.

        sub_logits: dict[name -> [B, P]] containing at least the 5 sub-metric
            heads. `final` if present is ignored (we *reconstruct* the final
            score from sub-scores; this is what makes the model EPDMS-aligned).
        Returns:
            combined: [B, P] log-space aggregated score (still a logit-like
                quantity in the sense that larger = better; not bounded to [0,1]).
        """
        # Weights mirror gtrs HydraTrajHead aggregation, restricted to the
        # sub-scores we actually predict here. NAC/DAC/TLC are not in the
        # 6-head set; their effect is implicit via the `final` head's BCE
        # supervision and via `ddc` (driving direction compliance).
        eps = 1e-6
        ddc = sub_logits["ddc"].sigmoid().clamp_min(eps)
        prog = sub_logits["progress"].sigmoid().clamp_min(eps)
        ttc = sub_logits["ttc"].sigmoid().clamp_min(eps)
        lk = sub_logits["lk"].sigmoid().clamp_min(eps)
        comf = sub_logits["comfort"].sigmoid().clamp_min(eps)
        weighted = (5.0 * prog + 5.0 * ttc + 2.0 * lk + 1.0 * comf).clamp_min(eps)
        return 0.3 * ddc.log() + 6.0 * weighted.log()

    def forward(self, proposals, bev_feature, future_features=None):
        batch_size = len(proposals)
        p_size = proposals.shape[1]
        t_size = proposals.shape[2]

        proposal_feature = bev_feature.reshape(batch_size, p_size, t_size, -1).amax(-2)

        # Future-aware scoring: proposals attend to predicted future tokens
        if self.use_scorer_future and future_features is not None:
            proposal_feature = self.future_scorer_attn(proposal_feature, future_features)

        if self.use_multi_expert_scorer:
            sub_logits = {
                name: self.metric_heads[name](proposal_feature).squeeze(-1)  # [B, P]
                for name in self.metric_names
            }
            # Stack in canonical order so downstream BCE loss against
            # target_scores[..., -6:] still works untouched.
            pred_logit = torch.stack([sub_logits[n] for n in self.metric_names], dim=-1)
            combined_log_score = self.combine_sub_scores_log_space(sub_logits)
        else:
            pred_logit = self.pred_score(proposal_feature).reshape(batch_size, -1, self.score_num)
            combined_log_score = None

        imi_logit = None
        if self.imi_head is not None:
            imi_logit = self.imi_head(proposal_feature).squeeze(-1)  # [B, P]

        pred_agents_states = pred_area_logit = bev_semantic_map = agent_states = agent_labels = None

        if self.training:
            if self.area_pred:
                pred_area_logit = self.pred_area(bev_feature)

            if self.agent_pred:
                pred_agents_states = self.pred_col_agent(proposal_feature).reshape(batch_size, p_size, t_size, -1, 2, 9)

            if self.bev_map:
                bev_semantic_map = self.map_head(bev_feature)

            if self.bev_agent:
                agents = self._agent_head(None, bev_feature)
                agent_states = agents[:, :, :-1]
                agent_labels = agents[:, :, -1]

        return (
            pred_logit,
            pred_agents_states,
            pred_area_logit,
            bev_semantic_map,
            agent_states,
            agent_labels,
            imi_logit,
            combined_log_score,
        )

import copy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.planning.simulation.planner.pdm_planner.simulation_v2.pdm_simulator import PDMSimulator
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.evaluate.pdm_score import fast_transform_trajectory
from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_two_frame_extended_comfort,
)
from .bevformer.simple_image_encoder import ImgEncoder
from .bevformer.transformer_decoder import MLP
from .drive_jepa_config import DriveJEPAConfig
from .score_module.scorer import Scorer
from .traj_refiner import Traj_refiner

proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)


class FutureCrossAttention(nn.Module):
    """Cross-attention: BEV queries attend to the predictor's predicted future tokens."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, bev_feature, future_feature):
        attn_out, _ = self.cross_attn(query=bev_feature, key=future_feature, value=future_feature)
        return self.norm(bev_feature + self.dropout(attn_out))


class TrajectoryFutureAdapter(nn.Module):
    """Proposal-conditioned adapter from future latent tokens to proposal tokens.

    Each candidate trajectory builds its own query, attends to history/future
    latent tokens, and writes a gated residual back to all pose tokens of that
    proposal. Applying this inside the refinement loop lets future latent improve
    the next-stage proposal generation instead of only rescoring final proposals.
    """

    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        d_model = config.tf_d_model
        self.num_poses = config.num_poses
        self.use_delta = getattr(config, "future_adapter_use_delta", True)
        self.traj_encoder = MLP(config.num_poses * 3, config.tf_d_ffn, d_model)
        self.query_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model,
            config.tf_num_head,
            dropout=getattr(config, "future_adapter_dropout", config.tf_dropout),
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(3 * d_model, config.tf_d_ffn),
            nn.ReLU(inplace=True),
            nn.Linear(config.tf_d_ffn, 1),
        )
        self.dropout = nn.Dropout(getattr(config, "future_adapter_dropout", config.tf_dropout))
        self.adapter_scale = nn.Parameter(torch.tensor(1e-3))

    def forward(
        self,
        bev_feature: torch.Tensor,
        proposals: torch.Tensor,
        hist_feature: Optional[torch.Tensor],
        future_feature: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if future_feature is None:
            return bev_feature

        B, P, T, _ = proposals.shape
        D = bev_feature.shape[-1]
        proposal_tokens = bev_feature.reshape(B, P, T, D)
        proposal_feature = proposal_tokens.amax(dim=2)
        traj_feature = self.traj_encoder(proposals.reshape(B, P, -1))
        query = self.query_norm(proposal_feature + traj_feature)

        memory_parts = []
        if hist_feature is not None:
            memory_parts.append(hist_feature)
        memory_parts.append(future_feature)
        if self.use_delta and hist_feature is not None and hist_feature.shape[1] == future_feature.shape[1]:
            memory_parts.append(future_feature - hist_feature)
        memory = self.memory_norm(torch.cat(memory_parts, dim=1))

        future_context, _ = self.cross_attn(query=query, key=memory, value=memory)
        gate = torch.sigmoid(self.gate(torch.cat([proposal_feature, traj_feature, future_context], dim=-1)))
        proposal_update = self.adapter_scale * gate * self.dropout(future_context)
        token_update = proposal_update[:, :, None, :].expand(-1, -1, T, -1).reshape(B, P * T, D)
        return bev_feature + token_update


class DriveJEPAModel(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        self._config = config
        self.poses_num = config.num_poses
        self.state_size = 3

        self._backbone = ImgEncoder(config)
        self.hist_encoding = nn.Linear(11, config.tf_d_model)
        self.init_feature = nn.Embedding(self.poses_num * config.proposal_num, config.tf_d_model)

        # ---- D: Top-k cascade refinement ----
        # When `use_topk_refine` is enabled we instantiate one *independent*
        # `Traj_refiner` per stage with a decreasing proposal count, plus a
        # per-stage scoring MLP used to pick which proposals advance to the
        # next stage. When disabled, behavior is identical to the legacy
        # weight-shared refiner.
        self._use_topk_refine = getattr(config, "use_topk_refine", False)
        if self._use_topk_refine:
            schedule = list(config.topk_schedule)[: config.ref_num]
            assert len(schedule) == config.ref_num, (
                f"topk_schedule length ({len(schedule)}) must be >= ref_num ({config.ref_num})"
            )
            assert schedule[0] == config.proposal_num, (
                f"topk_schedule[0]={schedule[0]} must equal proposal_num={config.proposal_num}"
            )
            assert all(schedule[i + 1] <= schedule[i] for i in range(len(schedule) - 1)), (
                f"topk_schedule must be non-increasing, got {schedule}"
            )
            self._topk_schedule: List[int] = schedule
            refiners = []
            for p_count in schedule:
                stage_cfg = copy.copy(config)
                stage_cfg.proposal_num = p_count
                refiners.append(Traj_refiner(stage_cfg))
            self._trajectory_head = nn.ModuleList(refiners)
            # One lightweight scorer MLP per *intermediate* stage; supervised
            # by an imitation cross-entropy in the agent's pad_loss.
            self._stage_score_head = nn.ModuleList(
                [MLP(config.tf_d_model, config.tf_d_ffn, 1) for _ in range(config.ref_num - 1)]
            )
        else:
            self._topk_schedule = [config.proposal_num] * config.ref_num
            shared_refiner = Traj_refiner(config)
            self._trajectory_head = nn.ModuleList([shared_refiner for _ in range(config.ref_num)])
            self._stage_score_head = None

        self.scorer = Scorer(config)
        self._simulator = PDMSimulator(proposal_sampling)

        # Future feature fusion via cross-attention
        if getattr(config, "use_predictor_features", False):
            self.future_cross_attn = FutureCrossAttention(
                d_model=config.tf_d_model, num_heads=config.tf_num_head, dropout=config.tf_dropout
            )
            if getattr(config, "use_future_proposal_adapter", False):
                self.future_proposal_adapter = TrajectoryFutureAdapter(config)

        self.transform = self.make_transform()

    def make_transform(self):
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return transforms.Compose([normalize])

    def _predict_future_tokens(self, z_curr: torch.Tensor, ego_status: torch.Tensor) -> torch.Tensor:
        """Run the action-conditioned predictor: context = encoder tokens for (t0,t1),
        target = tokens at the next tubelet (t1,t2). Conditioning comes from the observed
        ego_status delta s_t1 - s_t0 (last observed action) plus the current state s_t1.

        z_curr: [B, tokens_per_slot, 1024]
        ego_status: [B, T_hist, 11] — T_hist >= 2; last two rows are t0 and t1.

        Returns z_pred: [B, tokens_per_slot, 1024] (predicted tokens at temporal slot 1).
        """
        backbone = self._backbone
        B = z_curr.shape[0]

        # action = s_t1 - s_t0, state = s_t1; both [B, 11]
        s_t0 = ego_status[:, -2]
        s_t1 = ego_status[:, -1]
        action = s_t1 - s_t0
        state = s_t1

        # Project to 1024-dim and broadcast-add to encoder tokens.
        action_emb = backbone.action_proj(action).unsqueeze(1)  # [B, 1, 1024]
        state_emb = backbone.state_proj(state).unsqueeze(1)     # [B, 1, 1024]
        z_ctx = z_curr + action_emb + state_emb

        masks_ctx, masks_tgt = backbone.build_predictor_masks(B, z_curr.device)
        # vit_predictor returns target tokens in the input embed_dim (1024).
        z_pred = backbone.predictor(z_ctx, masks_ctx, masks_tgt)
        return z_pred

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        features["lidar2img"] = features["lidar2img"][:, 1:2]
        ego_status: torch.Tensor = features["ego_status"][:, -1]

        cam_f_2 = features["camera_feature_2"]
        cam_f_1 = features["camera_feature_1"]
        cam_f_2 = self.transform(cam_f_2)
        cam_f_1 = self.transform(cam_f_1)
        camera_feature = torch.cat([cam_f_2[:, None], cam_f_1[:, None]], dim=1)

        batch_size = ego_status.shape[0]
        image_feature = self._backbone(camera_feature, img_metas=features)  # b,64,64,64

        # --- Action-conditioned predictor: predict next-tubelet latent ---
        z_pred = None
        hist_feat_for_planning = None
        future_feat_for_planning = None
        if self._config.use_predictor and hasattr(self._backbone, 'predictor'):
            z_curr = self._backbone._last_raw_tokens  # [B, tokens_per_slot, 1024]
            z_pred = self._predict_future_tokens(z_curr, features["ego_status"])
            if self._config.use_predictor_features and hasattr(self._backbone, 'future_projector'):
                hist_feat_for_planning = self._backbone.projector(z_curr)  # [B, N, embed_dims]
                future_feat_for_planning = self._backbone.future_projector(z_pred)  # [B, N, embed_dims]

        ego_feature = self.hist_encoding(ego_status)[:, None]
        bev_feature = ego_feature + self.init_feature.weight[None]

        proposal_list = []
        stage_logits_list: List[torch.Tensor] = []  # per-stage [B, P_i] selector logits
        num_stages = len(self._trajectory_head)
        for stage_idx, refine in enumerate(self._trajectory_head):
            bev_feature, proposals = refine(bev_feature, image_feature)
            proposal_list.append(proposals)

            if (
                self._config.use_predictor_features
                and getattr(self._config, "use_future_proposal_adapter", False)
                and future_feat_for_planning is not None
                and hasattr(self, "future_proposal_adapter")
                and (getattr(self._config, "future_adapter_every_stage", True) or stage_idx == num_stages - 1)
            ):
                bev_feature = self.future_proposal_adapter(
                    bev_feature,
                    proposals,
                    hist_feat_for_planning,
                    future_feat_for_planning,
                )

            if self._use_topk_refine and stage_idx < num_stages - 1:
                # Score current proposals and gather the top-k for the next stage.
                B, P_i, T, _ = proposals.shape
                D = bev_feature.shape[-1]
                bev_grouped = bev_feature.reshape(B, P_i, T, D)
                prop_feat = bev_grouped.amax(dim=-2)  # [B, P_i, D]
                stage_logit = self._stage_score_head[stage_idx](prop_feat).squeeze(-1)  # [B, P_i]
                stage_logits_list.append(stage_logit)

                K = self._topk_schedule[stage_idx + 1]
                topk_idx = stage_logit.topk(K, dim=1).indices  # [B, K]
                # Gather BEV tokens proposal-wise: [B, P_i, T, D] -> [B, K, T, D] -> [B, K*T, D]
                # Note: we deliberately *do not* overwrite proposal_list[i]; the
                # pre-gather proposals are needed both by the trajectory loss
                # (more candidates -> better diversity / closest-match signal)
                # and by the stage-imitation CE loss in pad_loss.
                gather_b = topk_idx[:, :, None, None].expand(-1, -1, T, D)
                bev_feature = bev_grouped.gather(1, gather_b).reshape(B, K * T, D)
            elif self._use_topk_refine:
                stage_logits_list.append(None)  # placeholder for the final stage

        # --- Inject predicted future features into BEV via cross-attention ---
        if (
            self._config.use_predictor_features
            and not getattr(self._config, "use_future_proposal_adapter", False)
            and future_feat_for_planning is not None
            and hasattr(self, 'future_cross_attn')
        ):
            bev_feature = self.future_cross_attn(bev_feature, future_feat_for_planning)

        proposals = proposal_list[-1]

        # Future-aware scoring
        future_feat_for_scorer = future_feat_for_planning if self._config.use_scorer_future else None

        (
            pred_logit,
            pred_agents_states,
            pred_area_logit,
            bev_semantic_map,
            agent_states,
            agent_labels,
            imi_logit,
            combined_log_score,
        ) = self.scorer(
            proposals, bev_feature, future_features=future_feat_for_scorer
        )

        output = {}
        output["proposals"] = proposals
        output["proposal_list"] = proposal_list
        output["pred_logit"] = pred_logit
        output["pred_agents_states"] = pred_agents_states
        output["pred_area_logit"] = pred_area_logit
        output["bev_semantic_map"] = bev_semantic_map
        output["agent_states"] = agent_states
        output["agent_labels"] = agent_labels
        output["z_pred"] = z_pred  # raw 1024-dim predicted tokens (None if predictor disabled)
        output["imi_logit"] = imi_logit  # [B, P_last] or None
        output["combined_log_score"] = combined_log_score  # [B, P_last] or None
        output["stage_logits"] = stage_logits_list  # list of [B, P_i] for i < num_stages-1

        # Final per-proposal pdm score for trajectory selection. When the
        # multi-expert scorer is enabled with log-space aggregation, prefer
        # the gtrs-style combined score over the raw `final` head sigmoid.
        if (
            getattr(self._config, "use_log_space_pdm", False)
            and combined_log_score is not None
        ):
            # combined_log_score is already log-space (monotonic with quality);
            # softmax across proposals gives a probability-like ranking and
            # is bounded for downstream calibration math.
            pdm_score = combined_log_score.softmax(dim=-1)
        else:
            pdm_score = torch.sigmoid(pred_logit)[:, :, -1]

        if 'past_ego_simulated_states' in features and features['past_ego_simulated_states'] is not None:
            pdm_score = self.calibrate_score(features, proposals, pdm_score)

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score

        return output

    def compute_target_features(
        self,
        cam_f_0: torch.Tensor,
        cam_f_1: torch.Tensor,
        cam_f_future: torch.Tensor,
    ) -> torch.Tensor:
        """Build the target video and run the frozen / EMA target encoder.

        Default layout is [t0, t1, t1, t2]. With tubelet_size=2 this gives two
        temporal slots: slot 0 = current context [t0,t1], slot 1 = future target
        [t1,t2]. `encode_target_video()` returns only the future slot.

        cam_f_0: [B, C, H, W] — previous observed frame (t0), unnormalized.
        cam_f_1: [B, C, H, W] — current frame (t1), unnormalized.
        cam_f_future: [B, C, H, W] — future frame (t2).

        Returns z_target: [B, tokens_per_slot, 1024] (detached; no grads).
        """
        cam_f_0 = self.transform(cam_f_0)
        cam_f_1 = self.transform(cam_f_1)
        cam_f_future = self.transform(cam_f_future)
        video = torch.cat(
            [cam_f_0[:, None], cam_f_1[:, None], cam_f_1[:, None], cam_f_future[:, None]],
            dim=1,
        )  # [B, 4, C, H, W]
        B, N, C, H, W = video.shape
        video = video.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, 4, H, W]
        return self._backbone.encode_target_video(video).detach()

    def predictor_loss(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """L1-style (smooth L1) latent prediction loss with optional per-sample mask.

        valid_mask: [B] bool/float. Samples with mask==0 are excluded from the loss.
        Returns 0 when no sample is valid (so the loss term contributes nothing).
        """
        if valid_mask is None:
            return F.smooth_l1_loss(z_pred, z_target)
        valid = valid_mask.to(z_pred.dtype).view(-1)
        if valid.sum() < 1:
            return z_pred.sum() * 0.0
        # Per-element smooth L1 then mean over valid samples only.
        per_sample = F.smooth_l1_loss(z_pred, z_target, reduction="none").mean(dim=(1, 2))  # [B]
        return (per_sample * valid).sum() / valid.sum().clamp_min(1.0)

    @torch.no_grad()
    def ema_update(self, momentum: Optional[float] = None):
        if momentum is None:
            momentum = self._config.target_ema_momentum
        self._backbone.ema_update_target_encoder(momentum)

    def calibrate_score(self, features, proposals, pdm_score):
        past_ego_simulated_states = features['past_ego_simulated_states']
        observation_interval = features['observation_interval']
        metric_cache: MetricCache = features['metric_cache']
        initial_ego_state = metric_cache.ego_state

        if past_ego_simulated_states is None:
            return pdm_score

        # TODO: 1. simulate states; 2. calculate EC; 3. Calibrate pdm_score
        trajectory_states = []
        for model_trajectory in proposals.squeeze():
            pred_states = fast_transform_trajectory(
                Trajectory(model_trajectory.float().cpu().numpy()),
                self._simulator.proposal_sampling,
                initial_ego_state,
            )
            trajectory_states.append(pred_states)

        trajectory_states = np.stack(trajectory_states, axis=0)
        extended = np.zeros((*trajectory_states.shape[:-1], 11), dtype=trajectory_states.dtype)
        extended[:, :, :3] = trajectory_states

        simulated_states = self._simulator.simulate_proposals(extended, initial_ego_state)  # 32,41,11

        for idx, sim_state in enumerate(simulated_states):
            interval_length = 0.1
            overlap_start = int(observation_interval / interval_length)

            current_states = past_ego_simulated_states
            next_states = sim_state

            # Ensure they have the same shape
            assert (
                current_states.shape == next_states.shape
            ), "Trajectories must be of equal length"

            # Extract only the overlapping part
            current_states_overlap = current_states[overlap_start:]
            next_states_overlap = next_states[:-overlap_start]

            # Define corresponding time points for overlap
            n_overlap = current_states_overlap.shape[
                0
            ]  # Compute the actual number of overlapping steps
            time_point_s = (
                np.arange(n_overlap) * interval_length
            )  # Generate aligned time steps

            # Compute two-frame extended comfort
            two_frame_comfort = ego_is_two_frame_extended_comfort(
                current_states_overlap[None, :],
                next_states_overlap[None, :],
                time_point_s,
            )[0].astype(np.float64)
            pdm_score[:, idx] = (14.0 * pdm_score[:, idx] + 2.0 * two_frame_comfort) / 16.0

        return pdm_score

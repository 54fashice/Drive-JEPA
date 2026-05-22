from typing import Dict, Optional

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


class EgoRolloutHead(nn.Module):
    """Causal ego-state rollout from history/current ego states.

    The head predicts future ego status vectors in the same 11-dim format used by
    `features["ego_status"]` and `targets["future_ego_status_seq"]`.
    """

    def __init__(self, state_dim: int = 11, history_frames: int = 2, future_frames: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.history_frames = history_frames
        self.future_frames = future_frames
        self.net = nn.Sequential(
            nn.Linear(history_frames * state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, future_frames * state_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ego_status: torch.Tensor) -> torch.Tensor:
        """Predict future ego status sequence.

        ego_status: [B, T_hist, 11]
        returns: [B, K, 11]
        """
        B = ego_status.shape[0]
        if ego_status.shape[1] >= self.history_frames:
            hist = ego_status[:, -self.history_frames :]
        else:
            pad = ego_status[:, :1].expand(-1, self.history_frames - ego_status.shape[1], -1)
            hist = torch.cat([pad, ego_status], dim=1)
        delta = self.net(hist.reshape(B, -1)).view(B, self.future_frames, self.state_dim)
        current = ego_status[:, -1:, :]
        return current + delta


class DriveJEPAModel(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        self._config = config
        self.poses_num = config.num_poses
        self.state_size = 3

        self._backbone = ImgEncoder(config)
        self.hist_encoding = nn.Linear(11, config.tf_d_model)
        self.init_feature = nn.Embedding(self.poses_num * config.proposal_num, config.tf_d_model)

        shared_refiner = Traj_refiner(config)
        self._trajectory_head = nn.ModuleList([shared_refiner for _ in range(config.ref_num)])

        self.scorer = Scorer(config)
        self._simulator = PDMSimulator(proposal_sampling)

        # Future feature fusion via cross-attention
        if getattr(config, "use_predictor_features", False):
            self.future_cross_attn = FutureCrossAttention(
                d_model=config.tf_d_model, num_heads=config.tf_num_head, dropout=config.tf_dropout
            )

        if getattr(config, "use_predictor", False) and getattr(config, "use_multi_step_predictor", False):
            self.predictor_future_frames = int(getattr(config, "predictor_future_frames", 4))
            if getattr(config, "use_ego_rollout_head", True):
                self.ego_rollout_head = EgoRolloutHead(
                    state_dim=getattr(config, "action_dim", 11),
                    history_frames=getattr(config, "ego_rollout_history_frames", 2),
                    future_frames=self.predictor_future_frames,
                    hidden_dim=config.tf_d_ffn,
                )
            if getattr(config, "predictor_use_step_embedding", True):
                self.predictor_step_embed = nn.Embedding(self.predictor_future_frames, 1024)

        self.transform = self.make_transform()

    def make_transform(self):
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return transforms.Compose([normalize])

    def _predict_next_window_tokens(
        self,
        z_curr: torch.Tensor,
        prev_state: torch.Tensor,
        next_state: torch.Tensor,
        step_idx: Optional[int] = None,
    ) -> torch.Tensor:
        """Predict the next sliding two-frame latent window.

        z_curr: [B, tokens_per_slot, 1024]
        prev_state/next_state: [B, 11].  The predictor condition uses both the
        previous state and the implied ego motion next_state - prev_state.
        """
        backbone = self._backbone
        B = z_curr.shape[0]

        action = next_state - prev_state
        state = prev_state

        # Project to 1024-dim and broadcast-add to encoder tokens.
        action_emb = backbone.action_proj(action).unsqueeze(1)  # [B, 1, 1024]
        state_emb = backbone.state_proj(state).unsqueeze(1)     # [B, 1, 1024]
        z_ctx = z_curr + action_emb + state_emb
        if step_idx is not None and hasattr(self, "predictor_step_embed"):
            step = min(step_idx, self.predictor_step_embed.num_embeddings - 1)
            step_ids = torch.full((B,), step, dtype=torch.long, device=z_curr.device)
            z_ctx = z_ctx + self.predictor_step_embed(step_ids).unsqueeze(1)

        masks_ctx, masks_tgt = backbone.build_predictor_masks(B, z_curr.device)
        # vit_predictor returns target tokens in the input embed_dim (1024).
        z_pred = backbone.predictor(z_ctx, masks_ctx, masks_tgt)
        return z_pred

    def _constant_velocity_ego_rollout(self, ego_status: torch.Tensor, future_frames: int) -> torch.Tensor:
        """Fallback causal ego rollout used when the learned head is disabled."""
        current = ego_status[:, -1]
        if ego_status.shape[1] >= 2:
            delta = ego_status[:, -1] - ego_status[:, -2]
        else:
            delta = torch.zeros_like(current)
        steps = torch.arange(1, future_frames + 1, device=ego_status.device, dtype=ego_status.dtype).view(1, -1, 1)
        return current[:, None, :] + steps * delta[:, None, :]

    def _rollout_future_ego(self, ego_status: torch.Tensor) -> torch.Tensor:
        future_frames = int(getattr(self._config, "predictor_future_frames", 1))
        if getattr(self._config, "use_ego_rollout_head", True) and hasattr(self, "ego_rollout_head"):
            return self.ego_rollout_head(ego_status)
        return self._constant_velocity_ego_rollout(ego_status, future_frames)

    def _predict_future_tokens(self, z_curr: torch.Tensor, ego_status: torch.Tensor) -> torch.Tensor:
        """Backward-compatible single-step predictor.

        Context is the encoded [t0,t1] latent window and the target is [t1,t2].
        """
        s_t0 = ego_status[:, -2]
        s_t1 = ego_status[:, -1]
        s_t2_hat = s_t1 + (s_t1 - s_t0)
        return self._predict_next_window_tokens(z_curr, s_t1, s_t2_hat, step_idx=0)

    def _predict_future_tokens_multistep(
        self,
        z_curr: torch.Tensor,
        ego_status: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared-weight autoregressive latent rollout.

        Returns:
            z_pred_seq: [B, K, tokens_per_slot, 1024]
            future_ego_seq: [B, K, 11]
        """
        future_ego_seq = self._rollout_future_ego(ego_status)
        z_step = z_curr
        z_preds = []
        current_state = ego_status[:, -1]
        for step in range(future_ego_seq.shape[1]):
            prev_state = current_state if step == 0 else future_ego_seq[:, step - 1]
            next_state = future_ego_seq[:, step]
            z_step = self._predict_next_window_tokens(z_step, prev_state, next_state, step_idx=step)
            z_preds.append(z_step)
        return torch.stack(z_preds, dim=1), future_ego_seq

    def _project_future_tokens_for_planning(self, z_pred: torch.Tensor) -> torch.Tensor:
        """Project 1024-d predictor tokens to planning dimension, optionally subsampling tokens."""
        stride = max(1, int(getattr(self._config, "predictor_future_token_stride", 1)))
        if z_pred.dim() == 4:
            # [B, K, N, 1024] -> [B, K*N/stride, D]
            z_plan = z_pred[:, :, ::stride, :]
            B, K, N, C = z_plan.shape
            z_plan = z_plan.reshape(B, K * N, C)
        else:
            z_plan = z_pred[:, ::stride, :]
        return self._backbone.future_projector(z_plan)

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
        z_pred_seq = None
        pred_future_ego_status_seq = None
        future_feat_for_planning = None
        if self._config.use_predictor and hasattr(self._backbone, 'predictor'):
            z_curr = self._backbone._last_raw_tokens  # [B, tokens_per_slot, 1024]
            if getattr(self._config, "use_multi_step_predictor", False):
                z_pred_seq, pred_future_ego_status_seq = self._predict_future_tokens_multistep(
                    z_curr, features["ego_status"]
                )
                z_pred = z_pred_seq[:, 0]
            else:
                z_pred = self._predict_future_tokens(z_curr, features["ego_status"])
            if self._config.use_predictor_features and hasattr(self._backbone, 'future_projector'):
                future_source = z_pred_seq if z_pred_seq is not None else z_pred
                future_feat_for_planning = self._project_future_tokens_for_planning(future_source)  # [B, N_future, D]

        ego_feature = self.hist_encoding(ego_status)[:, None]
        bev_feature = ego_feature + self.init_feature.weight[None]

        proposal_list = []
        for _, refine in enumerate(self._trajectory_head):
            bev_feature, proposals = refine(bev_feature, image_feature)
            proposal_list.append(proposals)

        # --- Inject predicted future features into BEV via cross-attention ---
        if self._config.use_predictor_features and future_feat_for_planning is not None and hasattr(self, 'future_cross_attn'):
            bev_feature = self.future_cross_attn(bev_feature, future_feat_for_planning)

        proposals = proposal_list[-1]

        # Future-aware scoring
        future_feat_for_scorer = future_feat_for_planning if self._config.use_scorer_future else None

        pred_logit, pred_agents_states, pred_area_logit, bev_semantic_map, agent_states, agent_labels = self.scorer(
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
        output["z_pred_seq"] = z_pred_seq
        output["pred_future_ego_status_seq"] = pred_future_ego_status_seq
        output["future_features"] = future_feat_for_planning

        pdm_score = torch.sigmoid(pred_logit)[:, :, -1]

        if 'past_ego_simulated_states' in features and features['past_ego_simulated_states'] is not None:
            pdm_score = self.calibrate_score(features, proposals, pdm_score)

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score

        return output

    def _normalize_camera_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 5:
            B, T, C, H, W = tensor.shape
            return self.transform(tensor.reshape(B * T, C, H, W)).reshape(B, T, C, H, W)
        return self.transform(tensor)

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
        cam_f_0 = self._normalize_camera_tensor(cam_f_0)
        cam_f_1 = self._normalize_camera_tensor(cam_f_1)
        cam_f_future = self._normalize_camera_tensor(cam_f_future)
        video = torch.cat(
            [cam_f_0[:, None], cam_f_1[:, None], cam_f_1[:, None], cam_f_future[:, None]],
            dim=1,
        )  # [B, 4, C, H, W]
        B, N, C, H, W = video.shape
        video = video.permute(0, 2, 1, 3, 4).contiguous()  # [B, C, 4, H, W]
        return self._backbone.encode_target_video(video).detach()

    def compute_target_features_sequence(
        self,
        cam_f_0: torch.Tensor,
        cam_f_1: torch.Tensor,
        cam_f_future_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Encode sliding-window target latents for multi-step rollout.

        Input frames are [t0, t1] from features plus future frames [t2..t{K+1}].
        Targets are EMA latents for [t1,t2], [t2,t3], ... [tK,t{K+1}].

        Returns: [B, K, tokens_per_slot, 1024]
        """
        if cam_f_future_seq.dim() != 5:
            raise ValueError(f"cam_f_future_seq must be [B,K,C,H,W], got {tuple(cam_f_future_seq.shape)}")
        B, K, C, H, W = cam_f_future_seq.shape
        frames = torch.cat([cam_f_0[:, None], cam_f_1[:, None], cam_f_future_seq], dim=1)  # [B,K+2,C,H,W]
        frames = self._normalize_camera_tensor(frames)

        videos = []
        for step in range(K):
            videos.append(
                torch.stack(
                    [
                        frames[:, step],
                        frames[:, step + 1],
                        frames[:, step + 1],
                        frames[:, step + 2],
                    ],
                    dim=1,
                )
            )
        video = torch.stack(videos, dim=1).reshape(B * K, 4, C, H, W)
        video = video.permute(0, 2, 1, 3, 4).contiguous()
        target = self._backbone.encode_target_video(video).detach()
        return target.reshape(B, K, target.shape[1], target.shape[2])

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

    def predictor_sequence_loss(
        self,
        z_pred_seq: torch.Tensor,
        z_target_seq: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Multi-step smooth-L1 latent loss.

        z_pred_seq/z_target_seq: [B, K, N, 1024]
        valid_mask: [B, K]. Missing future frames are excluded. Validity is made
        cumulative because step k's target window depends on all earlier future frames.
        """
        B, K = z_pred_seq.shape[:2]
        if valid_mask is None:
            valid = torch.ones((B, K), dtype=z_pred_seq.dtype, device=z_pred_seq.device)
        else:
            valid = valid_mask.to(z_pred_seq.dtype).to(z_pred_seq.device)
            if valid.dim() == 1:
                valid = valid[:, None].expand(-1, K)
            valid = torch.cumprod(valid[:, :K], dim=1)
        if valid.sum() < 1:
            return z_pred_seq.sum() * 0.0

        per_step = F.smooth_l1_loss(z_pred_seq, z_target_seq, reduction="none").mean(dim=(2, 3))
        decay = float(getattr(self._config, "predictor_step_weight_decay", 0.0))
        if decay > 0:
            step_weights = torch.exp(-decay * torch.arange(K, dtype=z_pred_seq.dtype, device=z_pred_seq.device))
            valid = valid * step_weights[None]
        return (per_step * valid).sum() / valid.sum().clamp_min(1.0)

    def ego_rollout_loss(
        self,
        pred_ego_seq: torch.Tensor,
        target_ego_seq: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Smooth-L1 loss for the causal ego rollout head."""
        B, K = pred_ego_seq.shape[:2]
        if valid_mask is None:
            valid = torch.ones((B, K), dtype=pred_ego_seq.dtype, device=pred_ego_seq.device)
        else:
            valid = valid_mask.to(pred_ego_seq.dtype).to(pred_ego_seq.device)
            if valid.dim() == 1:
                valid = valid[:, None].expand(-1, K)
            valid = valid[:, :K]
        if valid.sum() < 1:
            return pred_ego_seq.sum() * 0.0
        per_step = F.smooth_l1_loss(pred_ego_seq, target_ego_seq[:, :K], reduction="none").mean(dim=-1)
        return (per_step * valid).sum() / valid.sum().clamp_min(1.0)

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

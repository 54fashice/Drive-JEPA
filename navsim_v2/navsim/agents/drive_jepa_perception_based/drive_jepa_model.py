from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from vjepa2.src.masks.utils import apply_masks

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


def _generate_random_masks(batch_size, num_patches, mask_ratio, device):
    """Generate random context/target mask indices for the predictor.

    Returns:
        masks_ctx: list of one tensor [B, N_ctx] – indices of context patches
        masks_tgt: list of one tensor [B, N_tgt] – indices of target patches
    """
    num_keep = max(1, int(num_patches * (1 - mask_ratio)))
    noise = torch.rand(batch_size, num_patches, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ctx_ids = ids_shuffle[:, :num_keep].sort(dim=1).values
    tgt_ids = ids_shuffle[:, num_keep:].sort(dim=1).values
    return [ctx_ids], [tgt_ids]


class FutureCrossAttention(nn.Module):
    """Cross-attention: BEV queries attend to predictor's predicted future tokens."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, bev_feature, future_feature):
        """
        bev_feature: [B, N_bev, D]
        future_feature: [B, N_future, D]
        """
        attn_out, _ = self.cross_attn(query=bev_feature, key=future_feature, value=future_feature)
        return self.norm(bev_feature + self.dropout(attn_out))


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

        self.transform = self.make_transform()

    def make_transform(self):
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return transforms.Compose([normalize])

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

        # --- Auxiliary predictor forward (training only) ---
        pred_aux_loss = None
        if self.training and self._config.use_predictor and hasattr(self._backbone, 'predictor'):
            pred_aux_loss = self._predictor_forward(camera_feature)

        ego_feature = self.hist_encoding(ego_status)[:, None]
        bev_feature = ego_feature + self.init_feature.weight[None]

        proposal_list = []
        for _, refine in enumerate(self._trajectory_head):
            bev_feature, proposals = refine(bev_feature, image_feature)
            proposal_list.append(proposals)

        # --- Fuse predictor future features into BEV via cross-attention ---
        if self._config.use_predictor_features and hasattr(self, 'future_cross_attn'):
            future_feat = getattr(self._backbone, '_future_features', None)
            if future_feat is not None:
                bev_feature = self.future_cross_attn(bev_feature, future_feat)

        proposals = proposal_list[-1]

        # Get future features for scorer
        future_feat_for_scorer = None
        if self._config.use_scorer_future:
            future_feat_for_scorer = getattr(self._backbone, '_future_features', None)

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

        pdm_score = torch.sigmoid(pred_logit)[:, :, -1]
        
        if 'past_ego_simulated_states' in features and features['past_ego_simulated_states'] is not None:
            pdm_score = self.calibrate_score(features, proposals, pdm_score)

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score
        output["pred_aux_loss"] = pred_aux_loss

        return output

    @torch.no_grad()
    def _target_encoder_forward(self, video_tensor):
        """Run frozen target encoder and return all patch tokens [B, N, D]."""
        return self._backbone.target_encoder(video_tensor)  # [B, num_patches, 1024]

    def _predictor_forward(self, camera_feature):
        """Compute auxiliary latent prediction loss.

        Uses cached encoder tokens (from the main forward) and frozen target_encoder
        to compute a latent prediction loss via the predictor.
        """
        # Reuse the raw 1024-dim encoder tokens from the main forward pass
        encoder_tokens = self._backbone._last_raw_tokens  # [B, num_patches, 1024]
        video = self._backbone._last_video_input           # [B, C, N, H, W]
        B = encoder_tokens.shape[0]

        # 1. Target tokens from frozen target encoder (no grad)
        with torch.no_grad():
            target_tokens = self._target_encoder_forward(video)  # [B, num_patches, 1024]

        num_patches = encoder_tokens.shape[1]
        mask_ratio = self._config.pred_mask_ratio

        # 2. Generate random masks
        masks_ctx, masks_tgt = _generate_random_masks(B, num_patches, mask_ratio, encoder_tokens.device)

        # 3. Predictor forward: predict target tokens from context tokens
        ctx_tokens = apply_masks(encoder_tokens, masks_ctx)  # [B, N_ctx, 1024]
        pred_tokens = self._backbone.predictor(ctx_tokens, masks_ctx, masks_tgt)  # [B, N_tgt, 1024]

        # 4. Extract target tokens at masked positions
        with torch.no_grad():
            actual_tgt = apply_masks(target_tokens, masks_tgt)  # [B, N_tgt, 1024]

        # Smooth L1 loss (huber loss)
        loss = F.smooth_l1_loss(pred_tokens, actual_tgt)
        return loss
    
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

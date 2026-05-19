from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Union

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
from navsim.agents.drive_jepa_perception_based.drive_jepa_features import DriveJEPAFeatureBuilder, DriveJEPATargetBuilder
from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel
from navsim.agents.transfuser.transfuser_loss import _agent_loss
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.utils import mean_time_every_5_calls

from .score_module.compute_navsim_score import get_scores, get_sub_score


class DriveJEPAAgent(AbstractAgent):
    def __init__(
        self,
        config: DriveJEPAConfig,
        lr: float,
        checkpoint_path: str = None,
    ):
        super().__init__(config.trajectory_sampling)
        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path

        cache_data = False

        if not cache_data:
            self._pad_model = DriveJEPAModel(config)

        if not cache_data and self._checkpoint_path == "":  # only for training
            self.bce_logit_loss = nn.BCEWithLogitsLoss()

            self.persistent_pool = ProcessPoolExecutor(max_workers=16)

            metric_cache = MetricCacheLoader(Path(os.getenv("NAVSIM_EXP_ROOT") + "/Drive-JEPA-cache/train_metric_cache_v2_pruned"))
            self.train_metric_cache_paths = metric_cache.metric_cache_paths
            self.test_metric_cache_paths = metric_cache.metric_cache_paths

            self._log_param_counts()
        
        poses = np.load("./data/8192.npy")
        self.anchors = poses[:, 4::5]

    def _log_param_counts(self):
        """Log trainable vs frozen parameter counts."""
        trainable = 0
        frozen = 0
        for p in self._pad_model.parameters():
            if p.requires_grad:
                trainable += p.numel()
            else:
                frozen += p.numel()
        print(f"[DriveJEPA] Trainable params: {trainable:,} | Frozen params: {frozen:,} | Total: {trainable + frozen:,}")
        if self._config.use_predictor and hasattr(self._pad_model._backbone, 'predictor'):
            pred_p = sum(p.numel() for p in self._pad_model._backbone.predictor.parameters())
            te_p = sum(p.numel() for p in self._pad_model._backbone.target_encoder.parameters())
            print(f"[DriveJEPA]   Predictor: {pred_p:,} params (trainable)")
            print(f"[DriveJEPA]   Target encoder: {te_p:,} params (frozen)")
        if self._config.use_predictor_features:
            fp_p = sum(p.numel() for p in self._pad_model._backbone.future_projector.parameters())
            fca_p = sum(p.numel() for p in self._pad_model.future_cross_attn.parameters())
            print(f"[DriveJEPA]   Future projector: {fp_p:,} params (trainable)")
            print(f"[DriveJEPA]   Future cross-attn: {fca_p:,} params (trainable)")
        if self._config.use_scorer_future and hasattr(self._pad_model.scorer, 'future_scorer_attn'):
            fsa_p = sum(p.numel() for p in self._pad_model.scorer.future_scorer_attn.parameters())
            print(f"[DriveJEPA]   Future scorer attn: {fsa_p:,} params (trainable)")

    def name(self) -> str:
        """Inherited, see superclass."""
        return 'drive_jepa_perception_based_agent' 

    def initialize(self) -> None:
        """Inherited, see superclass."""

        if self._checkpoint_path != "":
            if torch.cuda.is_available():
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path)["state_dict"]
            else:
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))[
                    "state_dict"
                ]
            self.load_state_dict({k.replace("agent._pad_model", "_pad_model"): v for k, v in state_dict.items()})

    def get_sensor_config(self):
        """Inherited, see superclass."""
        # cam_f0 indices 2,3 are t0,t1 (history). When the action-conditioned predictor
        # is on, also load frame 4 (= num_history_frames, the first future frame t2)
        # so the target encoder can be supervised on (t1, t2) during training.
        cam_f0_iters = [2, 3, 4] if getattr(self._config, "use_predictor", False) else [2, 3]
        return SensorConfig(
            cam_f0=cam_f0_iters,
            cam_l0=[3],
            cam_l1=[],
            cam_l2=[],
            cam_r0=[3],
            cam_r1=[],
            cam_r2=[],
            cam_b0=[3],
            lidar_pc=[],
        )

    def get_target_builders(self):
        return [DriveJEPATargetBuilder(config=self._config)]

    def get_feature_builders(self):
        return [DriveJEPAFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self._pad_model(features)

    def worker_map(self, data_points):
        # Split data_points into chunks of size 2
        chunks = [data_points[i : i + 2] for i in range(0, len(data_points), 2)]

        # Submit all tasks at once and collect results more efficiently
        futures = [self.persistent_pool.submit(get_scores, chunk) for chunk in chunks]

        # Use list comprehension with extend for faster flattening
        all_res = [item for future in futures for item in future.result()]

        return all_res

    def compute_score(self, targets, proposals, test=True):
        if self.training:
            metric_cache_paths = self.train_metric_cache_paths
        else:
            metric_cache_paths = self.test_metric_cache_paths

        target_trajectory = targets["trajectory"]
        proposals = proposals.detach()

        data_points = [
            {"token": metric_cache_paths[token], "poses": poses, "test": test}
            for token, poses in zip(targets["token"], proposals.float().cpu().numpy())
        ]

        all_res = self.worker_map(data_points)

        target_scores = torch.FloatTensor(np.stack([res[0] for res in all_res])).to(proposals.device)
        final_scores = target_scores[:, :, -1]
        best_scores = torch.amax(final_scores, dim=-1)
        scores_index = [res[-1] for res in all_res]

        if test:
            l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]
            return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
        else:
            key_agent_corners = torch.FloatTensor(np.stack([res[1] for res in all_res])).to(proposals.device)
            key_agent_labels = torch.BoolTensor(np.stack([res[2] for res in all_res])).to(proposals.device)
            all_ego_areas = torch.BoolTensor(np.stack([res[3] for res in all_res])).to(proposals.device)
            return final_scores, best_scores, target_scores, key_agent_corners, key_agent_labels, all_ego_areas, scores_index

    def score_loss(self, pred_logit, agents_state, pred_area_logits, target_scores, gt_states, gt_valid, gt_ego_areas):
        if agents_state is not None:
            pred_states = agents_state[..., :-1].reshape(gt_states.shape)
            pred_logits = agents_state[..., -1:].reshape(gt_valid.shape)

            pred_l1_loss = F.l1_loss(pred_states, gt_states, reduction="none")[gt_valid]

            if len(pred_l1_loss):
                pred_l1_loss = pred_l1_loss.mean()
            else:
                pred_l1_loss = pred_states.mean() * 0

            pred_ce_loss = F.binary_cross_entropy_with_logits(pred_logits, gt_valid.to(torch.float32), reduction="mean")

        else:
            pred_ce_loss = 0
            pred_l1_loss = 0

        if pred_area_logits is not None:
            pred_area_logits = pred_area_logits.reshape(gt_ego_areas.shape)

            pred_area_loss = F.binary_cross_entropy_with_logits(
                pred_area_logits, gt_ego_areas.to(torch.float32), reduction="mean"
            )
        else:
            pred_area_loss = 0

        sub_score_loss = self.bce_logit_loss(
            pred_logit, target_scores[..., -pred_logit.shape[-1] :]
        )  # .mean()[..., -6:]
        final_score_loss = self.bce_logit_loss(pred_logit[..., -1], target_scores[..., -1])  # .mean()

        return sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss

    def diversity_loss(self, proposals):
        dist = torch.linalg.norm(proposals[:, :, None] - proposals[:, None], dim=-1, ord=1).mean(-1)

        dist = dist + (dist == 0)

        # dist[dist==0]=10000

        inter_loss = -dist.amin(1).amin(1).mean()

        return inter_loss

    @staticmethod
    def _imitation_soft_label(proposals, target_trajectory):
        """Build a softmax soft-label over proposals from negative L2 distance to GT.

        proposals: [B, P, T, D] -- candidate trajectories.
        target_trajectory: [B, T, D] -- ground-truth (expert) trajectory.
        Returns: [B, P] non-negative softmax weights summing to 1 per batch.
        """
        # L2 over (T, D), summed (not meaned) so that the softmax temperature is
        # comparable across configs irrespective of trajectory length.
        l2 = torch.linalg.norm(proposals - target_trajectory[:, None], dim=-1).sum(-1)  # [B, P]
        return (-l2).softmax(dim=-1)

    @staticmethod
    def imitation_ce_loss(logits, soft_label):
        """Cross-entropy of `logits` (any [B, P] real tensor) against a soft label."""
        log_probs = F.log_softmax(logits, dim=-1)
        return -(soft_label * log_probs).sum(-1).mean()

    def trajectory_loss_topk(self, proposals, proposal_list, target_trajectory, config, final_scores): 
        with torch.no_grad():
            # Select top-k proposals per batch element based on final_scores
            k = min(4, proposals.size(1))
            topk_scores, topk_indices = torch.topk(final_scores, k=k, dim=1)
            topk_proposals = proposals.gather(
                dim=1,
                index=topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, proposals.size(2), proposals.size(3)),
            )

        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        for proposals_i in proposal_list:
            # original loss using ground-truth trajectory (kept but unused)
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            # Compute loss for each of the top-k proposals used as target_trajectory,
            # weighted directly by their scores in [0, 1] (no normalization).
            diff = proposals_i[:, None] - topk_proposals[:, :, None]  # (B, k, P, T, D)
            per_k_min = (
                torch.linalg.norm(diff, dim=-1, ord=1)  # (B, k, P, T)
                .mean(-1)                               # (B, k, P)
                .amin(-1)                               # (B, k)
            )
            weighted_per_k = per_k_min * topk_scores    # (B, k)
            min_loss += weighted_per_k.sum(dim=1).mean()  # scalar
            min_loss = 0.5 * min_loss

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list

    def trajectory_loss_anchors(self, proposal_list, target_trajectory, config, scores_index): 
        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        for proposals_i, idx_arr in zip(proposal_list, scores_index):
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            pseudo_min_loss = 0 
            # Use scores_index to build pseudo targets from anchors
            for i, idx_arr in enumerate(scores_index):
                if idx_arr.shape[0] == 0:
                    continue

                if idx_arr.shape[0] > 4:
                    sampled_idx = np.random.choice(idx_arr, size=4, replace=False)
                else:
                    sampled_idx = idx_arr

                # self.anchors: numpy; convert to torch on same device/dtype as proposals_i
                anchors_np = self.anchors[sampled_idx]
                pseudo_targets = torch.from_numpy(anchors_np).to(
                    device=proposals_i.device, dtype=proposals_i.dtype
                )

                # proposals_i: (B, P, T, D)
                # pseudo_targets: (K, T, D)
                diff = proposals_i[i, None] - pseudo_targets[:, None]  # (B, K, P, T, D)
                pseudo_min_loss += (
                    torch.linalg.norm(diff, dim=-1, ord=1)   # (B, K, P, T)
                    .mean(-1)                                # (B, K, P)
                    .amin(-1)                                # (B, K)
                    .mean()                                  # scalar
                )
            
            min_loss += 0.5 * pseudo_min_loss / len(scores_index) 

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list
    
    def pad_loss(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], pred: Dict[str, torch.Tensor], config: DriveJEPAConfig):
        proposals = pred["proposals"]
        proposal_list = pred["proposal_list"]
        target_trajectory = targets["trajectory"]

        final_scores, best_scores, target_scores, gt_states, gt_valid, gt_ego_areas, scores_index = self.compute_score(
            targets, proposals.detach(), test=False
        )
        
        proposals = proposals.detach()
        
        trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list = self.trajectory_loss_anchors(proposal_list, target_trajectory, config, scores_index)

        min_loss0 = min_loss_list[0]
        inter_loss0 = inter_loss_list[0]
        # min_loss1 = min_loss_list[1]
        # inter_loss1 = inter_loss_list[1]

        if "pred_logit" in pred.keys():
            sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss = self.score_loss(
                pred["pred_logit"],
                pred["pred_agents_states"],
                pred["pred_area_logit"],
                target_scores,
                gt_states,
                gt_valid,
                gt_ego_areas,
            )
        else:
            sub_score_loss = final_score_loss = pred_ce_loss = pred_l1_loss = pred_area_loss = 0

        if pred["agent_states"] is not None:
            agent_class_loss, agent_box_loss = _agent_loss(targets, pred, config)
        else:
            agent_class_loss = 0
            agent_box_loss = 0

        if pred["bev_semantic_map"] is not None:
            bev_semantic_loss = F.cross_entropy(pred["bev_semantic_map"], targets["bev_semantic_map"].long())
        else:
            bev_semantic_loss = 0

        # Auxiliary latent prediction loss from action-conditioned predictor.
        # Always computed inside compute_loss (not in forward) because the supervision
        # target (frame t2) is only available via the target builder, i.e. on training data.
        pred_aux_loss = self._predictor_aux_loss(features, targets, pred)

        # ---- A: Trajectory imitation CE on the final-stage scorer's imi head ----
        imi_weight = getattr(config, "trajectory_imi_weight", 0.0)
        imi_loss = proposals.sum() * 0.0
        stage_imi_loss = proposals.sum() * 0.0
        if imi_weight > 0:
            imi_logit = pred.get("imi_logit", None)
            if imi_logit is not None:
                soft_label_final = self._imitation_soft_label(
                    proposals.detach(), target_trajectory.detach()
                )
                imi_loss = self.imitation_ce_loss(imi_logit, soft_label_final)

            # ---- D: Per-stage imitation CE on top-k stage scorers ----
            stage_logits = pred.get("stage_logits", []) or []
            stage_proposals_list = pred.get("proposal_list", []) or []
            stage_terms = []
            for i, logits_i in enumerate(stage_logits):
                if logits_i is None:  # final-stage placeholder
                    continue
                if i >= len(stage_proposals_list):
                    continue
                props_i = stage_proposals_list[i]
                # logits_i: [B, P_i] supervises ranking of the pre-gather P_i
                # proposals against the GT trajectory via softmax cross-entropy.
                if logits_i.shape[-1] != props_i.shape[1]:
                    continue
                sl = self._imitation_soft_label(
                    props_i.detach(), target_trajectory.detach()
                )
                stage_terms.append(self.imitation_ce_loss(logits_i, sl))
            if stage_terms:
                stage_imi_loss = torch.stack(stage_terms).mean()

        loss = (
            config.trajectory_weight * trajectory_loss
            + config.sub_score_weight * sub_score_loss
            + config.final_score_weight * final_score_loss
            + config.pred_ce_weight * pred_ce_loss
            + config.pred_l1_weight * pred_l1_loss
            + config.pred_area_weight * pred_area_loss
            + config.agent_class_weight * agent_class_loss
            + config.agent_box_weight * agent_box_loss
            + config.bev_semantic_weight * bev_semantic_loss
            + config.pred_aux_weight * pred_aux_loss
            + imi_weight * imi_loss
            + imi_weight * stage_imi_loss
        )

        pdm_score = pred["pdm_score"].detach()
        top_proposals = torch.argmax(pdm_score, dim=1)
        score = final_scores[np.arange(len(final_scores)), top_proposals].mean()
        best_score = best_scores.mean()

        loss_dict = {
            "loss": loss,
            "trajectory_loss": trajectory_loss,
            "sub_score_loss": sub_score_loss,
            "final_score_loss": final_score_loss,
            "pred_ce_loss": pred_ce_loss,
            "pred_l1_loss": pred_l1_loss,
            "pred_area_loss": pred_area_loss,
            "pred_aux_loss": pred_aux_loss,
            "imi_loss": imi_loss,
            "stage_imi_loss": stage_imi_loss,
            "inter_loss0": inter_loss0,
            "inter_loss": inter_loss,
            "min_loss0": min_loss0,
            "min_loss": min_loss,
            "score": score,
            "best_score": best_score,
        }

        return loss_dict

    def _predictor_aux_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the action-conditioned future-prediction L1 loss.

        Returns 0 if the predictor is disabled or supervision is missing. The
        EMA target encoder update is intentionally *not* done here; it is run
        after optimizer.step() by AgentLightningModule.optimizer_step().
        """
        if not self._config.use_predictor:
            return 0
        z_pred = pred.get("z_pred", None)
        cam_future = targets.get("camera_feature_future", None)
        cam_prev = features.get("camera_feature_2", None)
        cam_now = features.get("camera_feature_1", None)
        if z_pred is None or cam_future is None or cam_prev is None or cam_now is None:
            return 0

        # has_future_frame mask: 1 = real t2 image stored, 0 = zero-fill placeholder.
        # If absent (legacy cache rows), treat as all-valid for backwards compat.
        has_future = targets.get("has_future_frame", None)
        if has_future is None:
            valid_mask = None
        else:
            valid_mask = has_future.to(z_pred.device).bool()

        z_target = self._pad_model.compute_target_features(cam_prev, cam_now, cam_future)
        return self._pad_model.predictor_loss(z_pred, z_target, valid_mask=valid_mask)

    @torch.no_grad()
    def update_target_encoder_ema(self) -> None:
        """Update the target encoder after optimizer.step()."""
        if not getattr(self._config, "use_predictor", False):
            return
        if hasattr(self._pad_model, "ema_update"):
            self._pad_model.ema_update(self._config.target_ema_momentum)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, torch.Tensor],
    ) -> Dict:
        return self.pad_loss(features, targets, pred, self._config)

    def get_optimizers(self):
        # Smaller lr for vjepa encoder backbone
        backbone_params = []
        predictor_params = []
        other_params = []
        for n, p in self._pad_model.named_parameters():
            if not p.requires_grad:
                continue  # skip frozen target_encoder
            if "_backbone.img_backbone" in n:
                backbone_params.append(p)
            elif "_backbone.predictor" in n:
                predictor_params.append(p)
            else:
                other_params.append(p)
        
        param_groups = [
            {"params": backbone_params, "lr": 0.1 * self._lr},
            {"params": other_params, "lr": self._lr},
        ]
        if predictor_params:
            param_groups.append({"params": predictor_params, "lr": 0.1 * self._lr})
        
        return torch.optim.Adam(param_groups, lr=self._lr)

    def get_training_callbacks(self):
        return []

    def __del__(self):
        """Cleanup persistent pool on deletion."""
        if hasattr(self, "persistent_pool"):
            self.persistent_pool.shutdown(wait=True)

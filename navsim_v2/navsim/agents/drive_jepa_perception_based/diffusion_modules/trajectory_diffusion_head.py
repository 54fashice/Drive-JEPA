import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.drive_jepa_perception_based.bevformer.bev_refiner import Bev_refiner
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig


class SinusoidalPosEmb(nn.Module):
	def __init__(self, dim: int):
		super().__init__()
		self.dim = dim

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		device = x.device
		half_dim = self.dim // 2
		emb = math.log(10000) / max(half_dim - 1, 1)
		emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
		emb = x.float()[:, None] * emb[None, :]
		emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
		if emb.shape[-1] < self.dim:
			emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
		return emb


class LightweightDDIMScheduler:
	"""Minimal DDIM-style scheduler with `prediction_type='sample'`.

	The head predicts the clean trajectory sample x0. This avoids depending on
	diffusers in the Drive-JEPA environment while keeping DiffusionDrive's
	anchor-denoising behavior.
	"""

	def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012):
		betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps, dtype=torch.float32) ** 2
		alphas = 1.0 - betas
		self.alphas_cumprod = torch.cumprod(alphas, dim=0)
		self.num_train_timesteps = num_train_timesteps

	def _alpha(self, timesteps: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
		alphas = self.alphas_cumprod.to(device=sample.device, dtype=sample.dtype)[timesteps.long().clamp(0, self.num_train_timesteps - 1)]
		while len(alphas.shape) < len(sample.shape):
			alphas = alphas.unsqueeze(-1)
		return alphas

	def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
		alpha_prod = self._alpha(timesteps, original_samples)
		return alpha_prod.sqrt() * original_samples + (1.0 - alpha_prod).sqrt() * noise

	def inference_pairs(self, num_steps: int, trunc_t: int, device: torch.device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
		if num_steps <= 0:
			num_steps = 1
		timesteps = torch.linspace(trunc_t, 0, num_steps + 1, device=device).round().long()
		pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
		for idx in range(num_steps):
			t = timesteps[idx]
			prev_t = timesteps[idx + 1]
			if t == prev_t and t > 0:
				prev_t = t - 1
			pairs.append((t, prev_t.clamp_min(0)))
		return pairs

	def step(
		self,
		pred_original_sample: torch.Tensor,
		timestep: torch.Tensor,
		sample: torch.Tensor,
		prev_timestep: torch.Tensor,
	) -> torch.Tensor:
		t = timestep.reshape(1).to(device=sample.device).long()
		prev_t = prev_timestep.reshape(1).to(device=sample.device).long()
		alpha_t = self._alpha(t.expand(sample.shape[0]), sample)
		alpha_prev = self._alpha(prev_t.expand(sample.shape[0]), sample)

		eps = (sample - alpha_t.sqrt() * pred_original_sample) / (1.0 - alpha_t).sqrt().clamp_min(1e-6)
		return alpha_prev.sqrt() * pred_original_sample + (1.0 - alpha_prev).sqrt() * eps


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
	return torch.atan2(torch.sin(angle), torch.cos(angle))


def _resolve_anchor_path(path: str) -> str:
	candidates = []
	if path:
		candidates.append(path)
		if not os.path.isabs(path):
			navsim_root = os.getenv("NAVSIM_DEVKIT_ROOT", "")
			if navsim_root:
				candidates.append(os.path.join(navsim_root, path))
				candidates.append(os.path.join(os.path.dirname(navsim_root), path))

	navsim_root = os.getenv("NAVSIM_DEVKIT_ROOT", "")
	if navsim_root:
		candidates.append(os.path.join(navsim_root, "data", "8192.npy"))
	candidates.append(os.path.abspath("./data/8192.npy"))
	candidates.append(os.path.abspath("Drive-JEPA/navsim_v2/data/8192.npy"))
	candidates.append(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "data", "8192.npy"))

	for candidate in candidates:
		candidate = os.path.abspath(candidate)
		if os.path.exists(candidate):
			return candidate
	raise FileNotFoundError(f"Could not resolve trajectory anchor path from '{path}'. Tried: {candidates}")


def _resample_anchor_horizon(anchors: np.ndarray, num_poses: int) -> np.ndarray:
	if anchors.shape[1] == num_poses:
		return anchors
	if anchors.shape[1] == 40 and num_poses == 8:
		return anchors[:, 4::5]
	indices = np.linspace(0, anchors.shape[1] - 1, num_poses).round().astype(np.int64)
	return anchors[:, indices]


def _farthest_point_sample(anchors: np.ndarray, num_samples: int) -> np.ndarray:
	if anchors.shape[0] <= num_samples:
		return anchors

	flat = anchors[..., :2].reshape(anchors.shape[0], -1).astype(np.float32)
	flat = (flat - flat.mean(axis=0, keepdims=True)) / (flat.std(axis=0, keepdims=True) + 1e-6)

	selected = []
	first = int(np.argmin(np.linalg.norm(flat, axis=1)))
	selected.append(first)
	min_dist = np.sum((flat - flat[first]) ** 2, axis=1)

	for _ in range(1, num_samples):
		idx = int(np.argmax(min_dist))
		selected.append(idx)
		dist = np.sum((flat - flat[idx]) ** 2, axis=1)
		min_dist = np.minimum(min_dist, dist)

	return anchors[np.asarray(selected, dtype=np.int64)]


def _kmeans_medoids(anchors: np.ndarray, num_samples: int, num_iters: int = 25, seed: int = 0) -> np.ndarray:
	"""Select representative trajectory anchors using deterministic k-means medoids."""
	if anchors.shape[0] <= num_samples:
		return anchors

	features = anchors[..., :2].reshape(anchors.shape[0], -1).astype(np.float32)
	features = (features - features.mean(axis=0, keepdims=True)) / (features.std(axis=0, keepdims=True) + 1e-6)

	rng = np.random.default_rng(seed)
	centers = np.empty((num_samples, features.shape[1]), dtype=np.float32)
	first = int(np.argmin(np.linalg.norm(features, axis=1)))
	centers[0] = features[first]
	closest_dist = np.sum((features - centers[0]) ** 2, axis=1)
	for center_idx in range(1, num_samples):
		prob = closest_dist / np.maximum(closest_dist.sum(), 1e-12)
		chosen = int(rng.choice(features.shape[0], p=prob))
		centers[center_idx] = features[chosen]
		closest_dist = np.minimum(closest_dist, np.sum((features - centers[center_idx]) ** 2, axis=1))

	labels = np.zeros(features.shape[0], dtype=np.int64)
	for _ in range(num_iters):
		dist = np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
		labels = np.argmin(dist, axis=1)
		new_centers = centers.copy()
		for center_idx in range(num_samples):
			members = features[labels == center_idx]
			if len(members) > 0:
				new_centers[center_idx] = members.mean(axis=0)
		if np.allclose(new_centers, centers):
			break
		centers = new_centers

	selected = []
	for center_idx in range(num_samples):
		member_idx = np.where(labels == center_idx)[0]
		if len(member_idx) == 0:
			idx = int(np.argmin(np.sum((features - centers[center_idx]) ** 2, axis=1)))
		else:
			member_features = features[member_idx]
			idx = int(member_idx[np.argmin(np.sum((member_features - centers[center_idx]) ** 2, axis=1))])
		selected.append(idx)

	# Fill rare duplicates with farthest unused anchors.
	unique_selected = []
	used = set()
	for idx in selected:
		if idx not in used:
			unique_selected.append(idx)
			used.add(idx)
	if len(unique_selected) < num_samples:
		min_dist = np.full(features.shape[0], np.inf, dtype=np.float32)
		for idx in unique_selected:
			min_dist = np.minimum(min_dist, np.sum((features - features[idx]) ** 2, axis=1))
		for idx in np.argsort(-min_dist):
			idx = int(idx)
			if idx not in used:
				unique_selected.append(idx)
				used.add(idx)
				if len(unique_selected) == num_samples:
					break

	return anchors[np.asarray(unique_selected[:num_samples], dtype=np.int64)]


def _select_anchors(anchors: np.ndarray, num_samples: int, method: str) -> np.ndarray:
	method = (method or "kmeans").lower()
	if method in {"kmeans", "kmeans_medoid", "medoid"}:
		return _kmeans_medoids(anchors, num_samples)
	if method in {"fps", "farthest", "farthest_point"}:
		return _farthest_point_sample(anchors, num_samples)
	if method in {"uniform", "linspace"}:
		indices = np.linspace(0, anchors.shape[0] - 1, min(num_samples, anchors.shape[0])).round().astype(np.int64)
		return anchors[indices]
	if method in {"first", "head"}:
		return anchors[:num_samples]
	raise ValueError(f"Unsupported diffusion anchor selection method: {method}")


class AnchorDiffusionTrajectoryHead(nn.Module):
	"""Anchor-guided trajectory diffusion/refinement head for Drive-JEPA.

	This module replaces direct MLP proposal generation with an anchor-denoising
	planner. It keeps Drive-JEPA's trajectory-conditioned BEVFormer-style
	`Bev_refiner` so the noisy/anchor trajectories can still cross-attend to
	V-JEPA image tokens.
	"""

	def __init__(self, config: DriveJEPAConfig):
		super().__init__()
		self.config = config
		self.num_modes = int(getattr(config, "diffusion_anchor_num", config.proposal_num))
		self.num_poses = int(config.num_poses)
		self.state_size = 3
		self.embed_dims = int(config.tf_d_model)
		self.num_layers = int(getattr(config, "diffusion_num_layers", 2))
		self.train_t_max = int(getattr(config, "diffusion_train_t_max", 50))
		self.infer_steps = int(getattr(config, "diffusion_infer_steps", 2))
		self.trunc_t = int(getattr(config, "diffusion_trunc_t", 8))
		self.max_delta_xy = float(getattr(config, "diffusion_max_delta_xy", 8.0))
		self.max_delta_heading = float(getattr(config, "diffusion_max_delta_heading", 1.0))
		self.use_query_embedding = bool(getattr(config, "diffusion_use_query_embedding", True))

		anchor_path = _resolve_anchor_path(getattr(config, "diffusion_anchor_path", ""))
		anchors_np = np.load(anchor_path).astype(np.float32)
		anchors_np = _resample_anchor_horizon(anchors_np, self.num_poses)
		anchors_np = _select_anchors(anchors_np, self.num_modes, getattr(config, "diffusion_anchor_select", "kmeans"))
		if anchors_np.shape[-1] < self.state_size:
			pad = np.zeros((*anchors_np.shape[:-1], self.state_size - anchors_np.shape[-1]), dtype=anchors_np.dtype)
			anchors_np = np.concatenate([anchors_np, pad], axis=-1)
		anchors = torch.from_numpy(anchors_np[:, :, : self.state_size]).float()
		self.register_buffer("plan_anchor", anchors, persistent=True)

		self.scheduler = LightweightDDIMScheduler(num_train_timesteps=int(getattr(config, "diffusion_train_timesteps", 1000)))

		self.time_mlp = nn.Sequential(
			SinusoidalPosEmb(self.embed_dims),
			nn.Linear(self.embed_dims, self.embed_dims * 4),
			nn.Mish(),
			nn.Linear(self.embed_dims * 4, self.embed_dims),
		)
		self.traj_encoder = nn.Sequential(
			nn.Linear(self.state_size, self.embed_dims),
			nn.LayerNorm(self.embed_dims),
			nn.ReLU(inplace=True),
			nn.Linear(self.embed_dims, self.embed_dims),
		)
		self.ego_projector = nn.Sequential(
			nn.Linear(self.embed_dims, self.embed_dims),
			nn.ReLU(inplace=True),
			nn.Linear(self.embed_dims, self.embed_dims),
		)
		self.mode_embedding = nn.Embedding(self.num_modes, self.embed_dims)
		self.step_type_embedding = nn.Embedding(self.num_poses, self.embed_dims)
		if self.use_query_embedding:
			self.query_embedding = nn.Embedding(self.num_modes * self.num_poses, self.embed_dims)

		self.refiners = nn.ModuleList(
			[Bev_refiner(config, self.num_modes, self.num_poses, config.traj_proposal_query) for _ in range(self.num_layers)]
		)
		self.reg_heads = nn.ModuleList(
			[
				nn.Sequential(
					nn.Linear(self.embed_dims, config.tf_d_ffn),
					nn.ReLU(inplace=True),
					nn.Linear(config.tf_d_ffn, self.state_size),
				)
				for _ in range(self.num_layers)
			]
		)
		self.cls_heads = nn.ModuleList(
			[
				nn.Sequential(
					nn.Linear(self.embed_dims, config.tf_d_ffn),
					nn.ReLU(inplace=True),
					nn.Linear(config.tf_d_ffn, 1),
				)
				for _ in range(self.num_layers)
			]
		)

	def _norm_traj(self, traj: torch.Tensor) -> torch.Tensor:
		x_scale = max(abs(float(self.config.lidar_max_x)), 1.0)
		y_scale = max(abs(float(self.config.lidar_max_y)), 1.0)
		x = traj[..., 0:1] / x_scale
		y = traj[..., 1:2] / y_scale
		heading = traj[..., 2:3] / math.pi
		return torch.cat([x, y, heading], dim=-1).clamp(-1.5, 1.5)

	def _denorm_traj(self, traj: torch.Tensor) -> torch.Tensor:
		x_scale = max(abs(float(self.config.lidar_max_x)), 1.0)
		y_scale = max(abs(float(self.config.lidar_max_y)), 1.0)
		x = traj[..., 0:1] * x_scale
		y = traj[..., 1:2] * y_scale
		heading = _wrap_angle(traj[..., 2:3] * math.pi)
		return torch.cat([x, y, heading], dim=-1)

	def _initial_features(self, noisy_traj: torch.Tensor, timesteps: torch.Tensor, ego_feature: torch.Tensor) -> torch.Tensor:
		batch_size = noisy_traj.shape[0]
		traj_norm = self._norm_traj(noisy_traj)
		traj_feature = self.traj_encoder(traj_norm.reshape(batch_size, self.num_modes * self.num_poses, self.state_size))

		mode_ids = torch.arange(self.num_modes, device=noisy_traj.device)
		step_ids = torch.arange(self.num_poses, device=noisy_traj.device)
		mode_feature = self.mode_embedding(mode_ids)[:, None, :].expand(self.num_modes, self.num_poses, -1)
		step_feature = self.step_type_embedding(step_ids)[None, :, :].expand(self.num_modes, self.num_poses, -1)
		anchor_feature = (mode_feature + step_feature).reshape(self.num_modes * self.num_poses, self.embed_dims)

		time_feature = self.time_mlp(timesteps.float()).to(dtype=traj_feature.dtype).unsqueeze(1)
		ego_context = self.ego_projector(ego_feature.squeeze(1)).unsqueeze(1).to(dtype=traj_feature.dtype)
		query_feature = 0.0
		if self.use_query_embedding:
			query_feature = self.query_embedding.weight[None].to(dtype=traj_feature.dtype)
		return traj_feature + anchor_feature[None].to(dtype=traj_feature.dtype) + query_feature + time_feature + ego_context

	def _apply_delta(self, base_traj: torch.Tensor, raw_delta: torch.Tensor) -> torch.Tensor:
		delta_xy = torch.tanh(raw_delta[..., :2]) * self.max_delta_xy
		delta_heading = torch.tanh(raw_delta[..., 2:3]) * self.max_delta_heading
		pred_xy = base_traj[..., :2] + delta_xy
		pred_heading = _wrap_angle(base_traj[..., 2:3] + delta_heading)
		return torch.cat([pred_xy, pred_heading], dim=-1)

	def _denoise_once(
		self,
		noisy_traj: torch.Tensor,
		timesteps: torch.Tensor,
		image_feature,
		ego_feature: torch.Tensor,
	) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
		traj_feature = self._initial_features(noisy_traj, timesteps, ego_feature)
		traj_points = noisy_traj
		proposals_list: List[torch.Tensor] = []
		logits_list: List[torch.Tensor] = []

		for refiner, reg_head, cls_head in zip(self.refiners, self.reg_heads, self.cls_heads):
			traj_feature = refiner(traj_points, traj_feature, image_feature)
			raw_delta = reg_head(traj_feature).reshape(noisy_traj.shape[0], self.num_modes, self.num_poses, self.state_size)
			poses = self._apply_delta(traj_points, raw_delta)

			proposal_feature = traj_feature.reshape(noisy_traj.shape[0], self.num_modes, self.num_poses, -1).amax(dim=2)
			logits = cls_head(proposal_feature).squeeze(-1)
			proposals_list.append(poses)
			logits_list.append(logits)
			traj_points = poses.detach()

		return proposals_list, logits_list, traj_feature

	def forward(self, image_feature, ego_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
		if self.training:
			return self.forward_train(image_feature, ego_feature)
		return self.forward_test(image_feature, ego_feature)

	def forward_train(self, image_feature, ego_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
		batch_size = ego_feature.shape[0]
		device = ego_feature.device
		anchors = self.plan_anchor.to(device=device, dtype=ego_feature.dtype).unsqueeze(0).expand(batch_size, -1, -1, -1)
		anchors_norm = self._norm_traj(anchors)
		noise = torch.randn_like(anchors_norm)
		timesteps = torch.randint(0, self.train_t_max + 1, (batch_size,), device=device, dtype=torch.long)
		noisy_norm = self.scheduler.add_noise(anchors_norm, noise, timesteps).clamp(-1.5, 1.5)
		noisy_traj = self._denorm_traj(noisy_norm)

		proposal_list, logits_list, bev_feature = self._denoise_once(noisy_traj, timesteps, image_feature, ego_feature)
		return {
			"proposals": proposal_list[-1],
			"proposal_list": proposal_list,
			"bev_feature": bev_feature,
			"diffusion_logits_list": logits_list,
			"diffusion_noisy_trajectory": noisy_traj,
			"diffusion_anchor": anchors,
		}

	def forward_test(self, image_feature, ego_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
		batch_size = ego_feature.shape[0]
		device = ego_feature.device
		dtype = ego_feature.dtype
		anchors = self.plan_anchor.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1)
		sample_norm = self._norm_traj(anchors)
		trunc_t = max(self.trunc_t, 0)
		if trunc_t > 0:
			trunc = torch.full((batch_size,), trunc_t, device=device, dtype=torch.long)
			sample_norm = self.scheduler.add_noise(sample_norm, torch.randn_like(sample_norm), trunc).clamp(-1.5, 1.5)

		proposal_list: List[torch.Tensor] = []
		logits_list: List[torch.Tensor] = []
		bev_feature = None
		for t, prev_t in self.scheduler.inference_pairs(self.infer_steps, trunc_t, device):
			timesteps = t.expand(batch_size)
			noisy_traj = self._denorm_traj(sample_norm)
			proposal_list, logits_list, bev_feature = self._denoise_once(noisy_traj, timesteps, image_feature, ego_feature)
			pred_x0_norm = self._norm_traj(proposal_list[-1]).clamp(-1.5, 1.5)
			sample_norm = self.scheduler.step(pred_x0_norm, t, sample_norm, prev_t).clamp(-1.5, 1.5)

		if not proposal_list:
			timesteps = torch.zeros(batch_size, device=device, dtype=torch.long)
			proposal_list, logits_list, bev_feature = self._denoise_once(anchors, timesteps, image_feature, ego_feature)

		return {
			"proposals": proposal_list[-1],
			"proposal_list": proposal_list,
			"bev_feature": bev_feature,
			"diffusion_logits_list": logits_list,
			"diffusion_anchor": anchors,
		}

	def compute_loss(self, pred: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
		target_traj = targets["trajectory"].to(pred["proposals"].device).float()
		anchors = self.plan_anchor.to(device=target_traj.device, dtype=target_traj.dtype)
		dist = torch.linalg.norm(target_traj[:, None, :, :2] - anchors[None, :, :, :2], dim=-1).mean(dim=-1)
		mode_idx = torch.argmin(dist, dim=-1)

		proposal_list = pred["proposal_list"]
		logits_list = pred.get("diffusion_logits_list", [])

		total_reg = target_traj.new_tensor(0.0)
		total_cls = target_traj.new_tensor(0.0)
		total_min = target_traj.new_tensor(0.0)
		total_smooth = target_traj.new_tensor(0.0)

		batch_idx = torch.arange(target_traj.shape[0], device=target_traj.device)
		for layer_idx, proposals in enumerate(proposal_list):
			best_reg = proposals[batch_idx, mode_idx]
			reg_loss = F.smooth_l1_loss(best_reg, target_traj)

			target_per_mode = target_traj[:, None].expand_as(proposals)
			per_mode_loss = F.smooth_l1_loss(proposals, target_per_mode, reduction="none").mean(dim=(-1, -2))
			min_loss = per_mode_loss.amin(dim=1).mean()

			cls_weight = float(getattr(self.config, "diffusion_cls_weight", 1.0))
			if cls_weight > 0.0 and layer_idx < len(logits_list):
				cls_loss = F.cross_entropy(logits_list[layer_idx], mode_idx)
			else:
				cls_loss = target_traj.new_tensor(0.0)

			vel = proposals[:, :, 1:, :2] - proposals[:, :, :-1, :2]
			acc = vel[:, :, 1:] - vel[:, :, :-1]
			heading_delta = _wrap_angle(proposals[:, :, 1:, 2] - proposals[:, :, :-1, 2])
			smooth_loss = acc.abs().mean() + 0.1 * heading_delta.abs().mean()

			total_reg = total_reg + reg_loss
			total_cls = total_cls + cls_loss
			total_min = total_min + min_loss
			total_smooth = total_smooth + smooth_loss

		denom = max(len(proposal_list), 1)
		total_reg = total_reg / denom
		total_cls = total_cls / denom
		total_min = total_min / denom
		total_smooth = total_smooth / denom

		reg_weight = float(getattr(self.config, "diffusion_reg_weight", 1.0))
		cls_weight = float(getattr(self.config, "diffusion_cls_weight", 1.0))
		min_weight = float(getattr(self.config, "diffusion_min_weight", 0.5))
		smooth_weight = float(getattr(self.config, "diffusion_smooth_weight", 0.05))

		diffusion_aux_loss = reg_weight * total_reg + cls_weight * total_cls + min_weight * total_min + smooth_weight * total_smooth
		return {
			"diffusion_aux_loss": diffusion_aux_loss,
			"diffusion_reg_loss": total_reg.detach(),
			"diffusion_cls_loss": total_cls.detach(),
			"diffusion_min_loss": total_min.detach(),
			"diffusion_smooth_loss": total_smooth.detach(),
		}

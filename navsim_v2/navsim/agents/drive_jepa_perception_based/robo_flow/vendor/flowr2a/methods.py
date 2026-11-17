"""Unmodified released FlowR2A normalization, CFG and sampling methods."""
from typing import Optional, List, Dict, Union, Tuple
import torch

class ReleasedFlowMethods:
    def _sample_timesteps(self, bs, device):
        return torch.rand((bs,), device=device)

    def norm_odo(self, odo_info_fut):
        # Norm the trajs to [-2,2]
        x = odo_info_fut[..., 0:1]
        y = odo_info_fut[..., 1:2]
        sin = odo_info_fut[..., 2:3].sin()
        cos = odo_info_fut[..., 2:3].cos()

        x = 2 * self.norm_range * (x + self.norm_x_offset) / self.norm_x_span - self.norm_range
        y = 2 * self.norm_range * (y + self.norm_y_offset) / self.norm_y_span - self.norm_range

        return torch.cat([x, y, sin, cos], dim=-1)

    def denorm_odo(self, odo_info_fut):
        x = odo_info_fut[..., 0:1]
        y = odo_info_fut[..., 1:2]
        sin = odo_info_fut[..., 2:3]
        cos = odo_info_fut[..., 3:4]

        x = (x + self.norm_range) / (2 * self.norm_range) * self.norm_x_span - self.norm_x_offset
        y = (y + self.norm_range) / (2 * self.norm_range) * self.norm_y_span - self.norm_y_offset
        heading = torch.atan2(sin, cos)
        return torch.cat([x, y, heading], dim=-1)

    def generate_drop_mask(
        self,
        batch_size,
        num_rewards,
        p_uncond=0.10,    # Mode 1: Unconditional (drop all) probability
        indep_prob=0.5,   # Mode 2: per-metric independent drop probability
        device='cpu'
    ):
        """
        Generate drop mask for Classifier-Free Guidance training.

        Modes:
        1. Unconditional (p_uncond): all mask = True
        2. Partial (p_partial): each metric independently set True with indep_prob
        3. Full Conditional (remaining): all mask = False
        """
        p_partial = self.p_partial

        # Random mode selection per sample: [B]
        mode_probs = torch.rand(batch_size, device=device)

        # Initialize mask as False (Full Conditional by default)
        drop_mask = torch.zeros((batch_size, num_rewards), dtype=torch.bool, device=device)

        # --- Mode 1: Unconditional (drop all) ---
        is_uncond = mode_probs < p_uncond
        # Set all metrics to True for unconditional samples
        drop_mask[is_uncond, :] = True

        if p_partial == 0:
            return drop_mask

        # --- Mode 2: Partial / Independent Drop ---
        is_partial = (mode_probs >= p_uncond) & (mode_probs < (p_uncond + p_partial))

        # Only compute if any samples fall into Partial mode
        if is_partial.any():
            # Independent Bernoulli mask [B, N]
            random_drop_matrix = torch.rand((batch_size, num_rewards), device=device) < indep_prob

            # Update only Partial-mode rows
            drop_mask[is_partial, :] = random_drop_matrix[is_partial, :]

        # --- Mode 3: Full Conditional (keep all) ---
        # Implicitly handled: rows not matching Uncond or Partial stay all-False

        return drop_mask

    def create_inference_rewards(
        self,
        batch_size: int,
        device: torch.device,
        rewards_to_keep: Optional[List[str]] = None,
        rewards_to_drop: Optional[List[str]] = None,
        reward_values: Optional[Dict[str, Union[float, torch.Tensor]]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Create reward dictionary and drop mask for inference.

        Args:
            batch_size: Batch size
            device: Device to create tensors on
            rewards_to_keep: List of reward names to keep (use max value).
                            If specified, all others are dropped.
            rewards_to_drop: List of reward names to drop (use null embedding).
                            Ignored if rewards_to_keep is specified.
            reward_values: Optional dict of custom reward values.
                          Default: all rewards = 1.0 (max for scalars), safe defaults for arrays.
                          Can include both scalar and array rewards.
                          - Scalar: float or Tensor[batch_size]
                          - Array: Tensor with appropriate shape (e.g., [batch_size, 40] for ttc_time)

        Returns:
            rewards_dict: Dictionary of reward tensors
            drop_mask: Boolean mask [batch_size, num_rewards] (True = drop)

        Examples:
            # Standard inference: keep NC, DAC, TTC, PDM
            rewards, mask = self.create_inference_rewards(
                batch_size=4,
                device=device,
                reward_values={'pdm_score': 0.95},
                rewards_to_keep=['no_at_fault_collisions', 'drivable_area_compliance',
                               'time_to_collision_within_bound', 'pdm_score']
            )

            # With varying PDM scores
            scores = torch.linspace(0.9, 1.0, steps=20)
            rewards, mask = self.create_inference_rewards(
                batch_size=20,
                device=device,
                reward_values={'pdm_score': scores}
            )

            # With array rewards
            rewards, mask = self.create_inference_rewards(
                batch_size=4,
                device=device,
                reward_values={
                    'pdm_score': 0.95,
                    'ttc_time': torch.full((4, 40), 1.5),  # Safe TTC at all timesteps
                    'ego_areas': torch.zeros((4, 8, 2))    # No violations
                },
                rewards_to_keep=['no_at_fault_collisions', 'ttc_time', 'pdm_score']
            )
        """
        # Get all reward keys from encoder
        reward_specs = self.reward_cond_encoder.reward_specs

        # Initialize rewards dict with default values
        rewards_dict = {}
        for name, r_type, param in reward_specs:
            if r_type == 'array':
                # Default array values (safe/optimal)
                if name == 'ttc_time':
                    default_val = torch.full((batch_size, 40), 1.5, device=device)  # Safe TTC
                elif name == 'ego_areas':
                    num_timesteps = 8
                    default_val = torch.zeros((batch_size, num_timesteps, 2), device=device) # No violations
                else:
                    default_val = torch.ones((batch_size, param), device=device)
            else:
                # Scalar rewards default to 1.0 (max)
                default_val = torch.ones(batch_size, device=device)

            rewards_dict[name] = default_val

        # Override with custom reward values if provided
        if reward_values is not None:
            for name, value in reward_values.items():
                if isinstance(value, (int, float)):
                    rewards_dict[name] = torch.full((batch_size,), value, device=device)
                else:
                    rewards_dict[name] = value.to(device)

        # Create drop mask
        drop_mask = torch.zeros((batch_size, self.num_rewards), dtype=torch.bool, device=device)

        if rewards_to_keep is not None:
            # Keep mode: drop everything except specified rewards
            drop_mask = torch.ones((batch_size, self.num_rewards), dtype=torch.bool, device=device)
            for i, (name, _, _) in enumerate(reward_specs):
                if name in rewards_to_keep:
                    drop_mask[:, i] = False
        elif rewards_to_drop is not None:
            # Drop mode: drop only specified rewards
            for i, (name, _, _) in enumerate(reward_specs):
                if name in rewards_to_drop:
                    drop_mask[:, i] = True

        return rewards_dict, drop_mask

    def _index_reward_emb(self, reward_emb, indices):
        """Index the reward conditioning embedding for the active trajectories."""
        return reward_emb[indices]

    def _merge_reward_emb(self, reward_emb_neg, reward_emb_pos):
        """Stack negative (unconditional) and positive reward embeddings for CFG."""
        return torch.cat([reward_emb_neg, reward_emb_pos], dim=0)

    def inference(self, agents_query, keyval, anchor_trajectory=None, add_gt=True, cfg=True, num_traj_sampling=None, score_min=0.9, score_max=1.0):
        """Inference: gradual trajectory injection with per-trajectory init_step and score sampling."""
        num_traj_sampling = self.inference_num_traj_sampling if num_traj_sampling is None else num_traj_sampling
        original_bs = agents_query.shape[0]
        device = agents_query.device
        node_num = self.horizon

        # Sample per-trajectory init_steps (always uniform)
        init_steps_sampled = torch.randint(self.init_step_min, self.init_step_max + 1, (original_bs * num_traj_sampling,), device=device)

        # Sample per-trajectory scores (always uniform)
        pdm_scores = torch.rand(original_bs * num_traj_sampling, device=device) * (score_max - score_min) + score_min

        # Repeat context by num_traj_sampling
        agents_query = agents_query.repeat_interleave(num_traj_sampling, dim=0)
        keyval = keyval.repeat_interleave(num_traj_sampling, dim=0)
        anchor_trajectory = anchor_trajectory.repeat_interleave(num_traj_sampling, dim=0)
        bs = agents_query.shape[0]

        # Pre-compute noise and normalized x_0 for all trajectories
        noise = torch.randn([bs, node_num, self.action_dim_out], device=device)
        x_0 = self.norm_odo(anchor_trajectory)

        # Setup scheduler
        self.diffusion_scheduler.set_timesteps(self.inference_num_timesteps, device)

        # Create reward embeddings for all trajectories (score target: pdm_score)
        rewards_to_keep = ['no_at_fault_collisions', 'drivable_area_compliance',
                           'time_to_collision_within_bound', 'history_comfort',
                           'pdm_score', 'ttc_time', 'ego_areas']

        max_rewards, drop_mask = self.create_inference_rewards(
            batch_size=bs, device=device,
            reward_values={'pdm_score': pdm_scores},
            rewards_to_keep=rewards_to_keep
        )
        reward_cond_emb = self.reward_cond_encoder(max_rewards, drop_mask, eval=True)

        neg_rewards, drop_mask_neg = self.create_inference_rewards(
            batch_size=bs, device=device,
            rewards_to_drop=list(self.reward_cond_encoder.reward_keys)
        )
        reward_cond_emb_neg = self.reward_cond_encoder(neg_rewards, drop_mask_neg, eval=True)

        cfg_scale = self.cfg_scale

        # Gradual injection denoising loop
        x_t_active = None
        active_indices = []
        roll_timesteps = self.diffusion_scheduler.timesteps

        for i, k in enumerate(roll_timesteps):
            # Find trajectories to inject at this step
            new_indices = (init_steps_sampled == i).nonzero(as_tuple=True)[0]

            if len(new_indices) > 0:
                # Inject new trajectories
                # scheduler integer timestep k: 1000 to 0 -> flow matching timestep t: 0 to 1.
                t_init = 1 - (k / 1000)
                x_t_new = t_init * x_0[new_indices] + (1 - t_init) * noise[new_indices]

                if x_t_active is None:
                    x_t_active = x_t_new
                    active_indices = new_indices.tolist()
                else:
                    x_t_active = torch.cat([x_t_active, x_t_new], dim=0)
                    active_indices.extend(new_indices.tolist())

            if x_t_active is None:
                continue

            # Index context and rewards for active trajectories
            active_idx_tensor = torch.tensor(active_indices, device=device)
            agents_query_active = agents_query[active_idx_tensor]
            keyval_active = keyval[active_idx_tensor]
            reward_cond_emb_active = self._index_reward_emb(reward_cond_emb, active_idx_tensor)
            reward_cond_emb_neg_active = self._index_reward_emb(reward_cond_emb_neg, active_idx_tensor)

            # scheduler integer timestep k: 1000 to 0 -> flow matching timestep t: 0 to 1.
            ts = 1 - (k / 1000)

            if cfg:
                x_t_doubled = torch.cat([x_t_active, x_t_active], dim=0)
                agents_query_doubled = torch.cat([agents_query_active, agents_query_active], dim=0)
                keyval_doubled = torch.cat([keyval_active, keyval_active], dim=0)
                reward_cond_emb_merged = self._merge_reward_emb(reward_cond_emb_neg_active, reward_cond_emb_active)
            else:
                x_t_doubled = x_t_active
                agents_query_doubled = agents_query_active
                keyval_doubled = keyval_active
                reward_cond_emb_merged = reward_cond_emb_active

            x_pred = self.diff_decoder(x_t_doubled, keyval_doubled, agents_query_doubled, ts, reward_cond_emb_merged)
            v_pred = (x_pred - x_t_doubled) / (1 - ts)

            if cfg:
                v_pred_neg, v_pred_pos = v_pred.chunk(2, dim=0)
                v_pred = v_pred_neg + cfg_scale * (v_pred_pos - v_pred_neg)

            # ODE step
            timesteps = 1 - self.diffusion_scheduler.sigmas
            timestep = timesteps[i]
            timestep_next = timesteps[i + 1]
            x_t_active = x_t_active + (timestep_next - timestep) * v_pred

        if cfg:
            x_pred = x_pred.chunk(2, dim=0)[1].to(x_t_active)
        # Reshape output
        output = torch.zeros([bs, node_num, self.action_dim_out], device=device)

        # Assign last step output to x_pred. Identical to disable CFG in the last step.
        # Almost no influence on performance. Can be commented out.
        if x_t_active is not None:
            active_idx_tensor = torch.tensor(active_indices, device=device)
            output[active_idx_tensor] = x_pred

        diffusion_output = self.denorm_odo(output).view(original_bs, num_traj_sampling, node_num, self.action_dim_ori)

        if add_gt:
            anchor_trajectory = anchor_trajectory.view(original_bs, num_traj_sampling, node_num, self.action_dim_ori)[:, :1, ...]
            diffusion_output = torch.cat([diffusion_output, anchor_trajectory], dim=1)

        return diffusion_output


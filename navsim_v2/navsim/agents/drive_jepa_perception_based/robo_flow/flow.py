"""Full FlowR2A decoder/CFG, adapted to the native nine-metric driving contract."""
import torch
import threading
from torch import nn
from torch.nn import functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from .vendor.flowr2a.decoder_modules import CustomTransformerDecoder, CustomTransformerDecoderLayer
from .vendor.flowr2a.reward_encoders import RewardEncoderV7
from .vendor.flowr2a.methods import ReleasedFlowMethods

METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "traffic_light_compliance",
           "driving_direction_compliance", "ego_progress", "time_to_collision_within_bound",
           "lane_keeping", "history_comfort", "pdm_score")

# NAVSIM evaluates multiple agent instances in threads within one process.
# Protect the released sampler's global RNG save/restore across those threads.
_sampling_lock = threading.Lock()


class RewardFlow(nn.Module, ReleasedFlowMethods):
    def __init__(self, config):
        super().__init__()
        self.horizon, self.action_dim_out, self.action_dim_ori = 8, 4, 3
        self.norm_range = 2
        self.norm_x_offset, self.norm_x_span = 1.2, 56.9
        self.norm_y_offset, self.norm_y_span = 20, 46
        self.inference_num_timesteps = config.reward_flow_steps
        if self.inference_num_timesteps != 20:
            raise ValueError("Preserve the released 20-step scheduler and injection interval")
        self.init_step_min, self.init_step_max = 10, 18
        self.inference_num_traj_sampling = 1
        self.cfg_scale = config.reward_flow_cfg_scale
        self.p_partial = 0.4
        self.seed = config.reward_flow_seed
        self.diffusion_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
        dim = config.tf_d_model
        layer = CustomTransformerDecoderLayer(dim, config.tf_d_ffn, config.tf_num_head, 0., ada_dim=2*dim)
        self.diff_decoder = CustomTransformerDecoder(layer, config.reward_flow_layers, dim)
        self.reward_cond_encoder = RewardEncoderV7(embed_dim=dim, condition_dim=dim,
            ego_progress_key="ego_progress", reward_to_drop=["ttc_time", "ego_areas"])
        self.num_rewards = self.reward_cond_encoder.num_rewards

    def training_loss(self, query, context, paths, labels):
        # The released velocity loss amplifies gradients near t=1. On Hopper,
        # BF16 keeps that dynamic range while the parent encoder remains FP16.
        with torch.autocast(paths.device.type, dtype=torch.bfloat16,
                            enabled=paths.is_cuda, cache_enabled=False):
            return self._training_loss(query, context, paths, labels)

    def _training_loss(self, query, context, paths, labels):
        if paths.shape[:2] != labels.shape[:2] or labels.shape[-1] != 9:
            raise ValueError("Each exact 8-pose trajectory requires its own native nine-score label")
        batch, count = paths.shape[:2]
        clean = self.norm_odo(paths.detach().float()).reshape(-1, 8, 4)
        reward = {name: labels[..., i].detach().float().reshape(-1) for i, name in enumerate(METRICS)}
        condition = self.reward_cond_encoder(reward, self.generate_drop_mask(batch*count, self.num_rewards, device=paths.device))
        time = self._sample_timesteps(batch*count, paths.device)
        t = time[:, None, None]
        noise = torch.randn_like(clean)
        noisy = t*clean + (1-t)*noise
        output = self.diff_decoder(noisy, context.repeat_interleave(count, 0),
                                   query.repeat_interleave(count, 0), time, condition)
        scale = (1-t).clamp_min(0.05)
        return F.mse_loss(((output-noisy)/scale).float(), ((clean-noisy)/scale).float())

    @torch.no_grad()
    def sample(self, query, context, anchors):
        batch, count = anchors.shape[:2]
        # fork_rng prevents deterministic proposal noise from altering training RNG.
        devices = [anchors.device.index] if anchors.is_cuda else []
        with _sampling_lock, torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            # Disabling AMP's cache here prevents no-grad weights being reused by FM backward.
            with torch.autocast(anchors.device.type, dtype=torch.bfloat16,
                                enabled=anchors.is_cuda, cache_enabled=False):
                result = self.inference(query.repeat_interleave(count, 0),
                    context.repeat_interleave(count, 0), anchors.detach().reshape(-1, 8, 3),
                    add_gt=False, cfg=True, num_traj_sampling=1)
        return result.reshape(batch, count, 8, 3)


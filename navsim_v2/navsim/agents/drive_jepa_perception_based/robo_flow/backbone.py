"""Encoder-only initialization and the complete released RoboJEPA predictor."""
import copy
import os
import torch
from torch.nn import functional as F
from ..bevformer.simple_image_encoder import ImgEncoder, _build_target_encoder, _load_target_encoder_weights
from .vendor.robojepa.predictor import VisionTransformerPredictor


def encode_state(state):
    """Fixed driving units; categorical commands are never added as residuals."""
    return torch.cat((state[..., :2] / 20, state[..., 2:3].sin(), state[..., 2:3].cos(),
                      state[..., 3:5] / 15, state[..., 5:7] / 5, state[..., 7:11]), -1).float()


def predicted_state(raw):
    angle = F.normalize(raw[..., 2:4].float(), dim=-1, eps=1e-6)
    return torch.cat((raw[..., :2], angle, raw[..., 4:8], raw[..., 8:].float().softmax(-1)), -1)


class RoboFlowEncoder(ImgEncoder):
    def __init__(self, config):
        # Do not construct or load the old checkpoint's predictor at all.
        base = copy.copy(config)
        base.use_predictor = False
        super().__init__(base)
        self.use_predictor = True
        self.predictor = VisionTransformerPredictor(
            grid_height=16, grid_width=32, patch_size=config.rollout_patch_size,
            num_frames=4, tubelet_size=1, embed_dim=1024,
            predictor_embed_dim=config.rollout_width, depth=config.rollout_depth,
            num_heads=8, num_views=1, action_tokens=1, action_dim=12,
            state_tokens=1, state_dim=12, decode_state=True, use_rope=True,
            attn_impl="sdpa", local_attn_window=(2, -1, -1),
            use_activation_checkpointing=True)
        self.target_encoder = _build_target_encoder((256, 512), 2, 2)
        path = os.path.join(os.environ["NAVSIM_EXP_ROOT"], "Drive-JEPA-cache/vitl_merge_3dataset_e50.pt")
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        _load_target_encoder_weights(self.target_encoder, checkpoint)
        del checkpoint

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Official predictor caches masks as ordinary attributes. Move those
        # too when Lightning places each replica on its local DDP device.
        if hasattr(self, 'predictor'):
            self.predictor.attn_mask_cache = {k: fn(v) for k, v in self.predictor.attn_mask_cache.items()}
            if self.predictor.attn_mask is not None:
                self.predictor.attn_mask = fn(self.predictor.attn_mask)
        return self

    def next_latents(self, latents, previous_states, current_states):
        batch, time = latents.shape[:2]
        visual = latents.reshape(batch, time, 1, 16, 32, 1024)
        output, _, state, _ = self.predictor(visual, previous_states, current_states)
        return output.reshape(batch, time, 512, 1024), state

    def rollout(self, tokens, history):
        previous = encode_state(history[:, -2:-1])
        current = encode_state(history[:, -1:])
        latents = tokens[:, None]
        first, state1 = self.next_latents(latents, previous, current)
        second, state2 = self.next_latents(torch.cat((latents, first), 1),
            torch.cat((previous, current), 1), torch.cat((current, predicted_state(state1)), 1))
        return torch.cat((first, second[:, -1:]), 1), torch.cat((state1, state2[:, -1:]), 1)


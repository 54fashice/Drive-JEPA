import os
import logging
import torch
import torch.nn as nn
from einops import rearrange
import yaml
from vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder import init_module

import vjepa2.src.models.vision_transformer as vit
import vjepa2.src.models.predictor as vit_pred

from .grid_mask import GridMask
from ..drive_jepa_config import DriveJEPAConfig

logger = logging.getLogger(__name__)


def _load_predictor(checkpoint_dict, resolution, num_frames, tubelet_size):
    """Instantiate VisionTransformerPredictor and load pretrained weights.

    `num_frames` is set to 2 * tubelet_size so that grid_depth = num_frames // tubelet_size = 2,
    giving the predictor two temporal slots: slot 0 = context (t0,t1), slot 1 = target (t1,t2).
    Use RoPE so positional handling is parameter-free and pretrained weights still load cleanly.
    """
    predictor = vit_pred.vit_predictor(
        img_size=resolution,
        patch_size=16,
        num_frames=num_frames,
        tubelet_size=tubelet_size,
        embed_dim=1024,
        predictor_embed_dim=384,
        depth=12,
        num_heads=12,
        use_mask_tokens=True,
        num_mask_tokens=10,
        zero_init_mask_tokens=True,
        use_rope=True,
        uniform_power=True,
    )
    pred_sd = checkpoint_dict["predictor"]
    pred_sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in pred_sd.items()}
    msg = predictor.load_state_dict(pred_sd, strict=False)
    logger.info("Loaded predictor weights: %s", msg)
    return predictor


def _build_target_encoder(resolution, num_frames, tubelet_size):
    """Build a target encoder (same arch as the online encoder). Initial weights come from
    the pretrained `target_encoder` field in the checkpoint; thereafter it is updated by EMA
    from the online encoder and never receives gradients."""
    model = vit.__dict__["vit_large"](
        input_size=resolution,
        num_frames=num_frames,
        patch_size=16,
        tubelet_size=tubelet_size,
        uniform_power=True,
        use_rope=True,
        use_activation_checkpointing=True,
    )
    for p in model.parameters():
        p.requires_grad = False
    return model


def _load_target_encoder_weights(target_encoder, checkpoint_dict):
    te_sd = checkpoint_dict["target_encoder"]
    te_sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in te_sd.items()}
    msg = target_encoder.load_state_dict(te_sd, strict=False)
    logger.info("Loaded target_encoder weights: %s", msg)


class ImgEncoder(nn.Module):
    def __init__(self, config: DriveJEPAConfig, num_feature_levels=2):
        super().__init__()
        self.embed_dims = config.tf_d_model
        self.num_feature_levels = num_feature_levels
        num_cams = 1

        self.num_cams = num_cams
        self.use_lidar = False

        self.grid_mask = GridMask(True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = True

        image_architecture = "vit_large"
        pretrain_pt_path = f"{os.getenv('NAVSIM_EXP_ROOT')}/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt"
        fname = "./vjepa2/configs/eval/vitl/in1k.yaml"
        with open(fname, "r") as y_file:
            params = yaml.load(y_file, Loader=yaml.FullLoader)

            resolution = (256, 512)
            model_kwargs = params["model_kwargs"]
            wrapper_kwargs = model_kwargs["wrapper_kwargs"]
            wrapper_kwargs["img_as_video_nframes"] = 2
            model_kwargs = model_kwargs["pretrain_kwargs"]
            model_kwargs["encoder"]["model_name"] = image_architecture
            self.img_backbone = init_module(resolution, pretrain_pt_path, model_kwargs, wrapper_kwargs, register_prehook=False)

        self.projector = nn.Linear(1024, self.embed_dims)

        # --- Predictor + EMA target encoder for action-conditioned future prediction ---
        self.use_predictor = getattr(config, "use_predictor", False)
        self.use_predictor_features = getattr(config, "use_predictor_features", False)

        # Spatial grid (shared by encoder and predictor); used to build context/target masks.
        self._grid_h = resolution[0] // 16
        self._grid_w = resolution[1] // 16
        self._tokens_per_slot = self._grid_h * self._grid_w  # 16 * 32 = 512

        if self.use_predictor:
            ckpt = torch.load(pretrain_pt_path, map_location="cpu")
            self.predictor = _load_predictor(
                ckpt,
                resolution,
                num_frames=config.predictor_num_frames,
                tubelet_size=config.predictor_tubelet_size,
            )
            self.target_encoder = _build_target_encoder(
                resolution,
                num_frames=config.predictor_num_frames,
                tubelet_size=config.predictor_tubelet_size,
            )
            _load_target_encoder_weights(self.target_encoder, ckpt)
            del ckpt

            # Action / state projection: ego_status delta and current state, both 11-dim,
            # are projected to the encoder's 1024-dim token space and broadcast-added to
            # the context tokens before going into the predictor. This injects conditioning
            # without changing the predictor architecture (so pretrained weights still load).
            self.action_proj = nn.Linear(config.action_dim, 1024)
            self.state_proj = nn.Linear(config.action_dim, 1024)

            logger.info(
                "Predictor params: %d (trainable) | Target encoder params: %d (frozen / EMA)",
                sum(p.numel() for p in self.predictor.parameters()),
                sum(p.numel() for p in self.target_encoder.parameters()),
            )

        # Projector for predictor future features → planning dimension
        if self.use_predictor_features:
            self.future_projector = nn.Linear(1024, self.embed_dims)

        # Pre-allocated index ranges for context / target masks; reused every forward.
        # Slot 0 = context (current tubelet from t0,t1). Slot 1 = target (future tubelet t1,t2).
        self.register_buffer(
            "_ctx_idx", torch.arange(0, self._tokens_per_slot, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_tgt_idx",
            torch.arange(self._tokens_per_slot, 2 * self._tokens_per_slot, dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def ema_update_target_encoder(self, momentum: float):
        """Update target_encoder = m * target_encoder + (1 - m) * online_encoder."""
        if not self.use_predictor:
            return
        # img_backbone is the wrapper around vit_large; locate its ViT module.
        online = self.img_backbone
        # The wrapper stores the underlying ViT as `.backbone` or similar; fall back to params.
        online_params = dict(online.named_parameters())
        for name, target_p in self.target_encoder.named_parameters():
            online_p = online_params.get(name, None)
            if online_p is None:
                # Try with a leading "backbone." prefix (the wrapper convention).
                online_p = online_params.get("backbone." + name, None)
            if online_p is None:
                # Skip params that don't exist on the online side (e.g. wrapper-only modules).
                continue
            target_p.data.mul_(momentum).add_(online_p.data, alpha=1.0 - momentum)
        # Also EMA-update buffers (e.g. running stats) when shapes match.
        online_buffers = dict(online.named_buffers())
        for name, target_b in self.target_encoder.named_buffers():
            online_b = online_buffers.get(name, None)
            if online_b is None:
                online_b = online_buffers.get("backbone." + name, None)
            if online_b is None or online_b.shape != target_b.shape or not torch.is_floating_point(target_b):
                continue
            target_b.data.mul_(momentum).add_(online_b.data, alpha=1.0 - momentum)

    def build_predictor_masks(self, batch_size: int, device: torch.device):
        """Return ([masks_ctx], [masks_tgt]) where each entry has shape [B, tokens_per_slot]."""
        ctx = self._ctx_idx.to(device).unsqueeze(0).expand(batch_size, -1)
        tgt = self._tgt_idx.to(device).unsqueeze(0).expand(batch_size, -1)
        return [ctx], [tgt]

    def encode_target_video(self, video: torch.Tensor) -> torch.Tensor:
        """Run the frozen / EMA target encoder and return the future temporal slot.

        video: [B, C, predictor_num_frames, H, W]. For the default 4-frame clip
        [t0, t1, t1, t2], the encoder returns two temporal tubelets. We keep the
        last tubelet so its temporal position matches the predictor target mask.
        Returns [B, tokens_per_slot, 1024].
        """
        with torch.no_grad():
            self.target_encoder.eval()
            tokens = self.target_encoder(video)
            if tokens.shape[1] > self._tokens_per_slot:
                return tokens[:, -self._tokens_per_slot:]
            return tokens

    def forward(self, img, len_queue=None, **kwargs):
        B, N, C, H, W = img.size()
        img = img.reshape(B * N, C, H, W)
        if self.use_grid_mask:
            img = self.grid_mask(img)
        img = rearrange(img, '(B N) C H W -> B C N H W', B=B)
        raw_tokens = self.img_backbone(img)  # [B, tokens_per_slot, 1024]

        # Stash raw tokens for the model.forward() to consume (predictor runs there).
        self._last_raw_tokens = raw_tokens
        self._last_video_input = img

        img_feat = self.projector(raw_tokens)
        img_feat = rearrange(img_feat, 'B (H W) C -> B C H W', H=self._grid_h, W=self._grid_w)

        BN, C, H, W = img_feat.size()
        feat = img_feat.view(B, int(BN / B), C, H, W)

        bs, num_cam, c, h, w = feat.shape  # 1,6,256,12,20
        spatial_shape = (h, w)
        feat = feat.flatten(3).permute(1, 0, 3, 2)  # 6,1,240,256

        spatial_shape = torch.as_tensor([spatial_shape], dtype=torch.long, device=feat.device)
        level_start_index = torch.cat((spatial_shape.new_zeros((1,)), spatial_shape.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat.permute(0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        return feat_flatten, spatial_shape, level_start_index, kwargs

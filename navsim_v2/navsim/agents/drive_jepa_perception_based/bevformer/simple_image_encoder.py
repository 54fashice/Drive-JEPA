import os
import logging
import torch
import torch.nn as nn
from einops import rearrange
import yaml
from vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder import init_module

import vjepa2.src.models.vision_transformer as vit
import vjepa2.src.models.predictor as vit_pred

from vjepa2.src.masks.utils import apply_masks

from .grid_mask import GridMask
from ..drive_jepa_config import DriveJEPAConfig

logger = logging.getLogger(__name__)


def _generate_predictor_masks(batch_size, num_patches, mask_ratio, device, deterministic=False):
    """Generate context/target mask indices for the predictor."""
    num_keep = max(1, int(num_patches * (1 - mask_ratio)))
    if deterministic:
        # Even indices = context, odd = target (for inference reproducibility)
        ctx_ids = torch.arange(0, num_patches, 2, device=device)[:num_keep]
        tgt_ids = torch.arange(1, num_patches, 2, device=device)
        # Pad or trim to exact sizes
        if len(ctx_ids) < num_keep:
            extra = torch.arange(1, num_patches, 2, device=device)[:num_keep - len(ctx_ids)]
            ctx_ids = torch.cat([ctx_ids, extra])
            tgt_ids = torch.tensor([i for i in range(num_patches) if i not in ctx_ids.tolist()], device=device)
        ctx_ids = ctx_ids.unsqueeze(0).expand(batch_size, -1)
        tgt_ids = tgt_ids.unsqueeze(0).expand(batch_size, -1)
    else:
        noise = torch.rand(batch_size, num_patches, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ctx_ids = ids_shuffle[:, :num_keep].sort(dim=1).values
        tgt_ids = ids_shuffle[:, num_keep:].sort(dim=1).values
    return [ctx_ids], [tgt_ids]


def _load_predictor(checkpoint_dict, resolution, num_frames):
    """Load VisionTransformerPredictor from checkpoint and return it (frozen target_encoder is loaded separately)."""
    predictor = vit_pred.vit_predictor(
        img_size=resolution,
        patch_size=16,
        num_frames=num_frames,
        tubelet_size=2,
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


def _load_target_encoder(checkpoint_dict, resolution, num_frames):
    """Load a frozen copy of the ViT-L encoder using target_encoder weights."""
    model = vit.__dict__["vit_large"](
        input_size=resolution,
        num_frames=num_frames,
        patch_size=16,
        tubelet_size=2,
        uniform_power=True,
        use_rope=True,
        use_activation_checkpointing=True,
    )
    te_sd = checkpoint_dict["target_encoder"]
    te_sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in te_sd.items()}
    msg = model.load_state_dict(te_sd, strict=False)
    logger.info("Loaded target_encoder weights: %s", msg)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


class ImgEncoder(nn.Module):
    def __init__(self, config: DriveJEPAConfig, num_feature_levels=2):
        super().__init__()
        self.embed_dims = config.tf_d_model
        self.num_feature_levels = num_feature_levels
        num_cams = 1

        self.num_cams = num_cams
        self.use_lidar=False

        self.grid_mask = GridMask( True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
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

        # --- Predictor & frozen target encoder for auxiliary latent prediction ---
        self.use_predictor = getattr(config, "use_predictor", False)
        self.use_predictor_features = getattr(config, "use_predictor_features", False)
        if self.use_predictor:
            ckpt = torch.load(pretrain_pt_path, map_location="cpu")
            num_frames = 2
            self.predictor = _load_predictor(ckpt, resolution, num_frames)
            self.target_encoder = _load_target_encoder(ckpt, resolution, num_frames)
            del ckpt
            logger.info(
                "Predictor params: %d (trainable) | Target encoder params: %d (frozen)",
                sum(p.numel() for p in self.predictor.parameters()),
                sum(p.numel() for p in self.target_encoder.parameters()),
            )

        # Projector for predictor future features → planning dimension + fusion
        if self.use_predictor_features:
            self.future_projector = nn.Linear(1024, self.embed_dims)
            self.fusion_proj = nn.Conv2d(self.embed_dims * 2, self.embed_dims, 1)
            self._pred_mask_ratio = getattr(config, "pred_mask_ratio", 0.5)

    def forward(self,img,len_queue=None,**kwargs):

        B, N, C, H, W = img.size()
        img = img.reshape(B * N, C, H, W)
        if self.use_grid_mask:
            img = self.grid_mask(img)
        img = rearrange(img, '(B N) C H W -> B C N H W', B=B)
        raw_tokens = self.img_backbone(img)  # [B, num_patches, 1024]

        # Store raw tokens for predictor (before projection)
        self._last_raw_tokens = raw_tokens
        self._last_video_input = img

        # Project current encoder features
        img_feat = self.projector(raw_tokens)  # [B, 512, 256]
        img_feat = rearrange(img_feat, 'B (H W) C -> B C H W', H=16, W=32)  # [B, 256, 16, 32]

        # Fuse predictor future features with current image features before BEVFormer
        if self.use_predictor_features and hasattr(self, 'predictor'):
            B_tok = raw_tokens.shape[0]
            num_patches = raw_tokens.shape[1]
            deterministic = not self.training
            masks_ctx, masks_tgt = _generate_predictor_masks(
                B_tok, num_patches, self._pred_mask_ratio, raw_tokens.device, deterministic=deterministic
            )
            ctx_tokens = apply_masks(raw_tokens, masks_ctx)
            if self.training:
                pred_tokens = self.predictor(ctx_tokens, masks_ctx, masks_tgt)  # [B, N_tgt, 1024]
            else:
                with torch.no_grad():
                    pred_tokens = self.predictor(ctx_tokens, masks_ctx, masks_tgt)

            # Reconstruct full future feature map: context patches from encoder + predicted target patches
            future_full = raw_tokens.detach().clone()  # [B, 512, 1024]
            batch_idx = torch.arange(B_tok, device=raw_tokens.device).unsqueeze(1).expand(-1, pred_tokens.shape[1])
            future_full[batch_idx, masks_tgt[0]] = pred_tokens.to(future_full.dtype)

            # Project and reshape future features to match image feature spatial layout
            future_feat = self.future_projector(future_full)  # [B, 512, 256]
            future_feat = rearrange(future_feat, 'B (H W) C -> B C H W', H=16, W=32)  # [B, 256, 16, 32]

            # Concat along channel dim and fuse back to embed_dims
            img_feat = self.fusion_proj(torch.cat([img_feat, future_feat], dim=1))  # [B, 256, 16, 32]

        BN, C, H, W = img_feat.size()
        feat = img_feat.view(B, int(BN / B), C, H, W)

        bs, num_cam, c, h, w = feat.shape#1,6,256,12,20
        spatial_shape = (h, w)
        feat = feat.flatten(3).permute(1, 0, 3, 2)#6,1,240,256
        #feat = feat +lidar2img_embed[:,:,None]

        spatial_shape = torch.as_tensor(
            [spatial_shape], dtype=torch.long, device=feat.device)
        level_start_index = torch.cat((spatial_shape.new_zeros(
            (1,)), spatial_shape.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat.permute(0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        return feat_flatten, spatial_shape, level_start_index,kwargs

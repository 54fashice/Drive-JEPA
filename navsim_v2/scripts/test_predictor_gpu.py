"""GPU forward + backward test for the ego-conditioned future predictor.

What we verify:
  1. The model instantiates and the predictor + EMA target encoder load pretrained weights.
  2. forward() returns z_pred with shape [B, tokens_per_slot, 1024] (raw 1024-dim predictor output).
  3. The L1 latent prediction loss vs (t1, t2) target encoder is finite and gives non-zero
     gradients to the online encoder, predictor, and ego condition MLP.
  4. The target encoder receives NO gradients (it's EMA-updated, not trained).
  5. EMA update changes target_encoder weights when online encoder has drifted.
  6. Scoring gradients reach both future-attention modules and the predictor.
"""
import os
import sys

navsim_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, navsim_root)
sys.path.insert(0, os.path.join(navsim_root, "vjepa2"))
os.chdir(navsim_root)

assert os.getenv("NAVSIM_EXP_ROOT"), "Set NAVSIM_EXP_ROOT first"

import torch

from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

config = DriveJEPAConfig()
config.use_predictor = True
config.use_predictor_features = True
config.use_scorer_future = True

print("Creating model ...")
torch.manual_seed(0)
model = DriveJEPAModel(config)
checkpoint = torch.load(
    os.path.join(os.environ["NAVSIM_EXP_ROOT"], "Drive-JEPA-cache", "vitl_merge_3dataset_e50.pt"),
    map_location="cpu", mmap=True, weights_only=False,
)
predictor_weights = {
    k.replace("module.", "").replace("backbone.", ""): v
    for k, v in checkpoint["predictor"].items()
}
print("Strict pretrained predictor load:", model._backbone.predictor.load_state_dict(predictor_weights, strict=True))
del predictor_weights, checkpoint
assert isinstance(model._backbone.ego_condition_mlp[1], torch.nn.GELU)
assert model._backbone.ego_condition_mlp[0].in_features == 22
assert model._backbone.ego_condition_mlp[-1].out_features == 1024
assert not hasattr(model._backbone, "action_proj")
assert not hasattr(model._backbone, "state_proj")
model = model.to(device)
model.train()

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print("Trainable: {:,} | Frozen: {:,}".format(trainable, frozen))

B = 2
features = {
    "camera_feature_1": torch.randn(B, 3, 256, 512, device=device),
    "camera_feature_2": torch.randn(B, 3, 256, 512, device=device),
    "ego_status": torch.randn(B, 2, 11, device=device),
    "lidar2img": torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).repeat(B, 2, 1, 1),
    "img_shape": [[(256, 512)] for _ in range(B)],
}

print("Running forward pass ...")
output = model(features)

print("\n=== Output keys ===")
for k, v in output.items():
    if isinstance(v, torch.Tensor):
        print("  %s: %s" % (k, list(v.shape)))
    elif v is None:
        print("  %s: None" % k)
    else:
        print("  %s: %s" % (k, type(v).__name__))

z_pred = output.get("z_pred", None)
assert z_pred is not None, "z_pred is None even though use_predictor=True!"
print("\nz_pred shape:", list(z_pred.shape))
assert z_pred.shape[-1] == 1024, "z_pred must be 1024-dim (raw encoder dim)"

# --- Build a (t1, t2) target ---
cam_prev = features["camera_feature_2"]
cam_now = features["camera_feature_1"]
cam_future = torch.randn(B, 3, 256, 512, device=device)
print("\nComputing target features via EMA target encoder ...")
z_target = model.compute_target_features(cam_prev, cam_now, cam_future)
print("z_target shape:", list(z_target.shape))
assert z_target.shape == z_pred.shape, "z_pred and z_target must match in shape"
assert not z_target.requires_grad, "z_target must be detached"

loss = model.predictor_loss(z_pred, z_target)
print("predictor_loss (no mask):", float(loss.detach()))
assert torch.isfinite(loss), "Loss must be finite"

# Mask path: sample 0 valid, sample 1 invalid.
mask_partial = torch.tensor([1, 0], dtype=torch.bool, device=device)
loss_masked = model.predictor_loss(z_pred, z_target, valid_mask=mask_partial)
print("predictor_loss (mask=[1,0]):", float(loss_masked.detach()))
assert torch.isfinite(loss_masked)

# All-invalid mask: loss should be zero (no contribution).
mask_zero = torch.zeros(B, dtype=torch.bool, device=device)
loss_all_zero = model.predictor_loss(z_pred, z_target, valid_mask=mask_zero)
print("predictor_loss (mask=all zero):", float(loss_all_zero.detach()))
assert float(loss_all_zero.detach()) == 0.0, "All-zero mask must produce zero loss"

print("\nBackward on predictor_loss ...")
loss.backward(retain_graph=True)


def _grad_norm(params):
    g = 0.0
    for p in params:
        if p.grad is not None:
            g += p.grad.detach().norm().item() ** 2
    return g ** 0.5


pred_grad = _grad_norm(model._backbone.predictor.parameters())
enc_grad = _grad_norm(model._backbone.img_backbone.parameters())
condition_grad = _grad_norm(model._backbone.ego_condition_mlp.parameters())
future_proj_grad = _grad_norm(model._backbone.future_projector.parameters())
print("predictor grad norm:   %.6f (expected > 0)" % pred_grad)
print("online enc grad norm:  %.6f (expected > 0)" % enc_grad)
print("ego condition MLP grad norm: %.6f (expected > 0)" % condition_grad)
print("future_projector grad: %.6f (note: only gets grads via BEV/scorer path)" % future_proj_grad)
assert pred_grad > 0, "predictor must receive gradients"
assert enc_grad > 0, "online encoder must receive gradients (predictor backward propagates through it)"
assert condition_grad > 0, "ego_condition_mlp must receive gradients"

print("\nBackward on scorer output to verify both future-fusion paths ...")
model.zero_grad(set_to_none=True)
scoring_loss = output["pred_logit"].float().square().mean()
assert torch.isfinite(scoring_loss)
scoring_loss.backward()
for name, module in (
    ("predictor", model._backbone.predictor),
    ("ego_condition_mlp", model._backbone.ego_condition_mlp),
    ("future_projector", model._backbone.future_projector),
    ("future_cross_attn", model.future_cross_attn),
    ("future_scorer_attn", model.scorer.future_scorer_attn),
):
    grad = _grad_norm(module.parameters())
    print("scoring -> %s grad norm: %.6f" % (name, grad))
    assert grad > 0, "%s must receive scoring gradients" % name

# Target encoder must have NO grads.
te_has_grad = any(
    p.grad is not None and p.grad.detach().abs().sum() > 0
    for p in model._backbone.target_encoder.parameters()
)
print("target_encoder has gradients:", te_has_grad, "(should be False)")
assert not te_has_grad

# --- EMA update sanity ---
print("\nSanity: drift the online encoder, then EMA-update target. Target should move.")
# Take a snapshot of one target encoder param
te_param_name, te_param = next(iter(model._backbone.target_encoder.named_parameters()))
te_before = te_param.detach().clone()

# Manually perturb the matching online param to simulate optimizer step.
online_params = dict(model._backbone.img_backbone.named_parameters())
match = online_params.get(te_param_name, None)
if match is None:
    match = online_params.get("backbone." + te_param_name, None)
assert match is not None, "could not find matching online param for {}".format(te_param_name)
with torch.no_grad():
    match.add_(torch.randn_like(match) * 1e-2)

model.ema_update(momentum=0.5)  # large drift so the change is visible
diff = (te_param.detach() - te_before).abs().max().item()
print("max abs change to target param after EMA update: %.6e" % diff)
assert diff > 0, "EMA update did not change target encoder"

print("\nAll predictor / EMA checks PASSED.")

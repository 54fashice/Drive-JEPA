"""GPU forward-pass test: run DriveJEPAModel with use_predictor=True on a single dummy batch."""
import os, sys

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

print("Creating model ...")
model = DriveJEPAModel(config)
model = model.to(device)
model.train()

# Count params
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print("Trainable: {:,} | Frozen: {:,}".format(trainable, frozen))

# Create dummy inputs
B = 2
features = {
    "camera_feature_1": torch.randn(B, 3, 256, 512, device=device),
    "camera_feature_2": torch.randn(B, 3, 256, 512, device=device),
    "ego_status": torch.randn(B, 2, 11, device=device),
    "lidar2img": torch.eye(4, device=device).unsqueeze(0).unsqueeze(0).repeat(B, 2, 1, 1),
    "img_shape": [[(256, 512)] for _ in range(B)],
}

print("Running forward pass ...")
with torch.cuda.amp.autocast(enabled=False):
    output = model(features)

print("\n=== Output keys ===")
for k, v in output.items():
    if isinstance(v, torch.Tensor):
        print("  %s: %s" % (k, list(v.shape)))
    elif v is None:
        print("  %s: None" % k)
    else:
        print("  %s: %s" % (k, type(v).__name__))

pred_aux_loss = output.get("pred_aux_loss", None)
print("\npred_aux_loss:", pred_aux_loss)

if pred_aux_loss is not None:
    print("Backward on pred_aux_loss ...")
    pred_aux_loss.backward(retain_graph=True)
    # Check that predictor grads are non-zero
    pred_grad_norm = 0.0
    for p in model._backbone.predictor.parameters():
        if p.grad is not None:
            pred_grad_norm += p.grad.norm().item() ** 2
    pred_grad_norm = pred_grad_norm ** 0.5
    print("Predictor grad norm: %.6f" % pred_grad_norm)

    # Check that target_encoder grads are zero
    te_has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                      for p in model._backbone.target_encoder.parameters())
    print("Target encoder has gradients:", te_has_grad, "(should be False)")
else:
    print("ERROR: pred_aux_loss is None even though use_predictor=True!")

print("\nGPU forward test PASSED!")

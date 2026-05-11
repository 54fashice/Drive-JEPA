"""Quick smoke test: instantiate DriveJEPAModel with use_predictor=True and print param counts."""
import os, sys

# Ensure correct PYTHONPATH
navsim_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, navsim_root)
sys.path.insert(0, os.path.join(navsim_root, "vjepa2"))

os.chdir(navsim_root)

# Must have NAVSIM_EXP_ROOT set
assert os.getenv("NAVSIM_EXP_ROOT"), "Set NAVSIM_EXP_ROOT first"

from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig

config = DriveJEPAConfig()
config.use_predictor = True

print("Instantiating model with use_predictor=True ...")
from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel
model = DriveJEPAModel(config)

# Count params
trainable = 0
frozen = 0
for p in model.parameters():
    if p.requires_grad:
        trainable += p.numel()
    else:
        frozen += p.numel()

print("=" * 60)
print("Trainable params: {:,}".format(trainable))
print("Frozen params:    {:,}".format(frozen))
print("Total params:     {:,}".format(trainable + frozen))
print("=" * 60)

if hasattr(model._backbone, "predictor"):
    pred_p = sum(p.numel() for p in model._backbone.predictor.parameters())
    te_p = sum(p.numel() for p in model._backbone.target_encoder.parameters())
    enc_p = sum(p.numel() for p in model._backbone.img_backbone.parameters())
    proj_p = sum(p.numel() for p in model._backbone.projector.parameters())
    rest_p = trainable - pred_p - enc_p - proj_p
    print("  Encoder (img_backbone):  {:,} params".format(enc_p))
    print("  Projector:               {:,} params".format(proj_p))
    print("  Predictor:               {:,} params (trainable)".format(pred_p))
    print("  Target encoder:          {:,} params (frozen)".format(te_p))
    print("  Rest (BEV/traj/scorer):  {:,} params".format(rest_p))

print("\nDone! Model instantiation successful.")

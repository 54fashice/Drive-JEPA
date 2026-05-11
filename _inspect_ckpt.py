import torch
import sys

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "exp/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt"
ckpt = torch.load(ckpt_path, map_location="cpu")

print("=== Top-level keys ===")
for k in sorted(ckpt.keys()):
    v = ckpt[k]
    if isinstance(v, dict):
        print("  %s: dict with %d keys" % (k, len(v)))
    elif hasattr(v, "shape"):
        print("  %s: tensor %s" % (k, v.shape))
    else:
        print("  %s: %s" % (k, type(v).__name__))

print()

# Check each dict for predictor vs encoder keys
for k in sorted(ckpt.keys()):
    v = ckpt[k]
    if not isinstance(v, dict):
        continue
    pred_keys = [sk for sk in v.keys() if "pred" in sk.lower()]
    print("--- %s ---" % k)
    
    # Get unique prefixes
    prefixes = set()
    for sk in v.keys():
        prefix = sk.split(".")[0]
        prefixes.add(prefix)
    print("  Key prefixes: %s" % sorted(prefixes))
    
    if pred_keys:
        print("  Predictor-related keys (%d):" % len(pred_keys))
        for pk in pred_keys[:15]:
            if hasattr(v[pk], "shape"):
                print("    %s: %s" % (pk, v[pk].shape))
            else:
                print("    %s: %s" % (pk, type(v[pk]).__name__))
        if len(pred_keys) > 15:
            print("    ... (%d total)" % len(pred_keys))
    else:
        print("  NO predictor keys found")
    print()

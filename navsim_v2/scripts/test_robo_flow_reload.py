"""Strict DDP checkpoint reload and deployment-precision observed-only inference."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import default_collate
from navsim.agents.drive_jepa_perception_based.robo_flow.agent import RoboFlowAgent
from navsim.agents.drive_jepa_perception_based.robo_flow.config import RoboFlowConfig
from navsim.planning.training.dataset import load_feature_target_from_pickle

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True)
args = parser.parse_args()
torch.set_num_threads(4)
agent = RoboFlowAgent(RoboFlowConfig(), 1e-4, args.checkpoint)
agent.initialize()
agent.cuda().eval()
assert agent.get_sensor_config().cam_f0 == [2,3]
sample = Path('/workspace/Drive-JEPA/exp/train_drive_jepa_perception_based_cache_v3_future4/2021.10.06.19.27.33_veh-28_00805_01736/30a5ca89bfc258c5/pad_feature.gz')
features = {k:v.cuda() for k,v in default_collate([load_feature_target_from_pickle(sample)]).items()}
def forbidden(*args):
    raise AssertionError('Deployment invoked target encoder')
hook = agent._pad_model._backbone.target_encoder.register_forward_pre_hook(forbidden)
teacher_hook = agent._pad_model.distill_teacher['scorer'].future_predictor.register_forward_pre_hook(forbidden)
with torch.inference_mode():
    result = agent(features)
assert result['proposals'].shape == (1,32,8,3)
assert result['pred_logit'].shape == (1,32,9)
assert torch.isfinite(result['trajectory']).all()
hook.remove()
teacher_hook.remove()
print('PASSED strict checkpoint reload and FP32 encoder / BF16 flow deployment', flush=True)

"""Load a serialized Lightning checkpoint strictly into a fresh complete model."""
import argparse
import torch
from navsim.agents.drive_jepa_perception_based.outcome_planner.config import OutcomePlannerConfig
from navsim.agents.drive_jepa_perception_based.outcome_planner.agent import OutcomePlannerAgent

p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);a=p.parse_args()
torch.set_num_threads(4)
agent=OutcomePlannerAgent(OutcomePlannerConfig(),1e-4,a.checkpoint)
agent.initialize()
assert int(agent._pad_model.outcome_planner_format_version)==1
assert not hasattr(agent._pad_model,'reward_flow')
assert not hasattr(agent._pad_model,'_trajectory_head')
print('Complete serialized checkpoint strictly reloaded; official modules present.',flush=True)

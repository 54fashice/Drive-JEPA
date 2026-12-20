"""Contracts that protect causality, local geometry and critic gradient routing."""
import unittest
import torch
from torch import nn
from navsim.agents.drive_jepa_perception_based.outcome_planner.config import OutcomePlannerConfig
from navsim.agents.drive_jepa_perception_based.outcome_planner.history import align_previous
from navsim.agents.drive_jepa_perception_based.outcome_planner.scorer import PlannerScorer
from navsim.agents.drive_jepa_perception_based.outcome_planner.agent import FrozenCritic
from navsim.agents.drive_jepa_perception_based.outcome_planner.vendor.maneuverflow.ecfr import EvidenceCoupledFrenetRefiner
from navsim.agents.drive_jepa_perception_based.outcome_planner.vendor.maneuverflow.trajectory_codec import trajectory_to_flow_state
from navsim.agents.drive_jepa_perception_based.outcome_planner.vendor.maneuverflow.frenet_geometry import trajectory_to_frenet_residual,frenet_residual_to_trajectory


class PlannerContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4);torch.set_num_threads(2)
        self.config=OutcomePlannerConfig()

    def test_official_refiner_initial_identity_and_geometry_inverse(self):
        cfg=self.config;refiner=EvidenceCoupledFrenetRefiner(cfg).eval()
        paths=torch.randn(2,3,8,3);paths[...,2]*=.1
        memory={'memory_tokens':torch.randn(2,3,5,256)}
        result=refiner(trajectory_to_flow_state(paths,cfg),memory,base_hypotheses=paths)
        torch.testing.assert_close(result['refined_hypotheses'],paths)
        target=paths+torch.randn_like(paths)*.1
        residual=trajectory_to_frenet_residual(paths,target)
        restored,_,_=frenet_residual_to_trajectory(paths,residual)
        torch.testing.assert_close(restored,target)

    def test_previous_plan_transformation_and_no_extrapolation(self):
        paths=torch.zeros(1,8,3);paths[0,:,0]=torch.arange(1,9)
        pose=torch.tensor([[-1.,0.,0.]])
        aligned=align_previous(paths,pose)
        torch.testing.assert_close(aligned[0,:,0],torch.arange(8).float())
        self.assertEqual(aligned.shape,(1,8,3))
        # Index 0 is current time; the final token is +3.5s, not +4s.
        pose=torch.tensor([[0.,0.,torch.pi/2]])
        rotated=align_previous(paths,pose)
        torch.testing.assert_close(rotated[0,:,1],paths[0,:,0])

    def test_frozen_critic_trains_coordinates_without_updating_critic(self):
        scorer=PlannerScorer(self.config).eval()
        paths=torch.randn(1,3,8,3,requires_grad=True)
        memory=torch.randn(1,6,256);ego=torch.randn(1,256)
        history=scorer.history_tokens(torch.zeros(1,8,3),torch.tensor([False])).detach()
        critic=FrozenCritic(scorer)
        result=torch.func.functional_call(critic,{k:v.detach() for k,v in critic.named_parameters()},(paths,memory,ego,history))
        (-result.mean()).backward()
        self.assertGreater(float(paths.grad.norm()),0)
        self.assertTrue(all(p.grad is None for p in scorer.parameters()))
        # Regular outcome training has the opposite coordinate routing.
        paths.grad=None
        logits,_=scorer.score_candidates(paths,memory,ego,history)
        logits.square().mean().backward()
        self.assertIsNone(paths.grad)
        self.assertTrue(any(p.grad is not None for p in scorer.parameters()))

    def test_missing_history_hides_plan_contents(self):
        scorer=PlannerScorer(self.config).eval();missing=torch.tensor([False])
        first=scorer.history_tokens(torch.randn(1,8,3),missing)
        second=scorer.history_tokens(torch.randn(1,8,3)*100,missing)
        torch.testing.assert_close(first,second,rtol=0,atol=0)


if __name__=='__main__':unittest.main()

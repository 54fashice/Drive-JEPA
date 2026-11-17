"""Regression checks for causal prediction, supervision and official source reuse."""
import ast
import hashlib
import json
from pathlib import Path
import unittest
import torch
from torch import nn
from navsim.agents.drive_jepa_perception_based.robo_flow.backbone import encode_state, predicted_state
from navsim.agents.drive_jepa_perception_based.robo_flow.model import RoboFlowModel
from navsim.agents.drive_jepa_perception_based.robo_flow.config import RoboFlowConfig
from navsim.agents.drive_jepa_perception_based.robo_flow.flow import RewardFlow
from navsim.agents.drive_jepa_perception_based.robo_flow.vendor.robojepa.predictor import VisionTransformerPredictor


class RoboFlowTest(unittest.TestCase):
    def test_state_units_and_command(self):
        value = torch.tensor([[20., -40., torch.pi, 15., -30., 5., -10., 0., 1., 0., 0.]])
        result = encode_state(value)
        torch.testing.assert_close(result[0, :2], torch.tensor([1., -2.]))
        torch.testing.assert_close(result[0, 4:8], torch.tensor([1., -2., 1., -2.]))
        torch.testing.assert_close(result[0, 8:], value[0, 7:])
        value[:, 2] += 2*torch.pi
        torch.testing.assert_close(encode_state(value), result, atol=1e-6, rtol=1e-6)
        raw = torch.randn(3, 12, requires_grad=True)
        feedback = predicted_state(raw)
        torch.testing.assert_close(feedback[:, 8:].sum(-1), torch.ones(3))
        torch.testing.assert_close(feedback[:, :2], raw[:, :2])
        feedback[:, 8].sum().backward()
        self.assertGreater(raw.grad[:, 8:].abs().sum().item(), 0)

    def test_target_pairs_are_separate_and_stopped(self):
        model = RoboFlowModel.__new__(RoboFlowModel)
        nn.Module.__init__(model)
        model.transform = nn.Identity()
        teacher = nn.Module()
        seen = []
        def encode(video):
            seen.append(video.detach().clone())
            return video.mean((1, 2, 3, 4))[:, None, None].expand(-1, 512, 1024)
        teacher.encode_target_video = encode
        model._backbone = teacher
        current = torch.ones(2, 3, 256, 512, requires_grad=True)
        future = torch.stack((current*2, current*3), 1)
        result = model.encode_future_targets({'camera_feature_1': current}, {'camera_feature_future_seq': future})
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0][:, 0, :, 0, 0], torch.tensor([[1.,2.],[2.,3.],[1.,2.],[2.,3.]]))
        self.assertEqual(result.shape, (2, 2, 512, 1024))
        self.assertFalse(result.requires_grad)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA SDPA required by the released predictor')
    def test_causal_prefix_and_autoregressive_gradient(self):
        torch.manual_seed(4)
        predictor = VisionTransformerPredictor(grid_height=2, grid_width=4, patch_size=2,
            num_frames=4, tubelet_size=1, embed_dim=32, predictor_embed_dim=48,
            depth=2, num_heads=4, num_views=1, action_tokens=1, action_dim=12,
            state_tokens=1, state_dim=12, decode_state=True, use_rope=True,
            attn_impl='sdpa', local_attn_window=(2,-1,-1)).cuda().eval()
        x = torch.randn(2, 2, 1, 2, 4, 32, device='cuda', requires_grad=True)
        old = torch.randn(2, 2, 12, device='cuda')
        now = torch.randn_like(old)
        first, _, state, _ = predictor(x[:, :1], old[:, :1], now[:, :1])
        whole, _, _, _ = predictor(x, old, now)
        torch.testing.assert_close(first, whole[:, :1], atol=2e-5, rtol=2e-4)
        first.retain_grad(); state.retain_grad()
        rolled, _, _, _ = predictor(torch.cat((x[:, :1], first), 1), old,
                                   torch.cat((now[:, :1], predicted_state(state)), 1))
        rolled[:, -1].square().mean().backward()
        self.assertGreater(first.grad.abs().sum().item(), 0)
        self.assertGreater(state.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA flow precision test')
    def test_flow_loss_uses_future_context_gradients(self):
        torch.manual_seed(11)
        flow = RewardFlow(RoboFlowConfig()).cuda().eval()
        query = torch.randn(1, 32, 256, device='cuda', requires_grad=True)
        observed = torch.randn(1, 8, 256, device='cuda')
        future = torch.randn(1, 16, 256, device='cuda', requires_grad=True)
        paths = torch.randn(1, 3, 8, 3, device='cuda', requires_grad=True)
        labels = torch.rand(1, 3, 9, device='cuda', requires_grad=True)
        loss = flow.training_loss(query, torch.cat((observed,future),1), paths, labels)
        loss.backward()
        self.assertTrue(torch.isfinite(future.grad).all())
        self.assertGreater(future.grad.abs().sum().item(), 0)
        self.assertGreater(query.grad.abs().sum().item(), 0)
        self.assertIsNone(paths.grad)
        self.assertIsNone(labels.grad)

    def test_vendor_integrity_and_official_sampling_ast(self):
        root = Path(__file__).resolve().parents[3]
        record = json.loads((root/'navsim_v2/navsim/agents/drive_jepa_perception_based/robo_flow/vendor/provenance.json').read_text())
        for package in record.values():
            for entry in package['files'].values():
                self.assertEqual(hashlib.sha256((root/entry['destination']).read_bytes()).hexdigest(), entry['vendored_sha256'])
        entry = record['FlowR2A']['extracted_methods']
        self.assertEqual(hashlib.sha256((root/entry['file']).read_bytes()).hexdigest(), entry['sha256'])
        official = Path('/workspace/references/FlowR2A/navsim/agents/flowr2a/flowr2a_model.py')
        if official.is_file():
            released = {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(official.read_text())) if isinstance(n, ast.FunctionDef)}
            for n in ast.walk(ast.parse((root/entry['file']).read_text())):
                if isinstance(n, ast.FunctionDef):
                    self.assertEqual(ast.dump(n, include_attributes=False), released[n.name])


if __name__ == '__main__':
    unittest.main()

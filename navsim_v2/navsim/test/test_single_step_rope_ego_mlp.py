"""Regression tests for the single-step RoPE and ego-condition ablation."""

import unittest

import torch
from torch import nn
import torch.utils.checkpoint

from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel
from vjepa2.src.models.predictor import VisionTransformerPredictor
from vjepa2.src.models.utils.modules import RoPEAttention


class EchoPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, tokens, masks_ctx, masks_tgt):
        self.calls += 1
        return tokens


class WindowEncoder(nn.Module):
    def encode_target_video(self, video):
        self.video = video.detach().clone()
        return video[:, :, -2:].mean(dim=(2, 3, 4))[:, None, :]


def bare_model():
    model = DriveJEPAModel.__new__(DriveJEPAModel)
    nn.Module.__init__(model)
    return model


class SingleStepRopeEgoMLPTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_rectangular_coordinates(self):
        attention = RoPEAttention(dim=48, num_heads=4, grid_size=16)
        ids = torch.tensor([16, 256, 512, 1023])
        t, h, w = attention.separate_positions(ids, 16, 32)
        self.assertEqual(t.tolist(), [0, 0, 1, 1])
        self.assertEqual(h.tolist(), [0, 8, 0, 15])
        self.assertEqual(w.tolist(), [16, 0, 0, 31])

    def test_square_coordinates_unchanged(self):
        attention = RoPEAttention(dim=48, num_heads=4, grid_size=16)
        ids = torch.arange(512)
        for original, explicit in zip(
            attention.separate_positions(ids), attention.separate_positions(ids, 16, 16)
        ):
            torch.testing.assert_close(original, explicit)

    def test_rope_forward_and_checkpoint_gradients_agree(self):
        kwargs = dict(
            img_size=(32, 64), patch_size=16, num_frames=4, tubelet_size=2,
            embed_dim=32, predictor_embed_dim=48, depth=2, num_heads=4,
            use_mask_tokens=True, use_rope=True,
        )
        plain = VisionTransformerPredictor(**kwargs)
        checkpointed = VisionTransformerPredictor(**kwargs, use_activation_checkpointing=True)
        checkpointed.load_state_dict(plain.state_dict(), strict=True)
        ctx = [torch.arange(8).expand(2, -1)]
        tgt = [torch.arange(8, 16).expand(2, -1)]
        source = torch.randn(2, 8, 32)
        results = []
        for model in (plain, checkpointed):
            calls = []

            def record(module, args, kw):
                calls.append((kw.get("T"), kw.get("H_patches"), kw.get("W_patches")))

            hooks = [block.register_forward_pre_hook(record, with_kwargs=True)
                     for block in model.predictor_blocks]
            x = source.clone().requires_grad_()
            try:
                output = model(x, ctx, tgt)
                output.square().mean().backward()
            finally:
                for hook in hooks:
                    hook.remove()
            self.assertTrue(calls)
            self.assertTrue(all(call == (2, 2, 4) for call in calls))
            self.assertEqual(output.shape, (2, 8, 32))
            results.append((output.detach(), x.grad, [p.grad for p in model.parameters()]))
        torch.testing.assert_close(results[0][0], results[1][0])
        torch.testing.assert_close(results[0][1], results[1][1])
        for a, b in zip(results[0][2], results[1][2]):
            if a is None:
                self.assertIsNone(b)
            else:
                torch.testing.assert_close(a, b)

    def test_observed_endpoints_and_gradients(self):
        model = bare_model()
        backbone = nn.Module()
        backbone.ego_condition_mlp = nn.Sequential(nn.Linear(22, 32), nn.GELU(), nn.Linear(32, 8))
        backbone.predictor = EchoPredictor()
        backbone.build_predictor_masks = lambda batch, device: ([], [])
        model._backbone = backbone
        history = torch.randn(2, 4, 11, requires_grad=True)
        tokens = torch.randn(2, 3, 8, requires_grad=True)
        captured = []
        hook = backbone.ego_condition_mlp.register_forward_pre_hook(
            lambda module, args: captured.append(args[0].detach().clone())
        )
        try:
            result = model._predict_future_tokens(tokens, history)
        finally:
            hook.remove()
        endpoints = torch.cat([history[:, -2], history[:, -1]], dim=-1)
        torch.testing.assert_close(captured[0], endpoints)
        expected = tokens + backbone.ego_condition_mlp(endpoints)[:, None]
        torch.testing.assert_close(result, expected)
        self.assertEqual(backbone.predictor.calls, 1)
        result.square().mean().backward()
        self.assertEqual(history.grad[:, :-2].abs().sum().item(), 0)
        self.assertGreater(history.grad[:, -2].abs().sum().item(), 0)
        self.assertGreater(history.grad[:, -1].abs().sum().item(), 0)
        self.assertGreater(history.grad[:, -2:, -4:].abs().sum().item(), 0)
        self.assertGreater(tokens.grad.abs().sum().item(), 0)

    def test_original_target_window_and_stop_gradient(self):
        model = bare_model()
        model.transform = nn.Identity()
        model._backbone = WindowEncoder()
        frames = torch.arange(3, dtype=torch.float32)[None, :, None, None, None]
        frames = frames.expand(2, 3, 3, 2, 3).requires_grad_()
        target = model.compute_target_features(frames[:, 0], frames[:, 1], frames[:, 2])
        expected = torch.tensor([0., 1., 1., 2.]).expand(2, -1)
        torch.testing.assert_close(model._backbone.video[:, 0, :, 0, 0], expected)
        self.assertFalse(target.requires_grad)

    def test_missing_future_mask_has_no_gradient(self):
        model = bare_model()
        pred = torch.zeros(2, 3, 8, requires_grad=True)
        target = torch.ones_like(pred)
        loss = model.predictor_loss(pred, target, torch.tensor([True, False]))
        loss.backward()
        self.assertGreater(pred.grad[0].abs().sum().item(), 0)
        self.assertEqual(pred.grad[1].abs().sum().item(), 0)
        self.assertEqual(model.predictor_loss(pred, target, torch.zeros(2)).item(), 0)


if __name__ == "__main__":
    unittest.main()

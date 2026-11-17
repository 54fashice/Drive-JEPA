"""Full-module candidate gradients, factual-only anchoring and verified distillation."""
import ast
import hashlib
import json
from pathlib import Path
import unittest
import torch
from torch import nn
from navsim.agents.drive_jepa_perception_based.robo_flow.config import RoboFlowConfig
from navsim.agents.drive_jepa_perception_based.robo_flow.distillation import ConservativeClover, balanced_score_losses
from navsim.agents.drive_jepa_perception_based.robo_flow.outcome import OutcomeScorer
from navsim.agents.drive_jepa_perception_based.robo_flow.model import RoboFlowModel


class OutcomeCloverTest(unittest.TestCase):
    def test_all_nine_metrics_receive_gradients(self):
        logits = torch.zeros(2, 5, 9, requires_grad=True)
        labels = torch.tensor([0., .1, .5, .8, 1.])[None, :, None].expand(2,5,9)
        sub, final, metric = balanced_score_losses(logits, labels)
        (sub+final).backward()
        self.assertEqual(metric.shape, (9,))
        self.assertTrue((logits.grad.abs().sum((0,1)) > 0).all())
        self.assertGreater(RoboFlowConfig().sub_score_weight, 0)

    def test_score_strata_do_not_follow_population_imbalance(self):
        labels = torch.tensor([.1,.5,.9])[None,:,None].expand(1,3,9)
        logits = torch.tensor([-.3, .2, .1])[None,:,None].expand(1,3,9)
        before = balanced_score_losses(logits, labels)
        indices = torch.tensor([0,1,2,2,2,2,2,2])
        after = balanced_score_losses(logits[:,indices], labels[:,indices])
        for x,y in zip(before,after): torch.testing.assert_close(x,y)

    def test_teacher_cannot_select_unsafe_or_unverified_paths(self):
        clover = ConservativeClover(RoboFlowConfig())
        paths = torch.arange(4.).reshape(1,4,1,1).expand(1,4,8,3).clone()
        labels = torch.ones(1,4,9)
        labels[0,:,8] = torch.tensor([.9,.95,.6,.8])
        labels[0,1,0] = 0.0
        labels[0,3,1] = 0.0
        teacher = torch.logit(torch.full_like(labels,.9))
        experts, selected, mask = clover.select(paths, labels, teacher)
        self.assertGreater(mask.sum().item(), 0)
        self.assertTrue((experts[mask] == 0).all())
        self.assertTrue((selected[mask][:,:3] == 1).all())
        _, _, rejected = clover.select(paths, labels, -teacher)
        self.assertFalse(rejected.any())

    def test_empty_verified_set_has_zero_coverage_gradient(self):
        clover = ConservativeClover(RoboFlowConfig())
        proposals = torch.randn(2,32,8,3, requires_grad=True)
        experts = torch.randn(2,8,8,3)
        loss = clover.coverage([proposals]*4, experts, torch.zeros(2,8,dtype=torch.bool), .1)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(proposals.grad.abs().sum().item(), 0)

    def test_flow_targets_keep_exact_source_labels(self):
        pool = torch.arange(49.).reshape(1,49,1,1).expand(1,49,8,3).clone()
        labels = torch.arange(49.).reshape(1,49,1).expand(1,49,9)/48
        experts = pool[:,40:48]
        expert_labels = labels[:,40:48]
        mask = torch.tensor([[True,False,False,False,False,False,False,False]])
        paths, rewards = ConservativeClover.flow_targets(pool,labels,experts,expert_labels,mask)
        self.assertEqual(paths.shape,(1,17,8,3))
        ids = paths[0,:,0,0].long()
        torch.testing.assert_close(rewards[0],labels[0,ids])
        self.assertEqual(ids[8].item(),48)
        self.assertEqual(ids[9].item(),40)

    @unittest.skipUnless(torch.cuda.is_available(), 'Full CUDA outcome modules')
    def test_outcome_supervision_reaches_memory_not_candidate_coordinates(self):
        torch.manual_seed(5)
        scorer = OutcomeScorer(RoboFlowConfig()).cuda().eval()
        paths = torch.randn(2,4,8,3,device='cuda',requires_grad=True)
        memory = torch.randn(2,24,256,device='cuda',requires_grad=True)
        ego = torch.randn(2,256,device='cuda',requires_grad=True)
        logits, states = scorer.score_candidates(paths,memory,ego)
        logits.square().mean().backward()
        self.assertEqual(logits.shape,(2,4,9))
        self.assertGreater(memory.grad[:,8:].abs().sum().item(),0)
        self.assertGreater((states[:,0]-states[:,1]).abs().sum().item(),0)
        self.assertIsNone(paths.grad)

    @unittest.skipUnless(torch.cuda.is_available(), 'Full CUDA outcome modules')
    def test_factual_query_is_isolated_and_target_is_stopped(self):
        model = RoboFlowModel.__new__(RoboFlowModel)
        nn.Module.__init__(model)
        model.scorer = OutcomeScorer(RoboFlowConfig()).cuda().train()
        memory = torch.randn(2,24,256,device='cuda',requires_grad=True)
        ego = torch.randn(2,256,device='cuda',requires_grad=True)
        teacher = torch.randn(2,2,512,1024,device='cuda',requires_grad=True)
        calls = []
        hook = model.scorer.future_predictor.register_forward_pre_hook(lambda m,a:calls.append(a[0].shape[1]))
        targets = {'trajectory':torch.randn(2,8,3,device='cuda'),
                   'has_future_frame_seq':torch.ones(2,2,device='cuda')}
        loss = model.realized_future_loss(targets,{'outcome_context':(memory,ego)},teacher)
        loss.backward(); hook.remove()
        self.assertEqual(calls,[1])
        self.assertIsNone(memory.grad)
        self.assertIsNone(teacher.grad)
        self.assertGreater(model.scorer.future_predictor.realized_head.weight.grad.abs().sum().item(),0)

    def test_clover_methods_match_released_ast(self):
        root = Path(__file__).resolve().parents[3]
        record = json.loads((root/'navsim_v2/navsim/agents/drive_jepa_perception_based/robo_flow/vendor/provenance.json').read_text())['CLOVER']['extracted_methods']
        code = (root/record['file']).read_text()
        self.assertEqual(hashlib.sha256(code.encode()).hexdigest(), record['sha256'])
        actual = {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(code)) if isinstance(n,ast.FunctionDef)}
        for source in record['source_files']:
            path = Path('/workspace/references/CLOVER')/source['file']
            if not path.exists(): continue
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),source['source_sha256'])
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.FunctionDef) and node.name in source['methods']:
                    self.assertEqual(actual[node.name],ast.dump(node,include_attributes=False))


if __name__ == '__main__': unittest.main()

import csv
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from pytorch_lightning.callbacks import Callback
from ..drive_jepa_agent import DriveJEPAAgent
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import MetricCacheLoader
from .model import RoboFlowModel
from .targets import RoboFlowTargetBuilder
from .distillation import ConservativeClover, balanced_score_losses
from .flow import METRICS
from ..score_module.compute_navsim_score import load_scores_index


class LazyMetricPaths(dict):
    def __init__(self, root):
        super().__init__()
        self.root, self.raw_paths = Path(root), {}
        for path in sorted((self.root/'metadata').glob('*.csv')):
            with path.open() as f:
                rows=csv.reader(f); next(rows)
                for row in rows:
                    if row and row[0].strip(): self.raw_paths[Path(row[0]).parent.name]=row[0]
        if not self.raw_paths: raise FileNotFoundError(self.root/'metadata')

    def __missing__(self, token):
        path=MetricCacheLoader._resolve_cache_path(self.root,self.raw_paths[token])
        if not path.is_file(): raise FileNotFoundError(path)
        self[token]=path
        return path


class DistillationEpoch(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        pl_module.agent._pad_model.training_epoch.fill_(trainer.current_epoch)


class RoboFlowAgent(DriveJEPAAgent):
    def __init__(self, config, lr, checkpoint_path=""):
        AbstractAgent.__init__(self, config.trajectory_sampling)
        self._config, self._lr, self._checkpoint_path = config, lr, checkpoint_path
        self._pad_model = RoboFlowModel(config)
        self.clover = ConservativeClover(config)
        self.anchors = np.load('./data/8192.npy', allow_pickle=False)[:,4::5].copy()
        self.bce_logit_loss=nn.BCEWithLogitsLoss()
        if not checkpoint_path:
            self.persistent_pool=ProcessPoolExecutor(max_workers=16)
            self.train_metric_cache_paths=self.test_metric_cache_paths=LazyMetricPaths(
                Path(os.environ['NAVSIM_EXP_ROOT'])/'Drive-JEPA-cache/train_metric_cache_v2_pruned')
        print('[RoboFlow] parameters',sum(p.numel() for p in self.parameters()),
              'trainable',sum(p.numel() for p in self.parameters() if p.requires_grad),flush=True)

    def name(self):
        return 'drive_jepa_perception_based_robo_flow_agent'

    def get_target_builders(self):
        return [RoboFlowTargetBuilder(self._config)]

    def get_optimizers(self):
        encoder, fresh = [], []
        for name, parameter in self._pad_model.named_parameters():
            if parameter.requires_grad:
                (encoder if '_backbone.img_backbone' in name else fresh).append(parameter)
        # Only the encoder is pretrained. The new predictor needs the fresh
        # module rate, unlike the baseline checkpoint-loaded predictor.
        return torch.optim.Adam([{'params': encoder, 'lr': self._lr * 0.1},
                                 {'params': fresh, 'lr': self._lr}], lr=self._lr)

    def get_sensor_config(self):
        sensors=super().get_sensor_config()
        sensors.cam_f0=[2,3] if self._checkpoint_path else [2,3,4,5]
        return sensors

    def initialize(self):
        payload=torch.load(self._checkpoint_path,map_location='cpu',mmap=True,weights_only=False)
        state={k.removeprefix('agent.'):v for k,v in payload['state_dict'].items()}
        if int(state.get('_pad_model.robo_flow_format_version',-1))!=2:
            raise ValueError('Expected complete RoboFlow checkpoint')
        self.load_state_dict(state,strict=True)

    def validate_training_tokens(self,tokens):
        missing=set(tokens)-set(self.train_metric_cache_paths.raw_paths)
        if missing: raise ValueError(f'Missing native metric cache: {len(missing)} tokens')
        print(f'[RoboFlow] native metric cache coverage {len(tokens)}/{len(tokens)}',flush=True)

    def get_training_callbacks(self):
        return [DistillationEpoch()]

    @torch.no_grad()
    def update_target_encoder_ema(self):
        super().update_target_encoder_ema()
        self._pad_model.update_distillation_teacher()

    def trajectory_losses(self, proposals, target):
        total = target.new_zeros(())
        for paths in proposals:
            imitation = (paths-target[:, None]).abs().sum(-1).mean(-1).amin(1).mean()
            total = (self._config.prev_weight*total + imitation
                     + self._config.inter_weight*self.diversity_loss(paths))
        return total

    def sample_bank(self, tokens, reference):
        epoch = int(self._pad_model.training_epoch)
        indices = []
        for token in tokens:
            seed = int.from_bytes(hashlib.sha256(f'{token}:{epoch}'.encode()).digest()[:4], 'little')
            rng = np.random.default_rng(seed)
            # Existing scene-specific expert IDs are a proposal prior only.
            # Re-simulate ALL sampled 8-pose paths; cached scores are never labels.
            positives = np.unique(load_scores_index(self.train_metric_cache_paths[token]))
            positives = positives[(positives >= 0) & (positives < len(self.anchors))]
            count = self._config.reward_flow_anchor_count
            good = rng.choice(positives, min(count//2, len(positives)), replace=False)
            remaining = np.setdiff1d(np.arange(len(self.anchors)), good, assume_unique=True)
            random = rng.choice(remaining, count-len(good), replace=False)
            indices.append(np.concatenate((good, random)).astype(np.int64))
        return torch.as_tensor(self.anchors[np.stack(indices)], device=reference.device, dtype=reference.dtype)

    def compute_loss(self, features, targets, prediction):
        config, model = self._config, self._pad_model
        paths = prediction['proposals']
        count = paths.shape[1]
        bank = self.sample_bank(targets['token'], paths)
        # The evaluator sees exact deployed poses plus bank poses and logged GT.
        pool = torch.cat((paths, bank, targets['trajectory'][:, None].to(paths)), 1)
        _, _, labels, states, valid, areas, _ = self.compute_score(targets, pool, test=False)
        _, _, ce, l1, area = self.score_loss(
            prediction['pred_logit'], prediction['pred_agents_states'], prediction['pred_area_logit'],
            labels[:, :count], states[:, :count], valid[:, :count], areas[:, :count])
        sub, final, per_metric = balanced_score_losses(prediction['pred_logit'], labels[:, :count])
        memory, ego = prediction['outcome_context']
        bank_logits, _ = model.scorer.score_candidates(bank, memory, ego)
        bank_sub, bank_final, _ = balanced_score_losses(bank_logits, labels[:, count:-1])
        trajectory = self.trajectory_losses(prediction['proposal_list'], targets['trajectory'])

        # One EMA encoder invocation supplies both upstream and factual outcome targets.
        teacher_features = model.encode_future_targets(features, targets)
        losses = model.world_losses(features, targets, prediction, teacher=teacher_features)
        realized = model.realized_future_loss(targets, prediction, teacher_features)
        candidate_pool, candidate_labels = pool[:, :-1], labels[:, :-1]
        experts, _, expert_mask = self.clover.select(candidate_pool, candidate_labels)
        coverage = self.clover.coverage(prediction['proposal_list'], experts, expert_mask, config.prev_weight)

        factor = model.distillation_factor
        guided_paths, guided_labels, guided_mask = experts, labels[:, :8], torch.zeros_like(expert_mask)
        guidance = paths.new_zeros(())
        stability = paths.new_zeros(())
        if factor > 0:
            with torch.no_grad():
                teacher_scorer = model.distill_teacher['scorer']
                # Match each candidate set's attention context; never mix GT queries.
                generated_logits, _ = teacher_scorer.score_candidates(paths, memory.detach(), ego.detach())
                sampled_logits, _ = teacher_scorer.score_candidates(bank, memory.detach(), ego.detach())
                teacher_logits = torch.cat((generated_logits, sampled_logits), 1)
                guided_paths, guided_labels, guided_mask = self.clover.select(
                    candidate_pool, candidate_labels, teacher_logits)
                reference = model.teacher_reference(features, prediction)
            guidance = self.clover.coverage(prediction['proposal_list'], guided_paths, guided_mask, config.prev_weight)
            stability = self.clover.stability(prediction['native_proposals'], reference)

        total = (config.trajectory_weight*trajectory + config.sub_score_weight*sub
                 + config.final_score_weight*final
                 + config.bank_score_weight*(config.sub_score_weight*bank_sub + config.final_score_weight*bank_final)
                 + config.pred_ce_weight*ce + config.pred_l1_weight*l1 + config.pred_area_weight*area
                 + config.pred_aux_weight*losses['pred_aux_loss']
                 + config.rollout_state_weight*losses['rollout_state_loss']
                 + config.rollout_command_weight*losses['rollout_command_loss']
                 + config.outcome_visual_weight*realized + config.coverage_weight*coverage
                 + factor*(config.distill_weight*guidance + config.distill_stability_weight*stability))
        if config.reward_flow_enabled:
            fm_paths, fm_labels = self.clover.flow_targets(
                pool, labels, guided_paths, guided_labels, guided_mask, deployed=count)
            fm = model.reward_flow.training_loss(*prediction['flow_context'], fm_paths, fm_labels)
            losses['reward_flow_loss'] = fm
            total = total + config.reward_flow_weight*fm
        final_labels = labels[:, :count, -1]
        selected = prediction['pdm_score'].detach().argmax(-1)
        score = final_labels.gather(1, selected[:, None]).mean()
        losses.update(loss=total, trajectory_loss=trajectory, sub_score_loss=sub, final_score_loss=final,
            bank_sub_score_loss=bank_sub, bank_final_score_loss=bank_final,
            pred_ce_loss=ce, pred_l1_loss=l1, pred_area_loss=area,
            outcome_visual_loss=realized, expert_coverage_loss=coverage,
            distillation_loss=guidance, distillation_stability_loss=stability,
            distillation_factor=paths.new_tensor(factor),
            verified_experts=expert_mask.float().sum(1).mean(),
            verified_teacher_experts=guided_mask.float().sum(1).mean(),
            bank_low_fraction=(labels[:, count:-1, -1] < 0.3).float().mean(),
            bank_high_fraction=(labels[:, count:-1, -1] >= 0.7).float().mean(),
            score=score, best_score=final_labels.amax(-1).mean(),
            candidate_selection_gap=final_labels.amax(-1).mean()-score,
            simulated_candidates=paths.new_tensor(pool.shape[1]))
        for name, value in zip(METRICS, per_metric):
            losses['metric_'+name+'_loss'] = value.detach()
        return losses

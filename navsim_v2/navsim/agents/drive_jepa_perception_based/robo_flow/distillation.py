"""Released CLOVER selection/coverage with evaluator-verified driving targets."""
import torch
from torch.nn import functional as F
from .vendor.clover.methods import ReleasedCloverMethods


def balanced_score_losses(logits, labels):
    """Give populated low/medium/high outcome bins equal mass within each scene."""
    if logits.shape != labels.shape or logits.shape[-1] != 9:
        raise ValueError('Expected nine matched NAVSIM-v2 scores for every candidate')
    values = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction='none')
    bins = torch.bucketize(labels[..., -1].contiguous(), labels.new_tensor([0.3, 0.7]))
    populations = F.one_hot(bins, 3).sum(1)
    weight = populations.gather(1, bins).clamp_min(1).reciprocal().float()
    weight = weight / weight.sum(1, keepdim=True)
    per_metric = (values * weight[..., None]).sum(1).mean(0)
    return per_metric[:8].mean(), per_metric[8], per_metric


class ConservativeClover(ReleasedCloverMethods):
    def __init__(self, config):
        self.config = config
        self.pareto_set_max_size = 8
        self.pareto_min_size = 2
        self.teacher_reward_threshold = 0.4

    @torch.no_grad()
    def select(self, paths, labels, teacher_logits=None):
        """Only factual evaluator labels verify whether teacher-selected paths are usable.

        GT is not part of this pool. Input shape is the generated candidates plus
        separately-scored bank candidates, preventing GT query self-attention leakage.
        """
        probabilities = labels if teacher_logits is None else teacher_logits.float().sigmoid()
        eligible = (labels[..., :3] >= 0.99).all(-1) & (labels[..., -1] >= self.config.distill_min_score)
        if teacher_logits is not None:
            error = (probabilities[..., -1] - labels[..., -1]).abs()
            eligible &= error <= self.config.distill_max_score_error
        # CLOVER's original six-dimensional reward vector, in its published order.
        vector = probabilities[..., [0, 1, 4, 5, 7, 3]].clone()
        vector[~eligible] = -1
        experts, mask = self._build_teacher_pareto_set(paths.detach().float(), vector)
        # Recover exact source indices rather than assigning unrelated bank labels.
        distances = (experts[:, :, None] - paths.detach().float()[:, None]).abs().sum((-1, -2))
        ids = distances.argmin(-1)
        mask &= eligible.gather(1, ids)
        selected_labels = labels.gather(1, ids[..., None].expand(-1, -1, 9))
        if teacher_logits is not None:
            mean = (selected_labels[..., -1] * mask).sum(1) / mask.sum(1).clamp_min(1)
            reference = labels[..., -1].mean(1) + self.config.distill_enrichment_margin
            mask &= (mean >= reference)[:, None]
        return experts, selected_labels, mask

    def coverage(self, proposal_list, experts, mask, previous_weight):
        total = proposal_list[-1].new_zeros(())
        for paths in proposal_list:
            total = previous_weight * total + self.multi_expert_coverage_loss(paths, experts, mask)
        return total

    @staticmethod
    def stability(proposals, reference):
        # Same proposal-slot L1 stability used by CLOVER's released stage-2 loss.
        return torch.linalg.vector_norm(proposals - reference.detach(), ord=1, dim=-1).mean(-1).amin(1).mean()

    @staticmethod
    def flow_targets(pool, labels, expert_paths, expert_labels, mask, deployed=32):
        """Keep 17 FM targets: eight bank quantiles, logged GT, eight good proposals.

        Verified teacher selections replace the last eight slots when available;
        every slot retains the label computed on precisely that trajectory.
        """
        batch = len(pool)
        bi = torch.arange(batch, device=pool.device)[:, None]
        bank = labels[:, deployed:-1, -1].argsort(1)
        offsets = torch.linspace(0, bank.shape[1]-1, 8, device=pool.device).round().long()
        bank_ids = bank[:, offsets] + deployed
        best_ids = labels[:, :deployed, -1].topk(8, 1).indices
        best_paths, best_labels = pool[bi, best_ids], labels[bi, best_ids]
        best_paths = torch.where(mask[..., None, None], expert_paths.to(best_paths), best_paths)
        best_labels = torch.where(mask[..., None], expert_labels, best_labels)
        return (torch.cat((pool[bi, bank_ids], pool[:, -1:], best_paths), 1),
                torch.cat((labels[bi, bank_ids], labels[:, -1:], best_labels), 1))

"""Exact released CLOVER Pareto and multi-expert coverage methods."""

from typing import List, Tuple

import numpy as np

import torch


class ReleasedCloverMethods:

    @staticmethod
    def _pareto_indices(values: np.ndarray) -> List[int]:
        n = values.shape[0]
        dominated = np.zeros(n, dtype=bool)
        for i in range(n):
            if dominated[i]:
                continue
            vi = values[i]
            for j in range(n):
                if i == j:
                    continue
                vj = values[j]
                if np.all(vj >= vi) and np.any(vj > vi):
                    dominated[i] = True
                    break
        return [int(i) for i in np.where(~dominated)[0]]

    def _build_teacher_pareto_set(
        self,
        teacher_proposals: torch.Tensor,
        teacher_rewards: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        proposal_sets = []
        masks = []
        rewards_np = teacher_rewards.detach().cpu().numpy()
        proposals_np = teacher_proposals.detach().cpu().numpy()

        for batch_idx in range(teacher_proposals.shape[0]):
            rewards_b = rewards_np[batch_idx]
            proposals_b = proposals_np[batch_idx]
            pareto = self._pareto_indices(rewards_b)
            if len(pareto) < self.pareto_min_size:
                reward_sum = rewards_b.mean(axis=1)
                pareto = list(np.argsort(-reward_sum)[: self.pareto_min_size])

            reward_sum = rewards_b.mean(axis=1)
            pareto = [idx for idx in pareto if reward_sum[idx] >= self.teacher_reward_threshold] or pareto
            pareto = sorted(pareto, key=lambda idx: float(reward_sum[idx]), reverse=True)
            pareto = pareto[: self.pareto_set_max_size]

            mask = np.zeros(self.pareto_set_max_size, dtype=bool)
            padded = np.zeros((self.pareto_set_max_size, proposals_b.shape[1], proposals_b.shape[2]), dtype=np.float32)
            for out_idx, src_idx in enumerate(pareto):
                padded[out_idx] = proposals_b[src_idx]
                mask[out_idx] = True
            proposal_sets.append(torch.tensor(padded, dtype=torch.float32, device=teacher_proposals.device))
            masks.append(torch.tensor(mask, dtype=torch.bool, device=teacher_proposals.device))

        return torch.stack(proposal_sets, dim=0), torch.stack(masks, dim=0)

    def multi_expert_coverage_loss(self, proposals, pseudo_experts, pseudo_expert_mask):
        """
        Coverage loss: for each pseudo-expert, find the closest proposal.
        Encourages generator to dedicate proposals to cover each expert mode.

        Args:
            proposals: [B, N, 8, 3] - N trajectory proposals
            pseudo_experts: [B, K, 8, 3] - K pseudo-expert trajectories (padded)
            pseudo_expert_mask: [B, K] - True where expert is valid
        Returns:
            scalar loss
        """
        # [B, N, K, 8, 3]
        diff = proposals[:, :, None] - pseudo_experts[:, None, :, :]
        # [B, N, K] mean L1 over poses and state dims
        dist = torch.linalg.norm(diff, dim=-1, ord=1).mean(dim=-1)
        # [B, K] for each expert, find closest proposal
        per_expert_min = dist.amin(dim=1)
        # mask out invalid experts
        mask_f = pseudo_expert_mask.float()
        valid_count = mask_f.sum(dim=1).clamp(min=1.0)
        loss = (per_expert_min * mask_f).sum(dim=1) / valid_count
        return loss.mean()

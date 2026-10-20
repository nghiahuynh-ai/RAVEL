"""Positive, batch-relative quality weights for supervised flow matching."""

import math

import torch
import torch.distributed as dist
from torch import nn


class QualityWeighting(nn.Module):
    def __init__(self, w_min=0.2, alpha=1.0, gamma_init=0.5, eps=1e-6, sync_distributed=True):
        super().__init__()
        if not 0.0 < w_min < 1.0:
            raise ValueError("quality_weighting.w_min must be in (0, 1).")
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("quality_weighting.alpha must be finite and positive.")
        if not 0.0 < gamma_init < 1.0:
            raise ValueError("quality_weighting.gamma_init must be in (0, 1).")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("quality_weighting.eps must be finite and positive.")
        self.w_min = w_min
        self.alpha = alpha
        self.eps = eps
        self.sync_distributed = sync_distributed
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(gamma_init / (1.0 - gamma_init))))
        self.last_metrics = {}

    @property
    def gamma(self):
        # Sigmoid is mathematically open-bounded; keep that contract when extreme
        # logits would otherwise round to exactly zero or one in floating point.
        epsilon = torch.finfo(torch.float32).eps
        return self.gamma_logit.float().sigmoid().clamp(epsilon, 1.0 - epsilon)

    def _gather_scores(self, scores):
        """Gather constant metadata, keeping all gamma-dependent math local.

        This retains gradients through global reward moments without needing
        autograd collectives. Padding supports unequal per-rank batch sizes.
        """
        if not (self.sync_distributed and dist.is_available() and dist.is_initialized()):
            return scores, 0
        world_size = dist.get_world_size()
        if world_size == 1:
            return scores, 0
        size = torch.tensor([scores.shape[0]], device=scores.device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world_size)]
        dist.all_gather(sizes, size)
        sizes = [int(value.item()) for value in sizes]
        padded = scores.new_zeros((max(sizes), 2))
        padded[: scores.shape[0]] = scores
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded)
        offset = sum(sizes[: dist.get_rank()])
        return torch.cat([value[:length] for value, length in zip(gathered, sizes)]), offset

    def forward(self, wer, mos):
        wer = torch.as_tensor(wer, device=self.gamma_logit.device, dtype=torch.float32).detach()
        mos = torch.as_tensor(mos, device=self.gamma_logit.device, dtype=torch.float32).detach()
        if wer.ndim != 1 or wer.numel() == 0 or mos.shape != wer.shape:
            raise ValueError("WER and MOS must have the same nonempty shape (batch,).")
        if not torch.isfinite(wer).all() or not torch.isfinite(mos).all():
            raise ValueError("WER and MOS must contain only finite scores.")
        scores = torch.stack(((1.0 - wer).clamp(0.0, 1.0), ((mos - 1.0) / 4.0).clamp(0.0, 1.0)), dim=-1)
        scores, offset = self._gather_scores(scores)
        gamma = self.gamma
        rewards = gamma * scores[:, 0] + (1.0 - gamma) * scores[:, 1]
        # Subtract a common value first so a tied FP32 batch centers to exactly
        # zero instead of amplifying rounding error through the small epsilon.
        shifted = rewards - rewards[0]
        centered = shifted - shifted.mean()
        # Squaring before sqrt avoids undefined sqrt gradients for tied rewards.
        variance = centered.square().mean()
        advantages = centered / (variance + self.eps**2).sqrt()
        weights = self.w_min + (1.0 - self.w_min) * (self.alpha * advantages).sigmoid()
        local_weights = weights[offset : offset + wer.shape[0]]
        self.last_metrics = {
            "gamma": gamma.detach(),
            "reward_mean": rewards.mean().detach(),
            "reward_std": variance.detach().sqrt(),
            "weight_mean": weights.mean().detach(),
            "weight_min": weights.min().detach(),
            "weight_max": weights.max().detach(),
        }
        return local_weights

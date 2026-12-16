"""Training-only, reward-aware ranking for the two RW-Route velocity heads."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from momovoice.data.filelist import quality_scores_from_metadata
from momovoice.models.components.quality_weighting import quality_reward


@dataclass(frozen=True)
class RankingBatch:
    preference: torch.Tensor  # +1 for HL, -1 for LH, 0 otherwise
    margin: float
    strength: float

    def loss(self, errors, weights, coefficients):
        """Use the same unweighted per-item error contributions as the two FM losses."""
        intel, nat = errors
        if self.preference.shape != intel.shape:
            raise ValueError("Ranking requires one preference label per training item.")
        hl, lh = self.preference > 0, self.preference < 0
        preferred = torch.where(hl, intel, nat)
        other = torch.where(hl, nat, intel)
        # Include the competing head's coefficient so the combined derivative
        # w.r.t. its error remains nonnegative even for unequal head weights.
        other_weight = torch.where(hl, weights[:, 1] * coefficients[1], weights[:, 0] * coefficients[0])
        violation = (preferred - other) + self.margin * (preferred + other)
        conflict = hl | lh
        penalty = torch.where(conflict, violation.relu() * other_weight, 0.0).sum()
        extra = self.strength * penalty
        metrics = {
            "rank_loss": penalty.detach(),
            "rank_weighted_loss": extra.detach(),
            "rank_lambda": penalty.new_tensor(self.strength),
            "rank_hl_fraction": hl.float().mean(),
            "rank_lh_fraction": lh.float().mean(),
            "rank_violation_fraction": (conflict & (violation > 0)).float().mean(),
            "rank_zero_weight_fraction": (conflict & (other_weight == 0)).float().mean(),
        }
        return extra, metrics


class RewardRanking(nn.Module):
    """Compute fixed empirical-CDF preferences without sorting the current minibatch."""

    def __init__(
        self,
        method="bounded",
        preference="quantile",
        low_quantile=0.25,
        high_quantile=0.75,
        margin=0.001,
        lambda_rank=0.5,
        warmup_steps=10000,
        ramp_steps=20000,
    ):
        super().__init__()
        if method != "bounded" or preference != "quantile":
            raise ValueError("rw_route.ranking requires method=bounded and preference=quantile.")
        for name, value in (
            ("low_quantile", low_quantile),
            ("high_quantile", high_quantile),
            ("margin", margin),
            ("lambda_rank", lambda_rank),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"rw_route.ranking.{name} must be a finite number.")
        if not 0 <= low_quantile < high_quantile <= 1:
            raise ValueError("rw_route.ranking requires 0 <= low_quantile < high_quantile <= 1.")
        if not 0 < margin < 1:
            raise ValueError("rw_route.ranking.margin must be in (0, 1).")
        if not 0 <= lambda_rank <= 1:
            raise ValueError("rw_route.ranking.lambda_rank must be in [0, 1].")
        for name, value in (("warmup_steps", warmup_steps), ("ramp_steps", ramp_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"rw_route.ranking.{name} must be a nonnegative integer.")
        self.low_quantile = low_quantile
        self.high_quantile = high_quantile
        self.margin = margin
        self.lambda_rank = lambda_rank
        self.warmup_steps = warmup_steps
        self.ramp_steps = ramp_steps
        # Rows are the exclusive low and inclusive high cutoffs, columns are
        # intelligibility and naturalness. -1 is outside both reward ranges.
        self.register_buffer("cutoffs", torch.full((2, 2), -1.0))

    @property
    def calibrated(self):
        return bool(self.cutoffs[0, 0] >= 0)

    @staticmethod
    def _rewards(wer, mos, device, *, validate=False):
        wer = torch.as_tensor(wer, device=device, dtype=torch.float32)
        mos = torch.as_tensor(mos, device=device, dtype=torch.float32)
        if wer.ndim != 1 or not wer.numel() or wer.shape != mos.shape:
            raise ValueError("Ranking requires matching nonempty WER and MOS vectors.")
        # The training path has already validated raw scores in QualityWeighting.
        if validate and not (torch.isfinite(wer).all() and torch.isfinite(mos).all()):
            raise ValueError("Ranking calibration requires finite WER and MOS values.")
        return torch.stack((quality_reward("wer", wer), quality_reward("mos", mos)), dim=1)

    @torch.no_grad()
    def fit(self, wer, mos):
        """Keep only four order statistics of the training corpus."""
        rewards = self._rewards(wer, mos, "cpu", validate=True)
        n = len(rewards)
        # F(r) = count(scores <= r) / n. Strict vs inclusive comparisons keep
        # ties intact, even when both order statistics are identical (e.g. WER=0).
        low = rewards.kthvalue(math.floor(n * self.low_quantile) + 1, dim=0).values
        high = rewards.kthvalue(math.ceil(n * self.high_quantile), dim=0).values
        self.cutoffs.copy_(torch.stack((low, high)))
        return self

    def fit_metadata(self, metadata):
        """Read just two floats per filelist row, without loading audio or embeddings."""

        def values():
            for number, row in enumerate(metadata, start=1):
                fields = row.strip().split("|") if isinstance(row, str) else row
                wer, mos = quality_scores_from_metadata(fields)
                if wer is None or mos is None or not math.isfinite(wer) or not math.isfinite(mos):
                    raise ValueError(f"Ranking requires finite WER and MOS in training metadata row {number}.")
                yield wer
                yield mos

        scores = np.fromiter(values(), dtype=np.float32).reshape(-1, 2)
        return self.fit(scores[:, 0], scores[:, 1])

    def strength_at(self, step):
        if step < self.warmup_steps:
            return 0.0
        if not self.ramp_steps:
            return self.lambda_rank
        return self.lambda_rank * min(1.0, (step - self.warmup_steps) / self.ramp_steps)

    @torch.no_grad()
    def forward(self, wer, mos, step):
        if not self.calibrated:
            raise RuntimeError("Reward ranking is not calibrated. Fit the training metadata before training.")
        rewards = self._rewards(wer, mos, self.cutoffs.device)
        low = rewards < self.cutoffs[0]
        high = rewards >= self.cutoffs[1]
        hl = high[:, 0] & low[:, 1]
        lh = low[:, 0] & high[:, 1]
        return RankingBatch(hl.long() - lh.long(), self.margin, self.strength_at(step))

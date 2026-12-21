"""PAWM and EAWM weights for Pre-R, Pre-W, and RW-Route training."""

import math

import torch
import torch.distributed as dist
from torch import nn

from momovoice.models.components.reward_experts import RewardExperts


class QualityWeighting(nn.Module):
    def __init__(
        self,
        w_min=0.2,
        beta=None,
        wer_weight=None,
        mos_weight=None,
        eps=1e-6,
        sync_distributed=True,
        method="pawm",
        use_reward_factor=True,
        exponential_input="advantage",
        *,
        alpha=None,
        separate_rewards=False,
        reward_experts=None,
        aggregation=None,
    ):
        super().__init__()
        # Keep old checkpoint/config keywords and positional calls compatible.
        # None distinguishes an omitted beta from an explicitly supplied value.
        if alpha is not None:
            if beta is not None and beta != alpha:
                raise ValueError("quality_weighting.beta and legacy alpha must agree when both are provided.")
            beta = alpha
        if beta is None:
            beta = 1.0
        if method not in ("pawm", "eawm"):
            raise ValueError("quality_weighting.method must be 'pawm' or 'eawm'.")
        if not isinstance(use_reward_factor, bool):
            raise ValueError("quality_weighting.use_reward_factor must be a boolean.")
        if not isinstance(sync_distributed, bool):
            raise ValueError("quality_weighting.sync_distributed must be a boolean.")
        if exponential_input not in ("advantage", "reward"):
            raise ValueError("quality_weighting.exponential_input must be 'advantage' or 'reward'.")
        if not isinstance(separate_rewards, bool):
            raise ValueError("separate_rewards must be a boolean.")
        if aggregation not in (None, "pre-r", "pre-w"):
            raise ValueError("quality_weighting.aggregation must be 'pre-r', 'pre-w', or null.")
        if separate_rewards and aggregation is not None:
            raise ValueError("Pre-aggregation trains a single field and requires rw_route.enabled=false.")
        if aggregation == "pre-w" and method != "eawm":
            raise ValueError("Pre-W requires quality_weighting.method=eawm.")
        if separate_rewards and method != "eawm":
            raise ValueError("RW-Route requires quality_weighting.method=eawm.")
        if reward_experts is not None and not separate_rewards:
            raise ValueError("Reward expert selection requires separate_rewards=True.")
        self.reward_experts = RewardExperts.from_options(reward_experts)
        # Older single-field checkpoints aggregate rewards (Pre-R). RW-Route
        # applies coefficients to separate losses and has no pre-aggregation.
        self.aggregation = None if separate_rewards else (aggregation or "pre-r")
        default_wer, default_mos = (0.5, 0.5) if self.aggregation == "pre-w" else (0.4, 0.6)
        if wer_weight is None:
            wer_weight = 1.0 if separate_rewards else default_wer
        if mos_weight is None:
            mos_weight = 1.0 if separate_rewards else default_mos
        if not 0.0 < w_min < 1.0:
            raise ValueError("quality_weighting.w_min must be in (0, 1).")
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("quality_weighting.beta must be finite and positive.")
        if not all(math.isfinite(value) and value >= 0.0 for value in (wer_weight, mos_weight)):
            raise ValueError("quality_weighting.wer_weight and mos_weight must be finite and non-negative.")
        if not separate_rewards and not math.isclose(wer_weight + mos_weight, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Single-head quality_weighting.wer_weight and mos_weight must sum to 1.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("quality_weighting.eps must be finite and positive.")
        self.w_min = w_min
        self.beta = beta
        self.wer_weight = wer_weight
        self.mos_weight = mos_weight
        self.eps = eps
        self.sync_distributed = sync_distributed
        # Old checkpoint hyperparameters omit method; retain their PAWM behavior.
        self.method = method
        self.use_reward_factor = use_reward_factor
        self.exponential_input = exponential_input
        self.separate_rewards = separate_rewards
        # Follow model device moves without adding any optimizer or checkpoint state.
        self.register_buffer("_device", torch.empty(0), persistent=False)
        self.last_metrics = {}

    def _gather_scores(self, scores):
        """Gather metadata for global batch statistics, padding unequal batch sizes."""
        if not (self.sync_distributed and dist.is_available() and dist.is_initialized()):
            return scores, 0
        world_size = dist.get_world_size()
        if world_size == 1:
            return scores, 0
        size = torch.tensor([scores.shape[0]], device=scores.device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world_size)]
        dist.all_gather(sizes, size)
        sizes = [int(value.item()) for value in sizes]
        padded = scores.new_zeros((max(sizes), scores.shape[1]))
        padded[: scores.shape[0]] = scores
        gathered = [torch.empty_like(padded) for _ in sizes]
        dist.all_gather(gathered, padded)
        offset = sum(sizes[: dist.get_rank()])
        return torch.cat([value[:length] for value, length in zip(gathered, sizes)]), offset

    def _mix(self, values):
        return self.wer_weight * values[:, 0] + self.mos_weight * values[:, 1]

    def forward(self, wer=None, mos=None):
        names = self.reward_experts.names if self.separate_rewards else ("wer", "mos")
        label = " and ".join(name.upper() for name in names)
        supplied = {"wer": wer, "mos": mos}
        columns = []
        for name in names:
            if supplied[name] is None:
                raise ValueError(f"Quality-weighted training requires {label} for every sample.")
            score = torch.as_tensor(supplied[name], device=self._device.device, dtype=torch.float32).detach()
            if score.ndim != 1 or score.numel() == 0 or (columns and score.shape != columns[0].shape):
                raise ValueError(f"{label} must have the same nonempty shape (batch,).")
            if not torch.isfinite(score).all():
                raise ValueError(f"{label} must contain only finite scores.")
            reward = 1.0 - score if name == "wer" else (score - 1.0) / 4.0
            columns.append(reward.clamp(0.0, 1.0))
        scores = torch.stack(columns, dim=-1)
        batch_size = scores.shape[0]
        scores, offset = self._gather_scores(scores)
        # Pre-W and RW-Route share the same column-wise advantage calculation.
        rewards = self._mix(scores) if self.aggregation == "pre-r" else scores
        # Subtract a common value first so a tied FP32 batch centers to exactly
        # zero instead of amplifying rounding error through the small epsilon.
        shifted = rewards - rewards[0]
        centered = shifted - shifted.mean(dim=0)
        # Squaring before sqrt avoids undefined sqrt gradients for tied rewards.
        variance = centered.square().mean(dim=0)
        advantages = centered / (variance + self.eps**2).sqrt()
        if self.method == "pawm":
            weights = self.w_min + (1.0 - self.w_min) * (self.beta * advantages).sigmoid()
        else:
            # Select f(r) and the exponential input independently. Log-space
            # evaluation preserves the raw scale without clipping/normalization.
            base_weights = rewards if self.use_reward_factor else torch.ones_like(rewards)
            exponential_values = advantages if self.exponential_input == "advantage" else rewards
            log_weights = torch.where(
                base_weights > 0.0, base_weights.log() + self.beta * exponential_values, -torch.inf
            )
            weights = log_weights.exp()
            # Preserve f(r) exactly when the selected exponent input is zero.
            # Tied rewards are neutral only in advantage mode, not reward mode.
            weights = torch.where(exponential_values == 0.0, base_weights, weights)
            if not torch.isfinite(weights).all():
                raise FloatingPointError(
                    "EAWM produced non-finite weights in float32. Reduce quality_weighting.beta. "
                    "Weights are not clipped or normalized because that changes the requested objective."
                )
        self.last_metrics = {
            f"{name}_weight": rewards.new_tensor(getattr(self, f"{name}_weight")) for name in names
        }
        if self.aggregation == "pre-r":
            self.last_metrics.update(self._reward_metrics(rewards, weights, variance))
        else:
            for index, name in enumerate(self.reward_experts.metrics):
                metrics = self._reward_metrics(rewards[:, index], weights[:, index], variance[index])
                self.last_metrics.update({f"{name}/{key}": value for key, value in metrics.items()})
        if self.aggregation == "pre-w":
            # The masked FM denominator is independent of both weights. Mixing
            # here gives the weighted sum of losses on one common prediction.
            weights = self._mix(weights)
            self.last_metrics.update(self._weight_metrics(weights))
        return weights[offset : offset + batch_size]

    def _reward_metrics(self, rewards, weights, variance):
        return {
            "reward_mean": rewards.mean().detach(),
            "reward_std": variance.detach().sqrt(),
            **self._weight_metrics(weights),
        }

    def _weight_metrics(self, weights):
        # Rescale only this diagnostic to avoid an overflowing FP32 sum. The
        # floor also handles all-zero/subnormal weights; loss weights stay raw.
        if self.method == "pawm":
            weight_mean = weights.mean()
        else:
            mean_scale = weights.max().clamp_min(torch.finfo(weights.dtype).tiny)
            weight_mean = (weights / mean_scale).mean() * mean_scale
        return {
            "weight_mean": weight_mean.detach(),
            "weight_min": weights.min().detach(),
            "weight_max": weights.max().detach(),
        }

"""Training-only corruption of the generator's frame-aligned phoneme features."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class PhonemeConditionMasking(nn.Module):
    """Replace complete feature vectors while preserving the acoustic frame grid.

    ``ratio`` counts valid frames in each selected item, rounded down. ``probability``
    selects items independently, leaving the rest clean. Partial masking never
    removes every valid frame. Disabled instances have no parameters and consume no
    randomness, so checkpoints predating this module retain their original behavior.
    """

    def __init__(self, channels, enabled=True, ratio=0.2, probability=0.8, mode="boundary", span_frames=4):
        super().__init__()
        if not isinstance(enabled, bool):
            raise ValueError("phoneme_masking.enabled must be a boolean.")
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 1:
            raise ValueError("phoneme_masking channels must be a positive integer.")
        for name, value, upper_inclusive in (("ratio", ratio, False), ("probability", probability, True)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (value > 1 if upper_inclusive else value >= 1)
            ):
                interval = "[0, 1]" if upper_inclusive else "[0, 1)"
                raise ValueError(f"phoneme_masking.{name} must be in {interval}.")
        if mode not in ("frame", "span", "boundary"):
            raise ValueError("phoneme_masking.mode must be 'frame', 'span', or 'boundary'.")
        if not isinstance(span_frames, int) or isinstance(span_frames, bool) or span_frames < 2:
            raise ValueError("phoneme_masking.span_frames must be an integer >= 2.")
        self.channels = channels
        self.enabled = enabled and ratio > 0 and probability > 0
        self.ratio = ratio
        self.probability = probability
        self.mode = mode
        self.span_frames = span_frames
        self.mask_vector = nn.Parameter(torch.zeros(channels)) if self.enabled else None

    @torch.no_grad()
    def _sample_mask(self, valid, alignment):
        """Rank randomly scored frames/spans, then enforce the per-item frame budget.

        Max pooling spreads each random anchor's priority over a short span. Frames
        sharing an anchor are selected together; the final span may be truncated to
        meet the budget, and neighboring spans can merge. Boundary anchors receive
        higher priority, with ordinary spans filling any remaining budget. This also
        handles crops containing no transitions without a rejection-sampling loop.
        """
        batch, length = valid.shape
        positions = torch.arange(length, device=valid.device).expand(batch, -1)
        scores = torch.rand(batch, length, device=valid.device)
        if self.mode == "boundary":
            if alignment is None or alignment.ndim != 3 or alignment.shape[0] != batch or alignment.shape[-1] != length:
                raise ValueError("Boundary masking requires alignment with shape (batch, phonemes, frames).")
            phone_ids = alignment.argmax(dim=1)
            boundaries = torch.zeros_like(valid)
            boundaries[:, 1:] = (phone_ids[:, 1:] != phone_ids[:, :-1]) & valid[:, 1:] & valid[:, :-1]
            scores = scores + boundaries.to(scores.dtype)
        scores = scores.masked_fill(~valid, -torch.inf)
        if self.mode != "frame":
            # A transition at b lies between frames b-1 and b. For width four,
            # its anchor covers b-2, b-1, b, b+1, on both sides of the boundary.
            right = self.span_frames // 2
            left = self.span_frames - 1 - right
            scores, anchors = F.max_pool1d(
                F.pad(scores.unsqueeze(1), (left, right), value=-torch.inf),
                self.span_frames,
                stride=1,
                return_indices=True,
            )
            scores = scores.squeeze(1)
            # Break equal-priority ties from the center outward, so a truncated
            # boundary span with a budget of two still covers both adjacent phones.
            distances = (2 * positions - (2 * (anchors.squeeze(1) - left) - 1)).abs()
            local_order = distances.argsort(dim=1, stable=True)
        else:
            local_order = positions
        scores = scores.masked_fill(~valid, -torch.inf)
        priority_order = scores.gather(1, local_order).argsort(dim=1, descending=True, stable=True)
        order = local_order.gather(1, priority_order)
        ranks = torch.empty_like(order).scatter_(1, order, positions)
        lengths = valid.sum(dim=1)
        budgets = torch.floor(lengths * self.ratio).long()
        # Guard against floating-point rounding at ratios very close to one.
        budgets = torch.minimum(budgets, (lengths - 1).clamp_min(0))
        if self.probability < 1:
            budgets = budgets * (torch.rand(batch, device=valid.device) < self.probability)
        return (ranks < budgets[:, None]) & valid

    def forward(self, condition, frame_mask, alignment=None):
        """Corrupt only training inputs; targets and acoustic loss masks stay intact."""
        if not self.training or not self.enabled:
            return condition
        if condition.ndim != 3 or condition.shape[1] != self.channels:
            raise ValueError(f"Expected phoneme condition with shape (batch, {self.channels}, frames).")
        if frame_mask.shape != (condition.shape[0], 1, condition.shape[-1]):
            raise ValueError("Phoneme condition and frame mask must share the batch size and frame length.")
        if condition.shape[-1] == 0:
            return condition
        valid = frame_mask[:, 0].bool()
        selected = self._sample_mask(valid, alignment)
        replacement = self.mask_vector.to(dtype=condition.dtype)[None, :, None]
        corrupted = torch.where(selected[:, None], replacement, condition)
        return corrupted * valid[:, None].to(condition.dtype)

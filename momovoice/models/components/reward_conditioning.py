"""Fixed, independent quantile bins for WER and MOS reward conditioning."""

import math
import random
from collections.abc import Sequence
from numbers import Integral

import torch
from torch import nn


def validate_reward_bins(bins, num_bins, batch_size, device):
    """Validate a shared WER/MOS bin pair or a pair per sample."""
    if bins is None:
        raise ValueError("Reward conditioning requires WER/MOS bins.")

    def contains_boolean(value):
        if isinstance(value, bool):
            return True
        return (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and any(contains_boolean(item) for item in value)
        )

    if contains_boolean(bins):
        raise ValueError("Reward bins must contain integer indices, not booleans.")
    try:
        bins = torch.as_tensor(bins).detach()
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("Reward bins must be integer pairs with shape (2,) or (batch, 2).") from error
    if bins.dtype == torch.bool or bins.is_floating_point() or bins.is_complex():
        raise ValueError("Reward bins must contain integer indices.")
    bins = bins.to(dtype=torch.long)
    if bins.shape == (2,):
        bins = bins.unsqueeze(0).expand(batch_size, -1)
    if bins.shape != (batch_size, 2):
        raise ValueError(f"Reward bins must have shape (2,) or ({batch_size}, 2), got {tuple(bins.shape)}.")
    if (bins < 0).any() or (bins >= num_bins).any():
        raise ValueError(f"Reward bins must be in [0, {num_bins - 1}].")
    return bins.to(device=device, dtype=torch.long)


class RewardConditioning(nn.Module):
    """Encode raw metadata scores as two ordered categorical conditions.

    Calibration uses the empirical quantiles of ``(-WER, MOS)`` independently.
    Thus larger bin indices always indicate better quality, including WER values
    above one. Boundaries are fitted explicitly, never from a training batch, and
    saved with the model. Repeated scores can collapse quantile boundaries, so
    tied data cannot in general produce equally populated bins. A score equal to
    a boundary is consistently assigned to its right (higher) bin.
    """

    def __init__(self, num_bins=64, bin_edges=None):
        super().__init__()
        if isinstance(num_bins, bool) or not isinstance(num_bins, Integral) or num_bins < 2:
            raise ValueError("reward_conditioning.num_bins must be an integer of at least 2.")
        self.num_bins = int(num_bins)
        edges = torch.zeros((2, self.num_bins - 1), dtype=torch.float32)
        if bin_edges is not None:
            edges = torch.as_tensor(bin_edges, dtype=torch.float32).detach().clone()
            if edges.shape != (2, self.num_bins - 1):
                raise ValueError("reward_conditioning.bin_edges must have shape (2, num_bins - 1).")
            if not torch.isfinite(edges).all() or (edges[:, 1:] < edges[:, :-1]).any():
                raise ValueError("reward_conditioning.bin_edges must be finite and nondecreasing in each row.")
        self.register_buffer("bin_edges", edges)
        self.register_buffer("calibrated", torch.tensor(bin_edges is not None, dtype=torch.bool))

    @staticmethod
    def _score_vectors(wer, mos):
        if wer is None or mos is None:
            raise ValueError("Reward conditioning requires both raw WER and MOS scores.")
        try:
            wer = torch.as_tensor(wer).detach()
            mos = torch.as_tensor(mos).detach()
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError("WER and MOS must be numeric score vectors.") from error
        if wer.ndim != 1 or wer.numel() == 0 or mos.shape != wer.shape:
            raise ValueError("WER and MOS must have the same nonempty shape (batch,).")
        if wer.is_complex() or mos.is_complex():
            raise ValueError("WER and MOS must contain only finite real scores.")
        # Match the float32 metadata produced by the datamodule, including ties,
        # and support devices such as MPS that cannot store float64 tensors.
        wer = wer.to(dtype=torch.float32)
        mos = mos.to(device=wer.device, dtype=torch.float32)
        if not torch.isfinite(wer).all() or not torch.isfinite(mos).all():
            raise ValueError("WER and MOS must contain only finite real scores.")
        return wer, mos

    @torch.no_grad()
    def fit(self, wer, mos):
        """Fit fixed per-reward empirical quantiles from representative scores."""
        wer, mos = self._score_vectors(wer, mos)
        # Calibration is infrequent; CPU quantiles also work when the model has
        # already moved to a device without float64/quantile support.
        rewards = torch.stack((-wer.cpu(), mos.cpu()), dim=1).double()
        probabilities = torch.arange(1, self.num_bins, dtype=torch.float64) / self.num_bins
        edges = torch.quantile(rewards, probabilities, dim=0).transpose(0, 1)
        self.bin_edges.copy_(edges.to(device=self.bin_edges.device, dtype=self.bin_edges.dtype))
        self.calibrated.fill_(True)
        return self

    @torch.no_grad()
    def fit_metadata(self, metadata, max_samples=100000, seed=0):
        """Calibrate from scored filelist rows without loading audio or vectors.

        Rows may be pipe-delimited strings or sequences of filelist fields. Every
        row must include both scores; legacy four-column rows are rejected. A
        seeded reservoir samples the full iterable uniformly using bounded memory
        rather than taking a potentially quality-sorted prefix. All rows are
        validated, including rows not retained in the reservoir.
        """
        if isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples < 1:
            raise ValueError("reward_conditioning calibration max_samples must be a positive integer.")
        if isinstance(metadata, (str, bytes)):
            raise ValueError("metadata must be an iterable of filelist rows, not a file path or one row.")
        rng = random.Random(seed)
        sample = []
        for row_number, row in enumerate(metadata, start=1):
            if isinstance(row, str):
                fields = [field.strip() for field in row.strip().split("|")]
            else:
                try:
                    fields = list(row)
                except TypeError as error:
                    raise ValueError(
                        f"Invalid calibration metadata at row {row_number}: expected filelist fields."
                    ) from error
            if len(fields) == 4:
                raise ValueError(
                    f"Missing WER/MOS scores in calibration metadata at row {row_number}; "
                    "six columns ending in |wer|mos are required."
                )
            if len(fields) != 6 or any(field is None or str(field).strip() == "" for field in fields):
                raise ValueError(
                    f"Invalid calibration metadata at row {row_number}; "
                    "expected audio|speaker.npy|style.npy|text|wer|mos."
                )
            scores = []
            for name, raw_score in zip(("WER", "MOS"), fields[4:]):
                try:
                    score = float(raw_score)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"Invalid {name} score in calibration metadata at row {row_number}.") from error
                if not math.isfinite(score):
                    raise ValueError(
                        f"Invalid {name} score in calibration metadata at row {row_number}: must be finite."
                    )
                scores.append(score)
            if len(sample) < max_samples:
                sample.append(scores)
            else:
                index = rng.randrange(row_number)
                if index < max_samples:
                    sample[index] = scores
        if not sample:
            raise ValueError("Cannot calibrate reward conditioning from empty metadata.")
        scores = torch.tensor(sample, dtype=torch.float64)
        return self.fit(scores[:, 0], scores[:, 1])

    @torch.no_grad()
    def forward(self, wer, mos):
        if not bool(self.calibrated):
            raise RuntimeError(
                "Reward conditioning is not calibrated. Fit training metadata or load calibrated bin_edges."
            )
        wer, mos = self._score_vectors(wer, mos)
        edges = self.bin_edges.to(device=wer.device, dtype=torch.float32)
        return torch.stack(
            (
                torch.bucketize(-wer, edges[0].contiguous(), right=True),
                torch.bucketize(mos, edges[1].contiguous(), right=True),
            ),
            dim=1,
        )

    def validate_bins(self, bins, batch_size, device):
        """Validate explicitly requested inference bins and move them to device."""
        return validate_reward_bins(bins, self.num_bins, batch_size, device)

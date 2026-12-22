"""Stratify global training batches by corpus-level WER and MOS rewards."""

import logging
import math

import numpy as np
from torch.utils.data import DistributedSampler

from momovoice.data.filelist import quality_scores_from_metadata


def _reward_groups(metadata):
    def scores():
        for index, row in enumerate(metadata):
            wer, mos = quality_scores_from_metadata(row)
            if wer is None or mos is None or not math.isfinite(wer) or not math.isfinite(mos):
                raise ValueError(f"Reward stratification requires finite WER and MOS at dataset index {index}.")
            yield wer
            yield mos

    # Keep only the two float32 score columns while calibrating on large filelists.
    n = len(metadata)
    rewards = np.fromiter(scores(), dtype=np.float32, count=2 * n).reshape(n, 2)
    rewards[:, 0] = 1 - rewards[:, 0]
    rewards[:, 1] = (rewards[:, 1] - 1) / 4
    np.clip(rewards, 0, 1, out=rewards)

    # Empirical CDF <= 25% or >= 75%. Keep equal rewards (especially WER=0)
    # together, even when a large tie makes the two cutoffs identical.
    lo, hi = n // 4, math.ceil(0.75 * n) - 1
    cutoffs = np.partition(rewards, (lo, hi), axis=0)[[lo, hi]]
    low_i, low_n = (rewards < cutoffs[0]).T
    high_i, high_n = (rewards >= cutoffs[1]).T
    hh, hl, lh = high_i & high_n, high_i & low_n, low_i & high_n
    return tuple(np.flatnonzero(mask) for mask in (hh, hl, lh, ~(hh | hl | lh)))


class RewardStratifiedSampler(DistributedSampler):
    """Build the same seeded global batches on all ranks, then shard each batch."""

    def __init__(self, dataset, batch_size, seed, num_replicas=1, rank=0):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, seed=seed)
        if not len(dataset):
            raise ValueError("Reward stratification requires a nonempty training set.")
        self.batch_size = batch_size
        self.groups = _reward_groups(dataset.metadata)
        self.counts = self._counts(min(len(dataset), batch_size * num_replicas))
        if rank == 0:
            logging.getLogger(__name__).info(
                "Reward strata (HH, HL, LH, remaining) sizes %s, global batch counts %s",
                tuple(map(len, self.groups)),
                self.counts.tolist(),
            )

    def _counts(self, size):
        # Largest remainders, redistributing scarce groups' slots to avoid
        # repeating a recording within the same global batch.
        target = size * np.array([0.40, 0.25, 0.25, 0.10])
        capacity = np.array([len(group) for group in self.groups])
        if size == 2 and capacity[1] and capacity[2]:
            return np.array([0, 1, 1, 0])
        counts = np.minimum(target.astype(int), capacity)
        for _ in range(size - counts.sum()):
            counts[np.argmax(np.where(counts < capacity, target - counts, -np.inf))] += 1
        return counts

    def __iter__(self):
        if len(self.dataset) <= self.batch_size * self.num_replicas:
            yield from super().__iter__()
            return

        rng = np.random.default_rng(self.seed + self.epoch)
        pools = [rng.permutation(group) for group in self.groups]
        offsets = [0] * len(pools)
        for start in range(0, self.num_samples, self.batch_size):
            local_size = min(self.batch_size, self.num_samples - start)
            counts = self.counts if local_size == self.batch_size else self._counts(local_size * self.num_replicas)
            parts = []
            for i, (pool, count) in enumerate(zip(pools, counts)):
                if offsets[i] + count > len(pool):
                    rng.shuffle(pool)
                    offsets[i] = 0
                parts.append(pool[offsets[i] : offsets[i] + count])
                offsets[i] += count
            batch = np.concatenate(parts)
            rng.shuffle(batch)
            yield from batch[self.rank :: self.num_replicas].tolist()

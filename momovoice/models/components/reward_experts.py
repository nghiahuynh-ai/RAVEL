"""Enabled reward experts and their stable score/head ordering."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardExperts:
    wer: bool = True
    mos: bool = True

    def __post_init__(self):
        for name in ("wer", "mos"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"rw_route.experts.{name} must be a boolean.")
        if not (self.wer or self.mos):
            raise ValueError("RW-Route requires at least one enabled reward expert (WER or MOS).")

    @classmethod
    def from_options(cls, options=None):
        if isinstance(options, cls):
            return options
        if options is None:
            return cls()
        if not isinstance(options, Mapping):
            raise ValueError("rw_route.experts must be a mapping with wer/mos boolean switches.")
        unknown = set(options) - {"wer", "mos"}
        if unknown:
            raise ValueError(f"Unknown reward experts: {', '.join(sorted(unknown))}.")
        return cls(**options)

    @property
    def names(self):
        return tuple(name for name in ("wer", "mos") if getattr(self, name))

    @property
    def heads(self):
        return tuple({"wer": "intel", "mos": "nat"}[name] for name in self.names)

    @property
    def metrics(self):
        return tuple({"wer": "intelligibility", "mos": "quality"}[name] for name in self.names)

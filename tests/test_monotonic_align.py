import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.utils import monotonic_align


def test_torch_fallback_builds_a_valid_monotonic_path(monkeypatch):
    monkeypatch.setattr(monotonic_align, "maximum_path_c", None)
    value = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 1.0, 1.0]]])
    mask = torch.ones_like(value)

    path = monotonic_align.maximum_path(value, mask)

    assert path.shape == value.shape
    assert torch.equal(path.sum(dim=1), torch.ones(1, 4))
    assert torch.equal(path.sum(dim=(1, 2)), torch.tensor([4.0]))

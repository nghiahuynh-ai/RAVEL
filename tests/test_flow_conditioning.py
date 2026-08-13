import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.components.flow_matching import FlowMatchingGenerator


class _RecordingEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = None

    def forward(self, x, mask, t, spks=None, cond=None):
        self.condition = cond
        return torch.zeros_like(x)


def test_generator_starts_from_noise_and_forwards_aligned_condition():
    generator = FlowMatchingGenerator(
        in_channels=3,
        out_channel=3,
        condition_channels=4,
        cfm_params=SimpleNamespace(solver="euler"),
        generator_params={
            "model_dim": 8,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
            "ff_mult": 1,
            "dropout": 0.0,
        },
    )
    estimator = _RecordingEstimator()
    generator.estimator = estimator
    condition = torch.randn(2, 4, 5)
    mask = torch.ones(2, 1, 5)

    torch.manual_seed(123)
    expected_noise = torch.randn(2, 3, 5) * 0.7
    torch.manual_seed(123)
    sample = generator(condition, mask, n_timesteps=1, temperature=0.7)

    assert torch.allclose(sample, expected_noise)
    assert estimator.condition is condition

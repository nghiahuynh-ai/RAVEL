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
from momovoice.models.components.generator import Generator


class _RecordingEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = None
        self.speaker_vectors = None
        self.style_vectors = None

    def forward(self, x, mask, t, spk_vectors=None, style_vectors=None, cond=None):
        self.condition = cond
        self.speaker_vectors = spk_vectors
        self.style_vectors = style_vectors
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
        spk_emb_dim=2,
        style_emb_dim=3,
    )
    assert generator.estimator.input_proj.in_channels == 7
    estimator = _RecordingEstimator()
    generator.estimator = estimator
    condition = torch.randn(2, 4, 5)
    mask = torch.ones(2, 1, 5)
    speaker_vectors = torch.randn(2, 2)
    style_vectors = torch.randn(2, 3)

    torch.manual_seed(123)
    expected_noise = torch.randn(2, 3, 5) * 0.7
    torch.manual_seed(123)
    sample = generator(
        condition,
        mask,
        n_timesteps=1,
        temperature=0.7,
        spk_vectors=speaker_vectors,
        style_vectors=style_vectors,
    )

    assert torch.allclose(sample, expected_noise)
    assert estimator.condition is condition
    assert estimator.speaker_vectors is speaker_vectors
    assert estimator.style_vectors is style_vectors


class _RecordingBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = None

    def forward(self, x, t, mask=None):
        self.condition = t.detach().clone()
        return x


def test_generator_adds_projected_speaker_and_style_vectors_to_time_condition():
    generator = Generator(
        in_channels=7,
        out_channels=3,
        model_dim=8,
        num_layers=1,
        num_heads=2,
        head_dim=4,
        ff_mult=1,
        dropout=0.0,
        use_conv_pos_emb=False,
        spk_emb_dim=2,
        style_emb_dim=3,
    )
    recorder = _RecordingBlock()
    generator.transformer_blocks = torch.nn.ModuleList([recorder])
    x = torch.randn(2, 3, 5)
    cond = torch.randn(2, 4, 5)
    mask = torch.ones(2, 1, 5)
    timestep = torch.tensor([0.2, 0.8])
    speaker_vectors = torch.randn(2, 2)
    style_vectors = torch.randn(2, 3)

    expected_condition = (
        generator.time_embed(timestep)
        + generator.speaker_projection(speaker_vectors)
        + generator.style_projection(style_vectors)
    )
    generator(x, mask, timestep, spk_vectors=speaker_vectors, style_vectors=style_vectors, cond=cond)

    assert torch.allclose(recorder.condition, expected_condition)

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.components.flow_matching import CFMForcingGenerator, FlowMatchingGenerator
from momovoice.models.components.generator import ConvPositionEmbedding, Generator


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
            "use_conv_pos_emb": False,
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

    def forward(self, x, t, mask=None, causal=False):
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


class _CFMForcingRecordingEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.checkpoint_activations = False

    def forward(
        self,
        x,
        mask,
        t,
        spk_vectors=None,
        style_vectors=None,
        cond=None,
        causal=False,
    ):
        self.calls.append((t.detach().clone(), causal))
        return torch.zeros_like(x)


def _cfm_forcing_generator(chunk_size=2):
    return CFMForcingGenerator(
        in_channels=3,
        out_channel=3,
        condition_channels=4,
        cfm_params=SimpleNamespace(
            solver="euler",
            inference_mode="parallel",
            train_schedule="parallel",
            causal_training_probability=0.5,
            causal_chunk_size=chunk_size,
        ),
        generator_params={
            "model_dim": 8,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
            "ff_mult": 1,
            "dropout": 0.0,
            "use_conv_pos_emb": False,
        },
    )


def test_cfm_forcing_parallel_schedule_uses_uniform_time_rows():
    generator = _cfm_forcing_generator()
    estimator = _CFMForcingRecordingEstimator()
    generator.estimator = estimator
    cond = torch.randn(1, 4, 5)
    mask = torch.ones(1, 1, 5)

    output = generator(cond, mask, n_timesteps=2, generation_mode="parallel")

    assert output.shape == (1, 3, 5)
    assert len(estimator.calls) == 2
    first_t, first_causal = estimator.calls[0]
    second_t, second_causal = estimator.calls[1]
    assert not first_causal and not second_causal
    assert torch.allclose(first_t, torch.zeros_like(first_t))
    assert torch.allclose(second_t, torch.full_like(second_t, 0.5))


def test_cfm_forcing_causal_schedule_advances_chunks_left_to_right():
    generator = _cfm_forcing_generator(chunk_size=2)
    estimator = _CFMForcingRecordingEstimator()
    generator.estimator = estimator
    cond = torch.randn(1, 4, 5)
    mask = torch.ones(1, 1, 5)

    generator(cond, mask, n_timesteps=3, generation_mode="causal")

    assert len(estimator.calls) == 9  # 3 chunks × 3 CFM integration steps per chunk
    first_t, first_causal = estimator.calls[0]
    second_t, second_causal = estimator.calls[1]
    third_t, third_causal = estimator.calls[2]
    fourth_t, fourth_causal = estimator.calls[3]
    assert first_causal and second_causal
    assert third_causal and fourth_causal
    assert torch.allclose(first_t, torch.zeros_like(first_t))
    assert torch.allclose(second_t, torch.tensor([[1 / 3, 1 / 3, 0.0, 0.0, 0.0]]))
    assert torch.allclose(third_t, torch.tensor([[2 / 3, 2 / 3, 0.0, 0.0, 0.0]]))
    assert torch.allclose(fourth_t, torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]]))


def test_cfm_forcing_loss_is_finite_for_local_frame_times():
    generator = _cfm_forcing_generator()
    generator.estimator = _CFMForcingRecordingEstimator()
    x1 = torch.randn(2, 3, 4)
    cond = torch.randn(2, 4, 4)
    mask = torch.ones(2, 1, 4)

    loss, z = generator.compute_loss(x1, mask, cond)

    assert torch.isfinite(loss)
    assert z.shape == x1.shape


def test_cfm_forcing_loss_uses_the_standard_cfm_interpolation_and_velocity():
    generator = _cfm_forcing_generator()
    estimator = _CFMForcingRecordingEstimator()
    generator.estimator = estimator
    x1 = torch.randn(2, 3, 4)
    cond = torch.randn(2, 4, 4)
    mask = torch.ones(2, 1, 4)

    torch.manual_seed(123)
    times, _ = generator._sample_training_schedule(2, 4, x1.device, x1.dtype)
    noise = torch.randn_like(x1)
    expected_xt = times.unsqueeze(1) * x1 + (1.0 - times.unsqueeze(1)) * noise
    expected_loss = (x1 - noise).pow(2).sum() / (mask.sum() * x1.shape[1])

    torch.manual_seed(123)
    loss, xt = generator.compute_loss(x1, mask, cond)

    assert torch.allclose(xt, expected_xt)
    assert torch.allclose(loss, expected_loss)
    assert torch.allclose(estimator.calls[-1][0], times)


def test_cfm_forcing_causal_training_samples_independent_frame_times():
    generator = _cfm_forcing_generator(chunk_size=4)

    torch.manual_seed(123)
    times = generator._sample_times(batch_size=1, length=4, device=torch.device("cpu"), dtype=torch.float32, causal=True)

    assert times.shape == (1, 4)
    assert not torch.allclose(times, times[:, :1].expand_as(times))


def test_causal_position_embedding_does_not_read_future_frames():
    position_embedding = ConvPositionEmbedding(dim=16, groups=16).eval()
    x = torch.randn(1, 6, 16)
    changed_future = x.clone()
    changed_future[:, 4:] = torch.randn_like(changed_future[:, 4:])

    original = position_embedding(x, causal=True)
    changed = position_embedding(changed_future, causal=True)

    assert torch.allclose(original[:, :4], changed[:, :4])

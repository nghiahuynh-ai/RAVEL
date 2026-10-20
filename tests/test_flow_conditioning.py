import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.components.flow_matching import (
    BASECFM,
    CFMForcingGenerator,
    FlowMatchingGenerator,
)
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

    def forward(self, x, t, mask=None, causal=False, attn_mask=None):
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


def _cfm_forcing_generator(chunk_size=2, **cfm_overrides):
    return CFMForcingGenerator(
        in_channels=3,
        out_channel=3,
        condition_channels=4,
        cfm_params=OmegaConf.merge(
            OmegaConf.load(PROJECT_ROOT / "configs/model/cfm/default.yaml"),
            {
                "inference_mode": "parallel",
                "train_schedule": "parallel",
                "streaming_chunk_duration": chunk_size / 10,
                "streaming_context_duration": 0.1,
                "streaming_lookahead_duration": 0.1,
            },
            cfm_overrides,
        ),
        sample_rate=10,
        hop_length=1,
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


def test_causal_position_embedding_does_not_read_future_frames():
    position_embedding = ConvPositionEmbedding(dim=16, groups=16).eval()
    x = torch.randn(1, 6, 16)
    changed_future = x.clone()
    changed_future[:, 4:] = torch.randn_like(changed_future[:, 4:])

    original = position_embedding(x, causal=True)
    changed = position_embedding(changed_future, causal=True)

    assert torch.allclose(original[:, :4], changed[:, :4])


class _WindowEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, mask, t, spk_vectors=None, style_vectors=None, cond=None, causal=False):
        self.calls.append({"x": x.clone(), "mask": mask.clone(), "t": t.clone(), "cond": cond.clone()})
        assert not causal  # Current frames must be able to read lookahead.
        assert not torch.is_grad_enabled()
        return cond[:, :3]


def test_streaming_freezes_only_emitted_context_and_revises_lookahead():
    generator = _cfm_forcing_generator()
    estimator = _WindowEstimator()
    generator.estimator = estimator
    cond = torch.arange(1, 6, dtype=torch.float32)[None, None].expand(1, 4, -1)
    mask = torch.ones(1, 1, 5)
    chunks = list(generator.stream(cond, mask, n_timesteps=3, temperature=0))

    assert [c.shape[-1] for c in chunks] == [2, 2, 1]
    torch.testing.assert_close(torch.cat(chunks, -1), cond[:, :3])
    assert len(estimator.calls) == 9
    for window, (left, right, prefix) in enumerate(((0, 3, 0), (1, 5, 1), (3, 5, 1))):
        for step, call in enumerate(estimator.calls[window * 3 : (window + 1) * 3]):
            torch.testing.assert_close(call["cond"], cond[:, :, left:right])
            torch.testing.assert_close(call["t"][:, prefix:], torch.full((1, right - left - prefix), step / 3))
            if prefix:
                torch.testing.assert_close(call["t"][:, :prefix], torch.ones(1, prefix))
                torch.testing.assert_close(call["x"][:, :, :prefix], cond[:, :3, left : left + prefix])
            if step == 0:
                # Fresh noise covers only frames not generated by a prior window.
                assert torch.count_nonzero(call["x"][:, :, prefix:]) == 0


@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
@pytest.mark.parametrize(
    "context,lookahead,length", [(0, 0, 7), (0, 1, 7), (1, 1, 7), (1, 3, 7), (1, 10, 7), (1, 3, 1), (1, 3, 5)]
)
def test_streaming_windows_preserve_past_and_regenerate_future_with_variable_lengths(
    scheduler, context, lookahead, length
):
    generator = _cfm_forcing_generator()
    generator.configure_streaming(context_duration=context / 10, lookahead_duration=lookahead / 10)
    generator.configure_sampling(scheduler=scheduler, power=2)

    class FrozenErrorEstimator(_WindowEstimator):
        def forward(self, x, mask, t, **kwargs):
            velocity = super().forward(x, mask, t, **kwargs)
            # A bad prediction for already committed frames cannot change them.
            return torch.where(t[:, None] == 1, float("nan"), velocity)

    generator.estimator = FrozenErrorEstimator()
    torch.manual_seed(72)
    cond = torch.randn(2, 4, length)
    mask = torch.ones(2, 1, length)
    mask[1, :, max(0, length - 2) :] = 0
    windows = list(generator.stream_windows(cond, mask, 3, temperature=0.67))
    assembled = torch.cat([window.output for window in windows], -1)
    assert assembled.shape == (2, 3, length)
    assert torch.isfinite(assembled).all()
    assert torch.count_nonzero(assembled * (1 - mask)) == 0
    for window in windows:
        left = window.start - window.prefix_length
        assert window.prefix_length == min(context, window.start)
        assert window.mel.shape[-1] <= context + 2 + lookahead
        torch.testing.assert_close(
            window.mel[:, :, : window.prefix_length], assembled[:, :, left : window.start], atol=0, rtol=0
        )
    if lookahead and length > 2:
        # A prediction made at the prior window's edge is revised, rather than
        # becoming an immutable part of the next current chunk.
        future = windows[0].mel[:, :, 2:]
        assert not torch.equal(future, assembled[:, :, 2 : 2 + future.shape[-1]])


@pytest.mark.parametrize("length", [1, 2, 3, 4, 7])
@pytest.mark.parametrize("overlap", [0, 0.1])
def test_streaming_handles_boundaries_and_zero_overlap(length, overlap):
    generator = _cfm_forcing_generator()
    generator.configure_streaming(context_duration=overlap, lookahead_duration=overlap)
    generator.estimator = _WindowEstimator()
    cond = torch.randn(2, 4, length)
    mask = torch.ones(2, 1, length)
    mask[1, :, length // 2 :] = 0
    output = generator(cond, mask, n_timesteps=2, temperature=0, generation_mode="streaming")
    torch.testing.assert_close(output, cond[:, :3] * mask)
    assert all(call["x"].shape[-1] <= 2 + round(overlap * 20) for call in generator.estimator.calls)


def test_stream_iterator_is_lazy_and_does_not_change_caller_grad_mode():
    generator = _cfm_forcing_generator()
    generator.estimator = _WindowEstimator()
    cond = torch.ones(1, 4, 10)
    iterator = generator.stream(cond, torch.ones(1, 1, 10), 2)
    assert not generator.estimator.calls
    next(iterator)
    assert len(generator.estimator.calls) == 2
    assert torch.is_grad_enabled()
    iterator.close()
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
def test_streaming_slices_all_guidance_branches(scheduler):
    from momovoice.models.components.conditioning import ConditionBranch

    generator = _cfm_forcing_generator()
    generator.configure_sampling(scheduler=scheduler, power=4)
    generator.estimator = _WindowEstimator()
    cond = torch.arange(1, 8, dtype=torch.float32)[None, None].expand(1, 4, -1)
    guidance = [ConditionBranch(2.0, cond), ConditionBranch(-1.0, cond * 0.5)]
    output = generator(cond, torch.ones(1, 1, 7), 2, temperature=0, generation_mode="streaming", guidance=guidance)
    torch.testing.assert_close(output, 1.5 * cond[:, :3])
    assert len(generator.estimator.calls) == 16


@pytest.mark.parametrize("window_size", [7, 16, 32, 64, 128, 256])
def test_streaming_training_uses_all_chunks_and_masks_padding(monkeypatch, window_size):
    window_sizes = [7, 16, 32, 64, 128, 256]
    generator = _cfm_forcing_generator(streaming_training_window_sizes=window_sizes)
    generator.train_schedule = "streaming"
    # Uniform flow time 0.5 and a deterministic draw of each supported size.
    monkeypatch.setattr(
        torch,
        "rand",
        lambda shape, **kwargs: torch.full(shape if isinstance(shape, tuple) else (shape,), 0.5, **kwargs),
    )
    monkeypatch.setattr(
        torch, "randint", lambda *args, **kwargs: torch.tensor(window_sizes.index(window_size))
    )
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    length = 2 * window_size + 3
    x1 = torch.arange(1, length + 1, dtype=torch.float32)[None, None].expand(3, 3, -1)
    cond = x1[:, :1].expand(-1, 4, -1)
    mask = torch.zeros(3, 1, length)
    mask[0] = 1
    mask[1, :, : window_size + 1] = 1

    class PaddingErrorEstimator(torch.nn.Module):
        def forward(self, x, mask, t, cond=None, **kwargs):
            assert kwargs["window_size"] == window_size
            assert x.shape == x1.shape
            assert cond is condition
            torch.testing.assert_close(t, torch.full((3, length), 0.5))
            # Large errors on padding must not contribute to loss.
            return torch.where(mask.bool(), torch.zeros_like(x), 1000.0)

    condition = cond
    generator.estimator = PaddingErrorEstimator()
    loss, xt = generator.compute_loss(x1, mask, cond)
    torch.testing.assert_close(loss, (x1.square() * mask).sum() / (mask.sum() * x1.shape[1]))
    torch.testing.assert_close(xt, 0.5 * x1 * mask)


@pytest.mark.parametrize("window_sizes", [[], [0], [-1], [1.5], [True], "16", 16])
def test_streaming_training_rejects_invalid_window_sizes(window_sizes):
    with pytest.raises(ValueError, match="streaming_training_window_sizes"):
        _cfm_forcing_generator(streaming_training_window_sizes=window_sizes)


def test_streaming_training_requires_configured_window_sizes():
    generator = _cfm_forcing_generator(streaming_training_window_sizes=None, train_schedule="streaming")
    with pytest.raises(ValueError, match="model.cfm.streaming_training_window_sizes"):
        generator.compute_loss(torch.zeros(1, 3, 5), torch.ones(1, 1, 5), torch.zeros(1, 4, 5))
    # Checkpoints saved before this training setting existed can still synthesize.
    assert generator(torch.zeros(1, 4, 5), torch.ones(1, 1, 5), 1).shape == (1, 3, 5)


@pytest.mark.parametrize("use_conv_pos_emb", [False, True])
@pytest.mark.parametrize("checkpoint_activations", [False, True])
def test_windowed_estimator_matches_independent_chunks_and_backpropagates(use_conv_pos_emb, checkpoint_activations):
    torch.manual_seed(123)
    estimator = Generator(
        in_channels=7,
        out_channels=3,
        model_dim=16,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        ff_mult=1,
        dropout=0.0,
        use_conv_pos_emb=use_conv_pos_emb,
        checkpoint_activations=checkpoint_activations,
        local_time_conditioning=True,
    )
    # Exercise attention rather than the all-zero output of a fresh DiT.
    with torch.no_grad():
        estimator.proj_out.weight.normal_(std=0.1)
        for block in estimator.transformer_blocks:
            block.attn_norm.linear.weight.normal_(std=0.1)
    x = torch.randn(3, 3, 39)
    cond = torch.randn(3, 4, 39)
    times = torch.full((3, 39), 0.5)
    mask = torch.ones(3, 1, 39)
    mask[1, :, 19:] = 0
    mask[2] = 0

    output = estimator(x, mask, times, cond=cond, window_size=16)
    with torch.no_grad():
        independent = torch.cat(
            [
                estimator(
                    x[:, :, start : start + 16],
                    mask[:, :, start : start + 16],
                    times[:, start : start + 16],
                    cond=cond[:, :, start : start + 16],
                )
                for start in range(0, 39, 16)
            ],
            dim=-1,
        )
    torch.testing.assert_close(output, independent, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[2]) == 0
    output.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in estimator.parameters() if p.grad is not None)

    # A frame can influence both earlier and later frames within its own chunk.
    with torch.no_grad():
        for source, destination in [(0, 15), (15, 0)]:
            changed = x.clone()
            changed[0, :, source] += 10
            perturbed = estimator(changed, mask, times, cond=cond, window_size=16)
            assert not torch.allclose(output[0, :, destination], perturbed[0, :, destination])
            torch.testing.assert_close(output[0, :, 16:], perturbed[0, :, 16:])


@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
def test_streaming_real_estimator_supports_training_and_generation(scheduler):
    generator = _cfm_forcing_generator()
    generator.configure_sampling(scheduler=scheduler, power=2)
    generator.train_schedule = "streaming"
    x = torch.randn(2, 3, 7)
    cond = torch.randn(2, 4, 7)
    mask = torch.ones(2, 1, 7)
    loss, _ = generator.compute_loss(x, mask, cond)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None for p in generator.parameters())
    output = generator.eval()(cond, mask, 2, generation_mode="streaming")
    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_streaming_duration_defaults_use_audio_frame_rate():
    generator = _cfm_forcing_generator()
    generator.sample_rate = 24000
    generator.hop_length = 256
    generator.configure_streaming(0.64, 0.32, 0.32)
    assert (generator.streaming_chunk_size, generator.streaming_context_size, generator.streaming_lookahead_size) == (
        60,
        30,
        30,
    )


def test_cgl_times_completed_windows_and_excludes_consumer_delays(monkeypatch):
    import momovoice.models.components.flow_matching as flow_matching

    generator = _cfm_forcing_generator()
    generator.estimator = _WindowEstimator()
    events = []
    clock = iter([1.0, 1.01, 3.0, 3.02, 8.0, 8.03])

    def now():
        events.append("clock")
        return next(clock)

    monkeypatch.setattr(flow_matching.time, "perf_counter", now)
    monkeypatch.setattr(flow_matching, "synchronize_device", lambda device: events.append("sync"))
    latencies = []
    generator(torch.ones(1, 4, 5), torch.ones(1, 1, 5), 2, generation_mode="streaming", chunk_latencies_ms=latencies)
    assert latencies == pytest.approx([10.0, 20.0, 30.0])
    assert events == ["sync", "clock", "sync", "clock"] * 3


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_duration": 0},
        {"context_duration": -0.1},
        {"lookahead_duration": float("nan")},
        {"chunk_duration": float("inf")},
        {"context_duration": 0.3},
    ],
)
def test_streaming_rejects_invalid_windows(options):
    with pytest.raises(ValueError):
        _cfm_forcing_generator().configure_streaming(**options)


class _TimeDependentEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, mask, t, **kwargs):
        self.calls.append((x.clone(), t.clone()))
        return torch.ones_like(x) + (t if t.ndim == 0 else t.unsqueeze(1))


@pytest.mark.parametrize("mode", ["cfm", "parallel", "streaming"])
@pytest.mark.parametrize(
    "scheduler,expected_times,expected_output",
    [
        ("uniform", [0.0, 0.25, 0.5, 0.75], 1.375),
        ("tapered", [0.0, 0.4375, 0.75, 0.9375], 1.3359375),
    ],
)
def test_sampling_uses_scheduled_step_sizes_and_evaluation_times(mode, scheduler, expected_times, expected_output):
    generator = (
        BASECFM(n_feats=3, cfm_params=SimpleNamespace(solver="euler")) if mode == "cfm" else _cfm_forcing_generator()
    )
    generator.configure_sampling(scheduler=scheduler, power=2)
    estimator = _TimeDependentEstimator()
    generator.estimator = estimator
    cond = torch.ones(2, 4, 5)
    mask = torch.ones(2, 1, 5)

    output = generator(cond, mask, n_timesteps=4, temperature=0, generation_mode=None if mode == "cfm" else mode)

    torch.testing.assert_close(output, torch.full((2, 3, 5), expected_output), rtol=0, atol=0)
    assert len(estimator.calls) == (12 if mode == "streaming" else 4)
    for index, (x, times) in enumerate(estimator.calls):
        prefix_length = 1 if mode == "streaming" and index >= 4 else 0
        active_times = times[:, prefix_length:] if times.ndim else times
        torch.testing.assert_close(active_times, torch.full_like(active_times, expected_times[index % 4]))
        if prefix_length:
            torch.testing.assert_close(times[:, :prefix_length], torch.ones_like(times[:, :prefix_length]))
            torch.testing.assert_close(
                x[:, :, :prefix_length], torch.full_like(x[:, :, :prefix_length], expected_output)
            )


def test_checkpoint_sampling_settings_and_runtime_overrides():
    legacy = BASECFM(n_feats=3, cfm_params=SimpleNamespace(solver="euler"))
    assert legacy.sampling_scheduler == "uniform"
    assert legacy.step_size_scheduler is None

    configured = BASECFM(
        n_feats=3,
        cfm_params=SimpleNamespace(solver="euler", sampling_scheduler="tapered", sampling_power=4),
    )
    assert configured.sampling_scheduler == "tapered"
    assert configured.step_size_scheduler.power == 4
    keys = set(configured.state_dict())
    configured.configure_sampling(power=2)
    assert configured.step_size_scheduler.power == 2
    configured.configure_sampling(scheduler="uniform")
    assert configured.step_size_scheduler is None
    assert configured.sampling_power == 2
    assert set(configured.state_dict()) == keys == set(legacy.state_dict())


def test_unknown_sampling_scheduler_is_rejected():
    with pytest.raises(ValueError, match="sampling_scheduler"):
        _cfm_forcing_generator().configure_sampling(scheduler="unknown")

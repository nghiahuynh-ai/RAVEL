import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streaming_app.export_onnx import build_velocity_model  # noqa: E402


INPUT_NAMES = ["x", "mask", "times", "condition", "speaker", "style"]


class AnalyticEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, mask, times, cond, spk_vectors, style_vectors, reward_bins=None):
        self.calls.append((x, mask, times, cond, spk_vectors, style_vectors, reward_bins))
        velocity = (
            x + 0.5 * cond[:, :x.shape[1]] + 0.25 * times[:, None]
            + 2 * spk_vectors[:, :1, None] + 3 * style_vectors[:, :1, None]
        )
        if reward_bins is not None:
            velocity = velocity + (2 * reward_bins[:, 0] + 3 * reward_bins[:, 1])[:, None, None]
        return velocity * mask


def _inputs(batch, frames):
    torch.manual_seed(12)
    mask = torch.ones(batch, 1, frames)
    mask[0, :, -2:] = 0
    return (
        torch.randn(batch, 3, frames),
        mask,
        torch.rand(batch, frames),
        torch.randn(batch, 4, frames),
        torch.randn(batch, 3),
        torch.randn(batch, 2),
    )


def _model(estimator, omega):
    return SimpleNamespace(
        generator=SimpleNamespace(estimator=estimator),
        reward_conditioning=SimpleNamespace(num_bins=8),
        reward_positive_bins=[5, 6],
        reward_negative_bins=[1, 2],
        reward_guidance_scale=omega,
    )


@pytest.mark.parametrize("batch,frames", [(1, 7), (3, 11)])
@pytest.mark.parametrize("omega", [0.0, 2.0])
def test_fixed_reward_adapter_preserves_context_and_exact_miro_velocity(batch, frames, omega):
    estimator = AnalyticEstimator()
    adapter = build_velocity_model(_model(estimator, omega))
    inputs = _inputs(batch, frames)
    x, mask, times, condition, speaker, style = inputs

    output = adapter(*inputs)

    # Positive reward contributes 2*5+3*6=28; negative contributes 2*1+3*2=8.
    # The affine guidance leaves the shared context coefficient equal to one.
    expected = (
        x + 0.5 * condition[:, :3] + 0.25 * times[:, None]
        + 2 * speaker[:, :1, None] + 3 * style[:, :1, None]
        + 28 + 20 * omega
    ) * mask
    torch.testing.assert_close(output, expected)
    assert list(inspect.signature(adapter.forward).parameters) == INPUT_NAMES
    assert len(estimator.calls) == (1 if omega == 0 else 2)
    for index, call in enumerate(estimator.calls):
        assert all(actual is original for actual, original in zip(call[:6], inputs))
        expected_bins = torch.tensor([5, 6] if index == 0 else [1, 2]).expand(batch, -1)
        assert torch.equal(call[6], expected_bins)
    assert output.shape == x.shape
    assert output[0, :, -2:].count_nonzero() == 0


@pytest.mark.parametrize("batch,frames", [(1, 7), (3, 11)])
def test_legacy_adapter_retains_six_input_contract_without_reward_conditions(batch, frames):
    estimator = AnalyticEstimator()
    legacy = SimpleNamespace(generator=SimpleNamespace(estimator=estimator))
    adapter = build_velocity_model(legacy)
    inputs = _inputs(batch, frames)

    output = adapter(*inputs)

    x, mask, times, condition, speaker, style = inputs
    expected = (
        x + 0.5 * condition[:, :3] + 0.25 * times[:, None]
        + 2 * speaker[:, :1, None] + 3 * style[:, :1, None]
    ) * mask
    torch.testing.assert_close(output, expected)
    assert list(inspect.signature(adapter.forward).parameters) == INPUT_NAMES
    assert len(estimator.calls) == 1 and estimator.calls[0][-1] is None
    assert not any("bins" in key for key in adapter.state_dict())


def test_real_reward_token_velocity_onnx_preserves_dynamic_batches_and_frames(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("x_transformers")
    from onnx.reference import ReferenceEvaluator
    from momovoice.models.components.generator import Generator

    torch.manual_seed(19)
    estimator = Generator(
        in_channels=7,
        out_channels=3,
        model_dim=16,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        ff_mult=1,
        dropout=0.0,
        spk_emb_dim=3,
        style_emb_dim=2,
        local_time_conditioning=True,
        reward_num_bins=8,
    ).eval()
    # Exercise the actual reward-dependent attention path rather than the fresh
    # DiT's intentionally zero-initialized output projection and adaptive gates.
    with torch.no_grad():
        estimator.proj_out.weight.normal_(std=0.1)
        estimator.norm_out.linear.weight.normal_(std=0.05)
        for block in estimator.transformer_blocks:
            block.attn_norm.linear.weight.normal_(std=0.1)
    adapter = build_velocity_model(_model(estimator, omega=1.25)).eval()
    graph_path = tmp_path / "velocity.onnx"
    dynamic_axes = {name: {0: "batch"} for name in INPUT_NAMES + ["velocity"]}
    for name in ("x", "mask", "condition", "velocity"):
        dynamic_axes[name][2] = "frames"
    dynamic_axes["times"][1] = "frames"

    with torch.no_grad():
        torch.onnx.export(
            adapter,
            _inputs(2, 9),
            str(graph_path),
            input_names=INPUT_NAMES,
            output_names=["velocity"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(graph_path)
        onnx.checker.check_model(graph)
        assert [value.name for value in graph.graph.input] == INPUT_NAMES
        assert graph.graph.output[0].type.tensor_type.shape.dim[0].dim_param == "batch"
        assert graph.graph.output[0].type.tensor_type.shape.dim[2].dim_param == "frames"
        evaluator = ReferenceEvaluator(graph)
        for batch, frames in ((1, 7), (3, 11)):
            inputs = _inputs(batch, frames)
            expected = adapter(*inputs).numpy()
            actual = evaluator.run(None, {name: value.numpy() for name, value in zip(INPUT_NAMES, inputs)})[0]
            assert actual.shape == (batch, 3, frames)
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-3)

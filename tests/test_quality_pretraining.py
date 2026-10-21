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
from momovoice.models.momovoice import MoMoVoice


GENERATOR_PARAMS = {
    "model_dim": 8,
    "num_layers": 1,
    "num_heads": 2,
    "head_dim": 4,
    "ff_mult": 1,
    "dropout": 0.0,
    "use_conv_pos_emb": False,
}


def build_model(mode, enabled=True):
    return MoMoVoice(
        n_vocab=16,
        spk_emb_dim=0,
        style_emb_dim=0,
        n_feats=3,
        frontend=SimpleNamespace(
            frontend_params=SimpleNamespace(n_feats=3, n_channels=8, prenet=True, prenet_p_dropout=0.0),
            duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0),
        ),
        generator=dict(GENERATOR_PARAMS),
        cfm=SimpleNamespace(mode=mode, solver="euler", train_schedule="parallel"),
        vocoder="vocos",
        sample_rate=24000,
        out_size=None,
        quality_weighting={"enabled": enabled},
    )


def training_batch():
    return {
        "x": torch.tensor([[1, 2, 3], [4, 5, 0], [2, 6, 7], [8, 9, 0]]),
        "x_lengths": torch.tensor([3, 2, 3, 2]),
        "y": torch.randn(4, 3, 6),
        "y_lengths": torch.tensor([6, 4, 5, 3]),
        "spk_vectors": None,
        "style_vectors": None,
        "durations": torch.tensor([[2, 2, 2], [2, 2, 0], [2, 1, 2], [1, 2, 0]]),
        "wer": torch.tensor([0.05, 0.8, 0.3, 0.6]),
        "mos": torch.tensor([3.8, 4.2, 1.5, 2.7]),
    }


class ConstantEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x, mask, t, **kwargs):
        return self.value.expand_as(x) * mask


@pytest.mark.parametrize("mode", ["cfm", "cfm_forcing"])
def test_flow_weights_scale_valid_frames_and_preserve_positive_gradients(mode, monkeypatch):
    model = build_model(mode)
    generator = model.generator
    generator.estimator = ConstantEstimator()
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    target = torch.tensor([[[1.0, 1.0, 1.0]], [[2.0, 999.0, 999.0]]]).expand(-1, 3, -1)
    mask = torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]]])
    cond = torch.zeros(2, model.frontend.output_channels, 3)
    weights = torch.tensor([0.2, 0.8], requires_grad=True)

    weighted, _ = generator.compute_loss(target, mask, cond, sample_weights=weights)
    unit_weighted, _ = generator.compute_loss(target, mask, cond, sample_weights=torch.ones(2))
    original, _ = generator.compute_loss(target, mask, cond)

    torch.testing.assert_close(weighted, torch.tensor((0.2 * 3 + 0.8 * 4) / 4))
    torch.testing.assert_close(original, torch.tensor((3.0 + 4.0) / 4))
    torch.testing.assert_close(unit_weighted, original)
    weighted.backward()
    torch.testing.assert_close(weights.grad, torch.tensor([0.75, 1.0]))
    assert generator.estimator.value.grad < 0  # Both examples still push toward their positive targets.


@pytest.mark.parametrize(
    "mode,schedule", [("cfm", "parallel"), ("cfm_forcing", "parallel"), ("cfm_forcing", "streaming")]
)
def test_training_batch_uses_fixed_quality_weights_and_trains_generator(mode, schedule):
    model = build_model(mode)
    if mode == "cfm_forcing":
        model.generator.train_schedule = schedule
        model.generator.streaming_training_window_sizes = [2]
    batch = training_batch()
    captured = {}

    def record_scores(_, args):
        captured["scores"] = args

    def record_weights(_, _args, weights):
        captured["weights"] = weights

    handle = model.quality_weighting.register_forward_pre_hook(record_scores)
    weight_handle = model.quality_weighting.register_forward_hook(record_weights)
    try:
        losses = model.get_losses(batch)
    finally:
        handle.remove()
        weight_handle.remove()
    sum(losses.values()).backward()

    assert captured["scores"][0] is batch["wer"]
    assert captured["scores"][1] is batch["mos"]
    assert not captured["weights"].requires_grad
    assert list(model.quality_weighting.parameters()) == []
    assert all("quality_weighting" not in name for name, _ in model.named_parameters())
    assert model.generator.estimator.proj_out.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["cfm", "cfm_forcing"])
def test_only_flow_objective_receives_quality_weights(mode):
    weighted = build_model(mode)
    baseline = build_model(mode, enabled=False)
    # The fixed mixture adds no state, so either model can load the other's weights strictly.
    weighted.load_state_dict(baseline.state_dict(), strict=True)
    baseline.load_state_dict(weighted.state_dict(), strict=True)
    # Equal scores imply exactly 0.6 weights for all samples.
    batch = training_batch()
    batch["wer"] = torch.full((4,), 0.2)
    batch["mos"] = torch.full((4,), 4.0)
    torch.manual_seed(21)
    original_losses = baseline.get_losses(batch)
    torch.manual_seed(21)
    weighted_losses = weighted.get_losses(batch)

    torch.testing.assert_close(weighted_losses["dur_loss"], original_losses["dur_loss"])
    torch.testing.assert_close(weighted_losses["align_loss"], original_losses["align_loss"])
    torch.testing.assert_close(weighted_losses["diff_loss"], original_losses["diff_loss"] * 0.6)


@pytest.mark.parametrize("mode", ["cfm", "cfm_forcing"])
def test_validation_is_unweighted_and_accepts_legacy_metadata(mode):
    model = build_model(mode).eval()
    batch = training_batch()
    torch.manual_seed(21)
    scored = model.get_losses(batch)
    batch.pop("wer")
    batch.pop("mos")
    torch.manual_seed(21)
    unscored = model.get_losses(batch)

    for name in scored:
        torch.testing.assert_close(scored[name], unscored[name])
    assert model.quality_weighting.last_metrics == {}


def test_enabled_training_requires_complete_scores_and_correct_batch_size():
    model = build_model("cfm")
    batch = training_batch()
    batch["mos"] = None
    with pytest.raises(ValueError, match="requires WER and MOS"):
        model.get_losses(batch)
    batch["mos"] = torch.ones(4)
    batch["wer"] = torch.ones(3)
    with pytest.raises(ValueError, match="same nonempty shape"):
        model.get_losses(batch)
    batch["mos"] = torch.ones(3)
    with pytest.raises(ValueError, match="one score per training sample"):
        model.get_losses(batch)


def test_disabled_quality_adds_no_checkpoint_parameters_and_needs_no_metadata():
    model = build_model("cfm", enabled=False)
    batch = training_batch()
    batch.pop("wer")
    batch.pop("mos")

    assert all("quality_weighting" not in name for name in model.state_dict())
    model.load_state_dict(model.state_dict(), strict=True)
    assert all(torch.isfinite(loss) for loss in model.get_losses(batch).values())


def test_training_logs_quality_statistics(monkeypatch):
    model = build_model("cfm")
    logged = {}
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))

    result = model.training_step(training_batch(), 0)

    assert torch.isfinite(result["loss"])
    assert "quality/gamma" not in logged
    assert torch.isfinite(logged["quality/reward_mean"])
    assert logged["quality/weight_min"] >= 0.2
    assert logged["quality/weight_max"] <= 1.0


@pytest.mark.parametrize(
    "weights",
    [torch.ones(2, 1), torch.ones(1), torch.tensor([0.2, -0.1]), torch.tensor([0.2, float("nan")])],
)
def test_flow_rejects_invalid_sample_weights(weights):
    with pytest.raises(ValueError, match="sample_weights"):
        FlowMatchingGenerator._masked_flow_loss(
            torch.zeros(2, 3, 2), torch.ones(2, 3, 2), torch.ones(2, 1, 2), weights
        )

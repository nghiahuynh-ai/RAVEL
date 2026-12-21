"""Single-field pre-aggregation of independently computed EAWM weights."""

import math
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.quality_weighting import QualityWeighting  # noqa: E402
from test_eawm_pretraining import TRAINING_MODES, build_eawm_model  # noqa: E402
from test_quality_pretraining import GENERATOR_PARAMS, training_batch  # noqa: E402


def test_pre_w_preserves_independent_advantages_when_mixed_rewards_are_tied():
    wer = torch.tensor([0.0, 0.5, 1.0], requires_grad=True)
    mos = torch.tensor([1.0, 3.0, 5.0], requires_grad=True)
    pre_r = QualityWeighting(method="eawm", wer_weight=0.5, mos_weight=0.5)
    pre_w = QualityWeighting(method="eawm", aggregation="pre-w")
    torch.testing.assert_close(pre_r(wer, mos), torch.full((3,), 0.5))

    weights = pre_w(wer, mos)
    high = 0.5 * math.exp(math.sqrt(1.5))
    torch.testing.assert_close(weights, torch.tensor([high, 0.5, high]))
    assert weights.dtype == torch.float32 and not weights.requires_grad
    assert pre_w.state_dict() == {}
    torch.testing.assert_close(pre_w.last_metrics["weight_mean"], weights.mean())
    torch.testing.assert_close(pre_w.last_metrics["weight_max"], weights.max())


def test_pre_w_uses_separate_statistics_when_only_one_reward_is_tied():
    weighting = QualityWeighting(method="eawm", aggregation="pre-w", beta=2, wer_weight=0.4, mos_weight=0.6)
    weights = weighting([0.25, 0.25], [-1.0, 7.0])
    torch.testing.assert_close(weights, torch.tensor([0.3, 0.3 + 0.6 * math.exp(2)]))
    assert weighting.last_metrics["intelligibility/reward_std"] == 0
    assert weighting.last_metrics["quality/reward_std"] == 0.5


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("wer_weight,mos_weight", [(0.5, 0.5), (0.4, 0.6)])
def test_pre_w_matches_two_losses_on_the_same_velocity_and_gradients(mode, schedule, wer_weight, mos_weight):
    options = dict(enabled=True, method="eawm", wer_weight=wer_weight, mos_weight=mos_weight)
    single = build_eawm_model(mode, schedule, quality_weighting=dict(options, aggregation="pre-w"))
    routed = build_eawm_model(mode, schedule, quality_weighting=options, rw_route={"enabled": True})
    net = single.generator.estimator
    assert net.proj_out_quality is None and not net.head_blocks
    with torch.no_grad():
        net.proj_out.weight.normal_(std=0.1)
    # Loading a single projection clones it to both experts. Reuse the same
    # noise, flow times and variable-length masked batch in both objectives.
    routed.load_state_dict(single.state_dict(), strict=True)
    batch = training_batch()
    torch.manual_seed(42)
    actual = single.get_losses(batch)
    torch.manual_seed(42)
    reference = routed.get_losses(batch)
    torch.testing.assert_close(actual, reference)
    actual["diff_loss"].backward()
    reference["diff_loss"].backward()
    experts = routed.generator.estimator
    torch.testing.assert_close(net.input_proj.weight.grad, experts.input_proj.weight.grad)
    torch.testing.assert_close(
        net.proj_out.weight.grad, experts.proj_out.weight.grad + experts.proj_out_quality.weight.grad
    )


def test_pre_w_preset_trains_one_field_and_validates_without_scores(monkeypatch):
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        config = compose(config_name="train", overrides=["experiment=emilia-20k-pre-w"])
    assert config.data.name == "emilia-20k" and config.trainer.max_steps == 1_000_000
    assert config.model.cfm.mode == "cfm" and not config.model.rw_route.enabled
    config.model.n_feats = 3
    config.model.spk_emb_dim = config.model.style_emb_dim = 0
    config.model.spk_drop_prob = config.model.style_drop_prob = config.model.joint_drop_prob = 0.0
    config.model.frontend.frontend_params.n_channels = 8
    config.model.frontend.frontend_params.prenet_n_heads = 1
    config.model.frontend.duration_predictor_params.filter_channels_dp = 8
    config.model.generator.update(GENERATOR_PARAMS)
    model = instantiate(config.model)
    weights = model.quality_weighting
    assert weights.aggregation == "pre-w" and weights.method == "eawm"
    assert (weights.wer_weight, weights.mos_weight, weights.beta) == (0.5, 0.5, 1.0)
    assert weights.use_reward_factor and weights.exponential_input == "advantage"
    assert model.generator.estimator.proj_out_quality is None
    calls = []
    model.generator.estimator.register_forward_hook(lambda _model, _args, result: calls.append(result.shape))
    logged = {}
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    batch = training_batch()
    result = model.training_step(batch, 0)
    assert calls == [batch["y"].shape] and torch.isfinite(result["loss"])
    metrics = {"quality/weight_mean", "quality/intelligibility/weight_mean", "quality/quality/weight_mean"}
    assert metrics <= logged.keys()
    assert not any(key.startswith("rw_route/") for key in logged)

    batch.pop("mos")
    with pytest.raises(ValueError, match="WER and MOS"):
        model.get_losses(batch)
    batch.pop("wer")
    model.eval()
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])


@pytest.mark.parametrize(
    "options,match",
    [
        ({"aggregation": "unknown"}, "aggregation"),
        ({"separate_rewards": True}, "rw_route.enabled=false"),
        ({"method": "pawm"}, "method=eawm"),
        ({"wer_weight": 1.0, "mos_weight": 1.0}, "sum to 1"),
    ],
)
def test_invalid_pre_aggregation_is_rejected(options, match):
    with pytest.raises(ValueError, match=match):
        QualityWeighting(**{"method": "eawm", "aggregation": "pre-w", **options})

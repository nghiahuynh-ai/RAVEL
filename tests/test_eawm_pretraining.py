import math
import sys
from pathlib import Path
from types import SimpleNamespace

import lightning
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.components.flow_matching import BASECFM  # noqa: E402
from momovoice.models.momovoice import MoMoVoice  # noqa: E402
from test_quality_pretraining import ConstantEstimator, GENERATOR_PARAMS, training_batch  # noqa: E402


TRAINING_MODES = [("cfm", "parallel"), ("cfm_forcing", "parallel"), ("cfm_forcing", "streaming")]


def build_eawm_model(mode="cfm", schedule="parallel", enabled=True, **overrides):
    parameters = {
        "n_vocab": 16,
        "spk_emb_dim": 0,
        "style_emb_dim": 0,
        "n_feats": 3,
        "frontend": SimpleNamespace(
            frontend_params=SimpleNamespace(n_feats=3, n_channels=8, prenet=True, prenet_p_dropout=0.0),
            duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0),
        ),
        "generator": dict(GENERATOR_PARAMS),
        "cfm": SimpleNamespace(mode=mode, solver="euler", train_schedule=schedule, streaming_training_window_sizes=[2]),
        "vocoder": "vocos",
        "sample_rate": 24000,
        "out_size": None,
        "quality_weighting": {"enabled": enabled, "method": "eawm", "sync_distributed": False},
        "reward_conditioning": {"enabled": False},
    }
    parameters.update(overrides)
    return MoMoVoice(**parameters)


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_eawm_routes_raw_metadata_weights_through_each_training_path(mode, schedule, monkeypatch):
    model = build_eawm_model(mode, schedule)
    model.generator.estimator = estimator = ConstantEstimator()
    batch = training_batch()
    batch["y"].fill_(1.0)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    captured = {}
    original_compute_loss = model.generator.compute_loss

    def compute_loss(*args, **kwargs):
        captured["weights"] = kwargs["sample_weights"]
        return original_compute_loss(*args, **kwargs)

    def record_scores(_, args):
        captured["scores"] = args

    monkeypatch.setattr(model.generator, "compute_loss", compute_loss)
    handle = model.quality_weighting.register_forward_pre_hook(record_scores)
    try:
        losses = model.get_losses(batch)
    finally:
        handle.remove()
    losses["diff_loss"].backward()

    reward = 0.4 * (1 - batch["wer"]).clamp(0, 1) + 0.6 * ((batch["mos"] - 1) / 4).clamp(0, 1)
    expected = reward * ((reward - reward.mean()) / (reward.var(unbiased=False) + 1e-12).sqrt()).exp()
    torch.testing.assert_close(captured["weights"], expected, rtol=2e-6, atol=1e-6)
    assert captured["scores"][0] is batch["wer"] and captured["scores"][1] is batch["mos"]
    assert captured["weights"].max() > 1.0
    assert not captured["weights"].requires_grad
    assert model.reward_conditioning is None
    assert torch.isfinite(estimator.value.grad)
    assert estimator.value.grad < 0


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_eawm_keeps_the_unweighted_valid_mel_denominator(mode, schedule, monkeypatch):
    model = build_eawm_model(mode, schedule)
    model.generator.estimator = estimator = ConstantEstimator()
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    target = torch.tensor([[[1.0, 1.0, 1.0]], [[2.0, 999.0, 999.0]]]).expand(-1, 3, -1)
    mask = torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]]])
    condition = torch.zeros(2, model.frontend.output_channels, 3)
    weights = model.quality_weighting(torch.tensor([0.8, 0.2]), torch.tensor([1.8, 4.2]))

    loss, _ = model.generator.compute_loss(target, mask, condition, sample_weights=weights)

    expected = (3 * (0.2 / math.e) + 4 * (0.8 * math.e)) / 4
    torch.testing.assert_close(loss, torch.tensor(expected), rtol=2e-6, atol=1e-6)
    loss.backward()
    assert torch.isfinite(estimator.value.grad) and estimator.value.grad < 0


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("wer,mos,scale", [(0.2, 4.0, 0.77), (1.0, 1.0, 0.0)])
def test_eawm_changes_only_flow_loss_and_tied_rewards_scale_by_the_reward(mode, schedule, wer, mos, scale):
    weighted = build_eawm_model(mode, schedule)
    baseline = build_eawm_model(mode, schedule, enabled=False)
    weighted.load_state_dict(baseline.state_dict(), strict=True)
    batch = training_batch()
    batch["wer"] = torch.full((4,), wer)
    batch["mos"] = torch.full((4,), mos)
    torch.manual_seed(29)
    unweighted = baseline.get_losses(batch)
    torch.manual_seed(29)
    actual = weighted.get_losses(batch)

    torch.testing.assert_close(actual["dur_loss"], unweighted["dur_loss"])
    torch.testing.assert_close(actual["align_loss"], unweighted["align_loss"])
    torch.testing.assert_close(actual["diff_loss"], unweighted["diff_loss"] * scale)


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_eawm_validation_is_unweighted_and_accepts_legacy_metadata(mode, schedule):
    model = build_eawm_model(mode, schedule).eval()
    batch = training_batch()
    torch.manual_seed(41)
    scored = model.get_losses(batch)
    batch.pop("wer")
    batch.pop("mos")
    torch.manual_seed(41)
    legacy = model.get_losses(batch)

    for name, loss in scored.items():
        torch.testing.assert_close(loss, legacy[name])
    assert model.quality_weighting.last_metrics == {}


def test_eawm_cannot_be_combined_with_miro_conditioning():
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_eawm_model(reward_conditioning={"enabled": True, "num_bins": 4})


def test_eawm_training_logs_raw_weights_above_one(monkeypatch):
    model = build_eawm_model()
    logged = {}
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))

    result = model.training_step(training_batch(), 0)

    assert torch.isfinite(result["loss"])
    assert logged["quality/weight_max"] > 1.0
    assert torch.isfinite(logged["quality/weight_mean"])


def test_hydra_defaults_select_eawm_disable_miro_and_preserve_method_in_hparams():
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        config = compose(config_name="train", overrides=["experiment=emilia-20k"])
    assert config.model.quality_weighting.enabled
    assert config.model.quality_weighting.method == "eawm"
    assert config.model.quality_weighting.alpha == 1.0
    assert not config.model.reward_conditioning.enabled
    # Instantiate the real composed configuration with a tiny architecture;
    # filelists and vocoder weights are not loaded by the model constructor.
    config.model.n_feats = 3
    config.model.n_vocab = 16
    config.model.spk_emb_dim = config.model.style_emb_dim = 0
    config.model.spk_drop_prob = config.model.style_drop_prob = config.model.joint_drop_prob = 0.0
    config.model.frontend.frontend_params.n_channels = 8
    config.model.frontend.frontend_params.prenet_n_heads = 1
    config.model.frontend.duration_predictor_params.filter_channels_dp = 8
    config.model.generator.update(GENERATOR_PARAMS)

    model = instantiate(config.model)

    assert model.quality_weighting.method == "eawm"
    assert model.hparams.quality_weighting["method"] == "eawm"
    assert model.reward_conditioning is None


@pytest.mark.parametrize("historical", [False, True])
def test_lightning_checkpoint_restores_eawm_or_historical_pawm_semantics(tmp_path, historical):
    options = {"quality_weighting": {"enabled": True}} if historical else {}
    model = build_eawm_model(**options)
    parameters = dict(model.hparams)
    if historical:
        # PAWM checkpoints saved before MIRO existed had neither a method key
        # nor a reward_conditioning constructor argument.
        assert "method" not in parameters["quality_weighting"]
        parameters.pop("reward_conditioning")
    checkpoint = tmp_path / "weights.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": parameters,
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 0,
            "global_step": 0,
        },
        checkpoint,
    )

    restored = MoMoVoice.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=False)

    expected_method = "pawm" if historical else "eawm"
    assert restored.quality_weighting.method == expected_method
    assert restored.reward_conditioning is None
    weights = restored.quality_weighting(torch.tensor([0.2]), torch.tensor([4.0]))
    torch.testing.assert_close(weights, torch.tensor([0.6 if historical else 0.77]))
    assert not any("quality_weighting" in name for name in restored.state_dict())


def test_huge_representable_weighted_flow_mean_and_gradients_remain_finite():
    velocity = torch.zeros(2, 3, 4, requires_grad=True)
    target, mask = torch.ones_like(velocity), torch.ones(2, 1, 4)

    loss = BASECFM._masked_flow_loss(velocity, target, mask, torch.full((2,), 2e38))

    torch.testing.assert_close(loss, torch.tensor(2e38), rtol=1e-6, atol=0.0)
    loss.backward()
    assert torch.isfinite(velocity.grad).all()
    assert (velocity.grad < 0).all()


def test_unrepresentable_weighted_flow_loss_raises_instead_of_returning_infinity():
    with pytest.raises(FloatingPointError, match="loss.*non-finite|non-finite.*loss"):
        BASECFM._masked_flow_loss(
            torch.zeros(2, 3, 4), torch.full((2, 3, 4), 2.0), torch.ones(2, 1, 4), torch.full((2,), 2e38)
        )

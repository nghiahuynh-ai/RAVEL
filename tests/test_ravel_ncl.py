import lightning
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from test_eawm_pretraining import TRAINING_MODES
from test_rw_route import PROJECT_ROOT, constant_heads, route_model

from momovoice.models.momovoice import MoMoVoice


def test_ncl_preset_uses_original_reward_weights_and_sampler():
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        config = compose(config_name="train", overrides=["experiment=emilia-20k-ravel-ncl"])
        original = compose(config_name="train", overrides=["experiment=emilia-20k"])
        competitive = compose(config_name="train", overrides=["experiment=emilia-20k-competitive-weighting-shuffled"])
    assert config.data == original.data
    assert config.model.generator == original.model.generator
    assert config.model.rw_route.ncl_lambda == 0.5
    assert original.model.rw_route.ncl_lambda == competitive.model.rw_route.ncl_lambda == 0
    assert not instantiate(config.data).hparams.reward_stratified
    wer, mos = [0.0, 0.7, 0.2], [2.0, 4.5, 3.5]
    baseline = route_model(quality_weighting=original.model.quality_weighting)
    model = route_model(rw_route=config.model.rw_route, quality_weighting=config.model.quality_weighting)
    assert model.generator.ncl_lambda == 0.5
    assert torch.equal(model.quality_weighting(wer, mos, step=100000), baseline.quality_weighting(wer, mos))


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_ncl_reduces_agreement_penalty_and_leaves_validation_unchanged(mode, schedule, monkeypatch):
    model = route_model(mode, schedule, rw_route={"enabled": True, "ncl_lambda": 0.5, "kappa": 0.0})
    flow = model.generator
    constant_heads(flow.estimator, 1.0, -1.0)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    target, mask = torch.zeros(2, 3, 3), torch.ones(2, 1, 3)
    cond = torch.zeros(2, model.frontend.output_channels, 3)
    loss, _ = flow.compute_loss(target, mask, cond, sample_weights=torch.ones(2, 2))
    # Opposite predictions have a perfect mean. NCL halves the original loss of 2.
    torch.testing.assert_close(loss, torch.tensor(1.0))
    assert flow.last_route_metrics["ncl_discount"].item() == 1.0
    assert not flow.last_route_metrics["ncl_discount"].requires_grad
    loss.backward()
    torch.testing.assert_close(flow.estimator.proj_out.bias.grad, torch.full((3,), 1 / 3))
    torch.testing.assert_close(flow.estimator.proj_out_quality.bias.grad, torch.full((3,), -1 / 3))
    flow.eval()
    validation, _ = flow.compute_loss(target, mask, cond)
    assert validation.item() == 0.0 and flow.last_route_metrics == {}


@pytest.mark.parametrize("strength", [0.0, 0.5, 0.95])
def test_ncl_matches_convex_combination_with_padding_unequal_coefficients_and_zero_weights(strength):
    flow = route_model(
        rw_route={"enabled": True, "ncl_lambda": strength},
        quality_weighting={"enabled": True, "method": "eawm", "wer_weight": 0.4, "mos_weight": 1.7},
    ).generator
    intel, nat, target = torch.randn(3, 4, 3, 5)
    heads = (intel.requires_grad_(), nat.requires_grad_())
    mask = torch.ones(4, 1, 5)
    mask[0, :, 2:] = 0
    weights = torch.tensor([[3.0, 0.8], [0.0, 1.5], [2.0, 0.0], [0.0, 0.0]])
    actual = flow._flow_matching_loss(heads, target, mask, weights)
    a, b = (weights * torch.tensor([0.4, 1.7])).T[:, :, None, None]
    mean = (a * intel + b * nat) / (a + b).clamp_min(1e-12)
    separate = a * (intel - target).square() + b * (nat - target).square()
    joint = (a + b) * (mean - target).square()
    expected = (((1 - strength) * separate + strength * joint) * mask).sum() / (mask.sum() * 3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, heads), torch.autograd.grad(expected, heads))
    assert ("ncl_discount" in flow.last_route_metrics) == (strength > 0)


def test_ncl_large_weights_and_identical_heads():
    flow = route_model(rw_route={"enabled": True, "ncl_lambda": 0.5}).generator
    target, mask = torch.zeros(1, 1, 1), torch.ones(1, 1, 1)
    weights = torch.full((1, 2), 2e38)
    head = torch.full_like(target, 0.5)
    torch.testing.assert_close(flow._flow_matching_loss((head, -head), target, mask, weights), torch.tensor(5e37))
    torch.testing.assert_close(flow._flow_matching_loss((head, head), target, mask, weights), torch.tensor(1e38))
    assert flow.last_route_metrics["ncl_discount"].item() == 0.0


@pytest.mark.parametrize("value", [True, -0.1, 1.0, 1.5, float("nan"), float("inf"), "0.5"])
def test_invalid_ncl_strength(value):
    with pytest.raises(ValueError, match="ncl_lambda"):
        route_model(rw_route={"enabled": True, "ncl_lambda": value})


@pytest.mark.parametrize("options", [{"enabled": False}, {"enabled": True, "experts": {"mos": False}}])
def test_ncl_requires_two_heads(options):
    with pytest.raises(ValueError, match="both RW-Route experts"):
        route_model(rw_route={**options, "ncl_lambda": 0.5})


def test_ncl_checkpoint_restores_training_option_without_changing_inference(tmp_path):
    model = route_model(rw_route={"enabled": True, "ncl_lambda": 0.5})
    path = tmp_path / "ncl.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 0,
            "global_step": 0,
        },
        path,
    )
    restored = MoMoVoice.load_from_checkpoint(path, map_location="cpu", weights_only=False)
    assert restored.generator.ncl_lambda == 0.5
    baseline = route_model()
    assert baseline.generator.ncl_lambda == 0.0
    assert restored.generator.estimator.rw_route_sampling == baseline.generator.estimator.rw_route_sampling
    baseline.load_state_dict(restored.state_dict(), strict=True)

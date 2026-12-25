"""Joint OT-CFM and WER/UTMOS correction training, including inference."""

import argparse
import math
from pathlib import Path

import lightning
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from momovoice.cli import add_sampling_arguments, configure_sampling
from momovoice.models.components.generator import ResidualFields
from momovoice.models.momovoice import MoMoVoice
from test_eawm_pretraining import TRAINING_MODES, build_eawm_model
from test_quality_pretraining import GENERATOR_PARAMS, training_batch


def residual_model(mode="cfm", schedule="parallel", **route):
    return build_eawm_model(
        mode,
        schedule,
        generator={**GENERATOR_PARAMS, "num_intel_layers": 1, "num_nat_layers": 1},
        rw_route={"enabled": True, "residual": True, "z_loss_weight": 0.1, **route},
        quality_weighting={
            "enabled": True, "method": "eawm", "exponential_input": "reward", "use_reward_factor": False,
            "beta": 1.0, "wer_weight": 0.5, "mos_weight": 0.5,
        },
    )


def test_residual_experiment_has_direct_base_and_exponential_weights():
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = compose(config_name="train", overrides=["experiment=emilia-20k-residual"])
    assert cfg.ckpt_path is None and cfg.pretrained_ckpt is None and cfg.model.generator_pretrained_checkpoint is None
    cfg.model.generator.update({key: value for key, value in GENERATOR_PARAMS.items() if key != "num_layers"})
    model = instantiate(cfg.model)
    net = model.generator.estimator
    assert len(net.transformer_blocks) == 16
    assert {k: len(v) for k, v in net.head_blocks.items()} == {"intel": 4, "nat": 4}
    assert net.proj_out.kernel_size == (1,)
    assert model.generator.rw_route_loss_weights == (0.5, 0.5)
    assert model.generator.z_loss_weight == 0.1
    weights = model.quality_weighting(wer=[0.0, 0.4, 1.2], mos=[1.0, 3.0, 5.0])
    torch.testing.assert_close(weights, torch.tensor([[1.0, 0.0], [0.6, 0.5], [0.0, 1.0]]).exp())
    torch.testing.assert_close(model.quality_weighting(wer=[0.4], mos=[3.0]), weights[1:2])


def test_signed_residual_targets_and_detached_readouts(monkeypatch):
    model = residual_model()
    flow = model.generator
    base = torch.tensor([[[1.0, 2.0]], [[2.0, 10.0]]], requires_grad=True)
    target = torch.tensor([[[3.0, 6.0]], [[4.0, -999.0]]])
    mask = torch.tensor([[[1.0, 1.0]], [[1.0, 0.0]]])
    weights = torch.tensor([[2.0, 1.0], [1.0, 2.0]], requires_grad=True)
    z = torch.full_like(weights, 1.5, requires_grad=True)
    deltas = tuple(torch.zeros_like(base, requires_grad=True) for _ in range(2))
    loss = flow._flow_matching_loss(
        ResidualFields(base, deltas, z), target, mask, weights, flow_time=torch.tensor([0.05, 0.75])
    )
    # Valid base errors are 2, 4, 2. The signed factors are +1/4 and -1/2.
    intel = (2 * (0.5**2 + 1**2) + 1**2) / 3
    nat = (1**2 + 2**2 + 2 * 0.5**2) / 3
    torch.testing.assert_close(loss, torch.tensor(8.0 + 0.5 * (intel + nat) + 0.1 * 0.25))
    loss.backward()
    torch.testing.assert_close(base.grad, 2 * (base.detach() - target) * mask / 3)
    torch.testing.assert_close(z.grad, 0.1 * 2 * (z.detach() - weights.detach()) / 4)
    assert weights.grad is None
    torch.testing.assert_close(deltas[0].grad, torch.tensor([[[-1.0, -2.0]], [[1.0, 0.0]]]) / 3)
    torch.testing.assert_close(deltas[1].grad, -deltas[0].grad)
    assert all(torch.isfinite(v) and not v.requires_grad for v in flow.last_route_metrics.values())
    logged = {}
    monkeypatch.setattr(model, "all_gather", lambda totals: torch.stack([totals, totals]))
    monkeypatch.setattr(model, "log_dict", logged.update)
    model.on_train_epoch_end()
    assert flow.guidance_totals is None
    assert logged == {
        "rw_route/intelligibility_abs_guidance_t0_25": 0.25,
        "rw_route/quality_abs_guidance_t0_25": 0.5,
        "rw_route/intelligibility_abs_guidance_t75_100": 0.5,
        "rw_route/quality_abs_guidance_t75_100": 0.25,
    }


def test_tied_weights_with_correct_z_only_train_the_base_at_zero_correction():
    flow = residual_model().generator
    base = torch.zeros(2, 3, 4, requires_grad=True)
    deltas = tuple(torch.zeros_like(base, requires_grad=True) for _ in range(2))
    weights = torch.tensor([[math.e, 1.0], [math.e, 1.0]])
    fields = ResidualFields(base, deltas, weights.clone().requires_grad_())
    loss = flow._flow_matching_loss(fields, torch.ones_like(base), torch.ones(2, 1, 4), weights)
    loss.backward()
    assert loss.item() == 1.0 and base.grad.abs().sum() > 0
    assert all(delta.grad.count_nonzero() == 0 for delta in deltas)
    assert fields.z.grad.count_nonzero() == 0


def test_normalizer_uses_valid_frames_and_respects_beta_bounds():
    net = residual_model().generator.estimator
    h = torch.randn(3, 6, net.model_dim)
    mask = torch.ones(3, 1, 6)
    mask[:, :, 4:] = 0
    h[:, 4:] = 9999
    actual = net._predict_z(h, mask)
    torch.testing.assert_close(actual, net._predict_z(h[:, :4], None))
    assert actual.shape == (3, 2) and (actual >= 1).all() and (actual <= math.e).all()


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_one_run_updates_all_heads_then_validates_without_scores(mode, schedule):
    torch.manual_seed(2)
    model = residual_model(mode, schedule)
    net = model.generator.estimator
    batch = training_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for head in net.delta_projections.values():
        assert head.weight.count_nonzero() == head.bias.count_nonzero() == 0
    for _ in range(3):
        optimizer.zero_grad()
        loss = model.get_losses(batch)["diff_loss"]
        loss.backward()
        for layer in (net.proj_out, *net.delta_projections.values(), net.z_predictor[-1], net.input_proj):
            assert layer.weight.grad.abs().sum() > 0
        optimizer.step()
    for blocks in net.head_blocks.values():
        assert blocks[0].attn.to_v.weight.grad.abs().sum() > 0
    assert not torch.equal(net.delta_projections["intel"].weight, net.delta_projections["nat"].weight)
    assert "delta_cosine" in model.generator.last_route_metrics
    model.eval()
    batch.pop("wer")
    batch.pop("mos")
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])
    assert not model.generator.last_route_metrics


@pytest.mark.parametrize(
    "route,expected,active",
    [
        ({"strategy": "residual"}, 3.0, []),
        ({"strategy": "residual", "intel_scale": 2.0}, 7.0, ["intel"]),
        ({"strategy": "residual", "intel_scale": 1.0, "nat_scale": 1.0}, 4.0, ["intel", "nat"]),
        ({"strategy": "non-blending", "head": "nat"}, 2.0, ["nat"]),
        ({"strategy": "constant-blending", "gamma": 0.25}, 2.75, ["intel", "nat"]),
    ],
)
def test_inference_adds_base_once_skips_inactive_heads_and_z(route, expected, active):
    model = residual_model("cfm_forcing").eval()
    flow = model.generator
    net = flow.estimator
    calls = []
    with torch.no_grad():
        net.proj_out.bias.fill_(3)
        net.delta_projections["intel"].bias.fill_(2)
        net.delta_projections["nat"].bias.fill_(-1)
    net.z_predictor.register_forward_hook(lambda *_: calls.append("z"))
    for name, blocks in net.head_blocks.items():
        blocks[0].register_forward_hook(lambda *_, head=name: calls.append(head))
    mask = torch.tensor([[[1.0, 1.0, 0.0]]])
    actual = flow(
        torch.zeros(1, model.frontend.output_channels, 3), mask, n_timesteps=2, temperature=0,
        generation_mode="streaming", rw_route_sampling=route,
    )
    assert calls == active * 2
    torch.testing.assert_close(actual, (expected * mask).expand_as(actual))


def test_checkpoint_and_cli_control_independent_corrections(tmp_path):
    model = residual_model(strategy="residual", nat_scale=0.7)
    checkpoint = tmp_path / "residual.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 0,
            "global_step": 0,
        },
        checkpoint,
    )
    restored = MoMoVoice.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=False)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    net = restored.generator.estimator
    assert net.residual and net.rw_route_sampling.nat_scale == 0.7
    parser = argparse.ArgumentParser()
    add_sampling_arguments(parser)
    flags = ["--rw-route-strategy", "residual", "--rw-route-intel-scale", "1.5", "--rw-route-nat-scale", "0"]
    configure_sampling(restored, parser.parse_args(flags))
    assert net.rw_route_sampling.intel_scale == 1.5 and net.rw_route_sampling.nat_scale == 0
    configure_sampling(restored, parser.parse_args(["--rw-route-strategy", "non-blending", "--rw-route-head", "nat"]))
    assert net.rw_route_sampling.single_head == "nat"


@pytest.mark.parametrize("head,score", [("intel", "wer"), ("nat", "mos")])
def test_residual_single_head_and_missing_score(head, score):
    model = residual_model(experts={"wer": head == "intel", "mos": head == "nat"})
    batch = training_batch()
    batch.pop("mos" if score == "wer" else "wer")
    net = model.generator.estimator
    assert list(net.delta_projections) == [head]
    assert net.z_predictor[-1].out_features == 1
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])
    with pytest.raises(ValueError, match="disabled"):
        net.configure_rw_route_sampling(strategy="residual", intel_scale=1, nat_scale=1)
    batch.pop(score)
    with pytest.raises(ValueError, match=score.upper()):
        model.get_losses(batch)


def test_invalid_residual_settings_are_rejected():
    with pytest.raises(ValueError, match="exponential_input"):
        build_eawm_model(rw_route={"enabled": True, "residual": True})
    with pytest.raises(ValueError, match="residual checkpoint"):
        build_eawm_model(rw_route={"enabled": True, "strategy": "residual"})
    with pytest.raises(ValueError, match="z_loss_weight"):
        residual_model(z_loss_weight=-1)
    with pytest.raises(ValueError, match="boolean"):
        residual_model(residual="true")
    with pytest.raises(ValueError, match="non-negative"):
        residual_model(strategy="residual", nat_scale=-1)
    with pytest.raises(ValueError, match="finite"):
        residual_model(strategy="residual", intel_scale=float("nan"))

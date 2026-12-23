import math
import sys
from pathlib import Path

import lightning
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.conditioning import ConditionBranch  # noqa: E402
from momovoice.models.components.generator import Generator  # noqa: E402
from momovoice.models.components.quality_weighting import QualityWeighting  # noqa: E402
from momovoice.models.momovoice import MoMoVoice  # noqa: E402
from test_eawm_pretraining import TRAINING_MODES, build_eawm_model  # noqa: E402
from test_quality_pretraining import GENERATOR_PARAMS, training_batch  # noqa: E402


def route_model(mode="cfm", schedule="parallel", **overrides):
    overrides.setdefault("rw_route", {"enabled": True, "kappa": 4.0})
    return build_eawm_model(mode, schedule, **overrides)


def estimator(**overrides):
    options = dict(in_channels=7, out_channels=3, **GENERATOR_PARAMS, rw_route=True)
    options.update(overrides)
    return Generator(**options)


def constant_heads(model, intelligibility, quality):
    with torch.no_grad():
        model.proj_out.weight.zero_()
        model.proj_out.bias.fill_(intelligibility)
        model.proj_out_quality.weight.zero_()
        model.proj_out_quality.bias.fill_(quality)


@pytest.mark.parametrize("name", ["num_layers", "num_intel_layers", "num_nat_layers"])
@pytest.mark.parametrize("depth", [-1, 1.5, True, "2"])
def test_dit_depths_require_non_negative_integers(name, depth):
    with pytest.raises(ValueError, match=name):
        estimator(**{name: depth})


def test_hydra_configures_shared_and_private_dit_depths():
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=emilia-20k",
                "model.generator.num_layers=16",
                "model.generator.num_intel_layers=2",
                "model.generator.num_nat_layers=2",
            ],
        )
    config.model.generator.update({key: value for key, value in GENERATOR_PARAMS.items() if key != "num_layers"})
    net = instantiate(config.model).generator.estimator
    assert len(net.transformer_blocks) == 16
    assert {head: len(blocks) for head, blocks in net.head_blocks.items()} == {"intel": 2, "nat": 2}
    for blocks in net.head_blocks.values():
        assert all(block.attn_norm.linear.weight.count_nonzero() == 0 for block in blocks)
    assert net.proj_out.kernel_size == net.proj_out_quality.kernel_size == (1,)


def test_private_blocks_keep_gradients_separate_and_respect_streaming_windows():
    torch.manual_seed(24)
    net = estimator(num_intel_layers=1, num_nat_layers=2, local_time_conditioning=True)
    with torch.no_grad():
        net.proj_out.weight.normal_(std=0.1)
        net.proj_out_quality.weight.normal_(std=0.1)
        for blocks in net.head_blocks.values():
            for block in blocks:
                block.attn_norm.linear.weight.normal_(std=0.1)

    x, cond, times = torch.randn(2, 3, 6), torch.randn(2, 4, 6), torch.rand(2, 6)
    mask = torch.ones(2, 1, 6)
    mask[1, :, -1] = 0
    heads = net(x, mask, times, cond=cond, window_size=3, return_heads=True)
    for i, head in enumerate(("intel", "nat")):
        net.zero_grad(set_to_none=True)
        heads[i].square().sum().backward(retain_graph=i == 0)
        assert net.input_proj.weight.grad.abs().sum() > 0
        for name, blocks in net.head_blocks.items():
            for block in blocks:
                grad = block.attn.to_v.weight.grad
                if name == head:
                    assert grad is not None and grad.abs().sum() > 0
                else:
                    assert grad is None

        isolated = net(
            x[:, :, :3],
            mask[:, :, :3],
            times[:, :3],
            cond=cond[:, :, :3],
            rw_route_sampling={"strategy": "non-blending", "head": head},
        )
        torch.testing.assert_close(heads[i][:, :, :3], isolated)
        assert heads[i][1, :, -1].count_nonzero() == 0


@pytest.mark.parametrize("factor", [True, False])
@pytest.mark.parametrize("exponent", ["advantage", "reward"])
def test_separate_rewards_preserve_conflicting_preferences_and_raw_scale(factor, exponent):
    weighting = QualityWeighting(
        method="eawm",
        separate_rewards=True,
        beta=0.7,
        sync_distributed=False,
        use_reward_factor=factor,
        exponential_input=exponent,
        wer_weight=0.1,
        mos_weight=0.9,
    )
    wer = torch.tensor([0.0, 1.0, 0.5], requires_grad=True)
    mos = torch.tensor([1.0, 5.0, 3.0], requires_grad=True)
    weights = weighting(wer, mos)

    # Equal reward aggregation would erase these opposing preferences.
    rewards = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    values = (rewards - 0.5) * math.sqrt(6) if exponent == "advantage" else rewards
    expected = (rewards if factor else torch.ones_like(rewards)) * (0.7 * values).exp()
    torch.testing.assert_close(weights, expected)
    assert weights[0, 0] > weights[0, 1] and weights[1, 1] > weights[1, 0]
    assert weights.max() > 1
    assert not weights.requires_grad
    assert weighting.state_dict() == {}
    assert all(value.ndim == 0 and torch.isfinite(value) for value in weighting.last_metrics.values())
    weighting.wer_weight, weighting.mos_weight = 2.0, 3.0
    torch.testing.assert_close(weighting(wer, mos), weights)


def test_each_reward_has_its_own_statistics_and_singletons_keep_the_base():
    weighting = QualityWeighting(method="eawm", separate_rewards=True, sync_distributed=False)
    assert (weighting.wer_weight, weighting.mos_weight) == (1.0, 1.0)
    weights = weighting([0.2, 0.2, 0.2], [1.0, 3.0, 5.0])
    torch.testing.assert_close(weights[:, 0], torch.full((3,), 0.8))
    torch.testing.assert_close(weights[:, 1], torch.tensor([0.0, 0.5, math.exp(math.sqrt(1.5))]))
    torch.testing.assert_close(weighting([0.2], [4.0]), torch.tensor([[0.8, 0.75]]))


def test_distributed_separate_rewards_use_global_column_statistics(monkeypatch):
    scores = torch.tensor([[1.0, 0.0], [0.2, 0.8], [0.7, 1.0], [0.3, 0.4], [0.0, 0.6]])
    values = (scores - scores.mean(0)) / (scores.var(0, unbiased=False) + 1e-12).sqrt()
    expected = scores * values.exp()
    pieces = (scores[:2], scores[2:])
    calls = []

    def gather(outputs, value):
        calls.append(value.dtype)
        if value.dtype == torch.long:
            for output, piece in zip(outputs, pieces):
                output.fill_(len(piece))
        else:
            assert value.shape == (3, 2)
            for output, piece in zip(outputs, pieces):
                output.zero_()
                output[: len(piece)].copy_(piece)

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    offset = 0
    for rank, piece in enumerate(pieces):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
        weighting = QualityWeighting(method="eawm", separate_rewards=True)
        actual = weighting(1 - piece[:, 0], 1 + 4 * piece[:, 1])
        torch.testing.assert_close(actual, expected[offset : offset + len(piece)])
        offset += len(piece)
    assert calls == [torch.long, torch.float32, torch.long, torch.float32]


@pytest.mark.parametrize("local", [False, True])
def test_blend_uses_raw_global_or_frame_time_and_masks_both_heads(local):
    model = estimator(local_time_conditioning=local, spk_emb_dim=2, style_emb_dim=3).eval()
    constant_heads(model, 2.0, -1.0)
    x, cond, mask = torch.randn(3, 3, 5), torch.randn(3, 4, 5), torch.ones(3, 1, 5)
    mask[1, :, 3:] = 0
    mask[2] = 0
    times = torch.tensor([0.0, 0.5, 1.0])
    if local:
        times = torch.tensor([[0.0, 0.25, 0.5, 0.75, 1.0]]).expand(3, -1)
    kwargs = dict(cond=cond, spk_vectors=torch.randn(3, 2) * 100, style_vectors=torch.randn(3, 3) * 100)
    result = model(x, mask, times, **kwargs)
    gate = 1 / (1 + torch.exp(4 * (2 * times - 1)))
    gate = gate[:, None] if local else gate[:, None, None]
    torch.testing.assert_close(result, ((3 * gate - 1) * mask).expand_as(x))
    heads = model(x, mask, times, return_heads=True, **kwargs)
    torch.testing.assert_close(heads[0], (2 * mask).expand_as(x))
    torch.testing.assert_close(heads[1], (-mask).expand_as(x))


@pytest.mark.parametrize("time", [torch.tensor(0.25), torch.tensor([0.25]), torch.tensor([[[0.25]], [[0.25]]])])
def test_global_time_broadcast_and_omitted_mask(time):
    model = estimator().eval()
    constant_heads(model, 1.0, 0.0)
    result = model(torch.zeros(2, 3, 4), None, time, cond=torch.zeros(2, 4, 4))
    torch.testing.assert_close(result, torch.full((2, 3, 4), 1 / (1 + math.exp(-2))))


def test_single_head_checkpoint_clones_readout_and_preserves_every_initial_prediction():
    torch.manual_seed(31)
    old = estimator(rw_route=False).eval()
    with torch.no_grad():
        old.proj_out.weight.normal_()
        old.proj_out.bias.normal_()
    new = estimator().eval()
    state = old.state_dict()
    new.load_state_dict(state, strict=True)
    assert not any("proj_out_quality" in key for key in state)
    assert new.proj_out.weight.data_ptr() != new.proj_out_quality.weight.data_ptr()
    assert sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()) == 8 * 3 + 3
    x, cond, mask = torch.randn(3, 3, 5), torch.randn(3, 4, 5), torch.ones(3, 1, 5)
    times = torch.tensor([0.0, 0.5, 1.0])
    torch.testing.assert_close(new(x, mask, times, cond=cond), old(x, mask, times, cond=cond))
    with torch.no_grad():
        new.proj_out_quality.bias.add_(2)
    restored = estimator().eval()
    restored.load_state_dict(new.state_dict(), strict=True)
    torch.testing.assert_close(restored(x, mask, times, cond=cond), new(x, mask, times, cond=cond))
    broken = new.state_dict()
    del broken["proj_out_quality.bias"]
    with pytest.raises(RuntimeError, match="proj_out_quality.bias"):
        restored.load_state_dict(broken, strict=True)


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_training_penalizes_each_head_even_when_their_blend_cancels(mode, schedule, monkeypatch):
    model = route_model(mode, schedule, rw_route={"enabled": True, "kappa": 0.0})
    generator = model.generator
    constant_heads(generator.estimator, 1.0, -1.0)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    target = torch.zeros(2, 3, 3)
    mask = torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]]])
    cond = torch.zeros(2, model.frontend.output_channels, 3)
    loss, _ = generator.compute_loss(target, mask, cond, sample_weights=torch.ones(2, 2))
    # The blended prediction is exactly zero, but RW-Route's two head losses
    # must both remain one and sum to two, with separate, opposing gradients.
    assert generator.rw_route_loss_weights == (1.0, 1.0)
    torch.testing.assert_close(loss, torch.tensor(2.0))
    loss.backward()
    torch.testing.assert_close(generator.estimator.proj_out.bias.grad, torch.full((3,), 2.0 / 3))
    torch.testing.assert_close(generator.estimator.proj_out_quality.bias.grad, torch.full((3,), -2.0 / 3))
    generator.eval()
    validation, _ = generator.compute_loss(target, mask, cond)
    torch.testing.assert_close(validation, torch.tensor(0.0))


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("coefficients", [(1.0, 1.0), (0.4, 0.6), (2.0, 3.0)])
def test_two_head_loss_preserves_padding_denominator_and_independent_sample_weights(
    mode, schedule, coefficients, monkeypatch
):
    model = route_model(
        mode,
        schedule,
        quality_weighting={
            "enabled": True,
            "method": "eawm",
            "wer_weight": coefficients[0],
            "mos_weight": coefficients[1],
        },
    )
    constant_heads(model.generator.estimator, 0.0, 1.0)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    target = torch.tensor([[[1.0, 1.0, 1.0]], [[2.0, 999.0, 999.0]]]).expand(-1, 3, -1)
    mask = torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]]])
    cond = torch.zeros(2, model.frontend.output_channels, 3)
    weights = torch.tensor([[2.0, 5.0], [3.0, 7.0]])
    loss, _ = model.generator.compute_loss(target, mask, cond, sample_weights=weights)
    # I: (3 frames * 2 * 1^2 + 1 frame * 3 * 2^2) / 4 = 4.5.
    # Q: (3 frames * 5 * 0^2 + 1 frame * 7 * 1^2) / 4 = 1.75.
    torch.testing.assert_close(loss, torch.tensor(coefficients[0] * 4.5 + coefficients[1] * 1.75))


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("checkpoint_activations", [False, True])
def test_end_to_end_training_reaches_both_heads_and_shared_backbone_once(mode, schedule, checkpoint_activations):
    model = route_model(
        mode,
        schedule,
        generator=dict(
            GENERATOR_PARAMS, checkpoint_activations=checkpoint_activations, num_intel_layers=2, num_nat_layers=1
        ),
    )
    net = model.generator.estimator
    with torch.no_grad():
        net.proj_out.weight.normal_(std=0.1)
        net.proj_out_quality.load_state_dict(net.proj_out.state_dict())
        net.norm_out.linear.weight.normal_(std=0.05)
        net.transformer_blocks[0].attn_norm.linear.weight.normal_(std=0.05)
    calls = []
    handle = net.input_proj.register_forward_hook(lambda *_: calls.append(1))
    try:
        losses = model.get_losses(training_batch())
        losses["diff_loss"].backward()
    finally:
        handle.remove()
    assert calls == [1]
    for parameter in (
        net.proj_out.weight,
        net.proj_out_quality.weight,
        net.input_proj.weight,
        net.norm_out.linear.weight,
        *(block.attn_norm.linear.weight for blocks in net.head_blocks.values() for block in blocks),
    ):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert not torch.allclose(net.proj_out.weight.grad, net.proj_out_quality.weight.grad)
    assert not any("gate" in name or "kappa" in name for name, _ in net.named_parameters())


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_metadata_only_affects_training_flow_loss_and_is_optional_for_validation(mode, schedule):
    model = route_model(mode, schedule)
    batch = training_batch()
    torch.manual_seed(22)
    first = model.get_losses(batch)
    batch["wer"], batch["mos"] = 1 - batch["wer"], 6 - batch["mos"]
    torch.manual_seed(22)
    changed = model.get_losses(batch)
    torch.testing.assert_close(first["dur_loss"], changed["dur_loss"])
    torch.testing.assert_close(first["align_loss"], changed["align_loss"])
    assert not torch.allclose(first["diff_loss"], changed["diff_loss"])
    model.eval()
    torch.manual_seed(22)
    validation = model.get_losses(batch)
    batch.pop("wer")
    batch.pop("mos")
    torch.manual_seed(22)
    without_scores = model.get_losses(batch)
    for name in validation:
        torch.testing.assert_close(validation[name], without_scores[name])
    model.train()
    with pytest.raises(ValueError, match="requires WER and MOS"):
        model.get_losses(batch)


@pytest.mark.parametrize("mode", ["cfm", "parallel", "streaming"])
@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
def test_inference_integrates_blend_at_actual_solver_times_with_cfg(mode, scheduler):
    model = route_model("cfm" if mode == "cfm" else "cfm_forcing").eval()
    flow = model.generator
    flow.configure_sampling(scheduler, power=2)
    constant_heads(flow.estimator, 2.0, -1.0)
    cond, mask = torch.zeros(2, model.frontend.output_channels, 5), torch.ones(2, 1, 5)
    mask[1, :, 3:] = 0
    kwargs = {}
    if mode != "cfm":
        kwargs["generation_mode"] = mode
        flow.configure_streaming(
            chunk_duration=2 * 256 / 24000, context_duration=256 / 24000, lookahead_duration=256 / 24000
        )
    # CFG coefficients sum to one. Identical branch velocities should preserve
    # the route, rather than applying its gate again outside the estimator.
    branches = [ConditionBranch(2.0, cond), ConditionBranch(-1.0, cond + 1)]
    result = flow(cond, mask, 4, temperature=0.0, guidance=branches, **kwargs)
    grid = [0, 1 / 4, 1 / 2, 3 / 4, 1] if scheduler == "uniform" else [0, 7 / 16, 12 / 16, 15 / 16, 1]
    expected = sum((end - start) * (3 / (1 + math.exp(4 * (2 * start - 1))) - 1) for start, end in zip(grid, grid[1:]))
    torch.testing.assert_close(result, (mask * expected).expand_as(result))


@pytest.mark.parametrize("loader", ["model", "generator"])
def test_warm_start_helpers_initialize_both_heads(tmp_path, loader):
    old = build_eawm_model()
    with torch.no_grad():
        old.generator.estimator.proj_out.weight.normal_()
        old.generator.estimator.proj_out.bias.normal_()
    checkpoint = tmp_path / "single.ckpt"
    torch.save({"state_dict": old.state_dict()}, checkpoint)
    target = route_model()
    if loader == "model":
        target.load_pretrained_weights(checkpoint, strict=True)
    else:
        target.load_pretrained_generator(checkpoint, strict=True)
    for name in ("weight", "bias"):
        torch.testing.assert_close(
            getattr(target.generator.estimator.proj_out_quality, name), getattr(old.generator.estimator.proj_out, name)
        )


@pytest.mark.parametrize("coefficients", [(1.0, 1.0), (0.4, 0.6), (2.0, 3.0)])
def test_lightning_checkpoint_restores_architecture_gate_and_distinct_heads(tmp_path, coefficients):
    model = route_model(
        generator=dict(GENERATOR_PARAMS, num_intel_layers=0, num_nat_layers=2),
        rw_route={"enabled": True, "kappa": 2.5},
        quality_weighting={
            "enabled": True,
            "method": "eawm",
            "wer_weight": coefficients[0],
            "mos_weight": coefficients[1],
        },
    )
    constant_heads(model.generator.estimator, 2.0, -1.0)
    checkpoint = tmp_path / "route.ckpt"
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
    restored = MoMoVoice.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=False).eval()
    assert restored.rw_route_enabled and restored.quality_weighting.separate_rewards
    assert restored.generator.estimator.rw_route_kappa == 2.5
    assert restored.generator.rw_route_loss_weights == coefficients
    blocks = restored.generator.estimator.head_blocks
    assert len(blocks["intel"]) == 0 and len(blocks["nat"]) == 2
    torch.testing.assert_close(blocks.state_dict(), model.generator.estimator.head_blocks.state_dict())
    torch.testing.assert_close(restored.generator.estimator.proj_out.bias, torch.full((3,), 2.0))
    torch.testing.assert_close(restored.generator.estimator.proj_out_quality.bias, torch.full((3,), -1.0))


def test_hydra_default_selects_real_route_architecture_and_logs_each_reward(monkeypatch):
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        config = compose(config_name="train", overrides=["experiment=emilia-20k"])
    config.model.n_feats = 3
    config.model.n_vocab = 16
    config.model.spk_emb_dim = config.model.style_emb_dim = 0
    config.model.spk_drop_prob = config.model.style_drop_prob = config.model.joint_drop_prob = 0.0
    config.model.frontend.frontend_params.n_channels = 8
    config.model.frontend.frontend_params.prenet_n_heads = 1
    config.model.frontend.duration_predictor_params.filter_channels_dp = 8
    config.model.generator.update(GENERATOR_PARAMS)
    model = instantiate(config.model)
    assert model.generator.rw_route_loss_weights == (1.0, 1.0)
    assert model.hparams.quality_weighting.wer_weight == 1.0
    assert model.hparams.quality_weighting.mos_weight == 1.0
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kwargs: logged.update({name: value}))
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    result = model.training_step(training_batch(), 0)
    assert torch.isfinite(result["loss"])
    assert "quality/intelligibility/weight_mean" in logged
    assert "quality/quality/weight_mean" in logged
    assert "rw_route/intelligibility_loss" in logged and "rw_route/quality_loss" in logged
    torch.testing.assert_close(
        logged["sub_loss/train_diff_loss"], logged["rw_route/intelligibility_loss"] + logged["rw_route/quality_loss"]
    )
    assert model.hparams.rw_route.enabled and model.hparams.rw_route.kappa == 4


@pytest.mark.parametrize(
    "options",
    [
        {"quality_weighting": {"enabled": False}},
        {"quality_weighting": {"enabled": True, "method": "pawm"}},
        {"reward_conditioning": {"enabled": True}},
        {"rw_route": {"enabled": "true"}},
        {"rw_route": {"enabled": True, "kappa": -1.0}},
        {"rw_route": {"enabled": True, "kappa": float("nan")}},
    ],
)
def test_incompatible_route_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        route_model(**options)


@pytest.mark.parametrize("section", ["rw_route", "quality_weighting", "reward_conditioning"])
@pytest.mark.parametrize("enabled", ["false", "true", 0, 1, None])
def test_training_mode_flags_require_actual_booleans(section, enabled):
    options = {"enabled": enabled}
    if section == "quality_weighting":
        options["method"] = "eawm"
    with pytest.raises(ValueError, match=rf"{section}\.enabled must be a boolean"):
        build_eawm_model(**{section: options})


@pytest.mark.parametrize("enabled", [True, False])
def test_misspelled_route_options_are_rejected(enabled):
    with pytest.raises(ValueError, match="Unknown rw_route options: kapppa"):
        route_model(rw_route={"enabled": enabled, "kapppa": 8.0})


@pytest.mark.parametrize(
    "weights",
    [
        None,
        torch.ones(2),
        torch.ones(2, 1),
        torch.ones(1, 2),
        torch.full((2, 2), -1.0),
        torch.full((2, 2), float("nan")),
    ],
)
def test_route_requires_valid_weights_for_both_heads(weights):
    model = route_model()
    flow = model.generator
    with pytest.raises(ValueError, match="sample_weights"):
        flow.compute_loss(
            torch.zeros(2, 3, 3),
            torch.ones(2, 1, 3),
            torch.zeros(2, model.frontend.output_channels, 3),
            sample_weights=weights,
        )

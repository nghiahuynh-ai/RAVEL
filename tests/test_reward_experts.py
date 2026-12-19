import argparse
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

from momovoice.cli import add_sampling_arguments, configure_sampling  # noqa: E402
from momovoice.models.components.conditioning import ConditionBranch  # noqa: E402
from momovoice.models.components.quality_weighting import QualityWeighting  # noqa: E402
from momovoice.models.momovoice import MoMoVoice  # noqa: E402
from test_eawm_pretraining import TRAINING_MODES, build_eawm_model  # noqa: E402
from test_quality_pretraining import GENERATOR_PARAMS, training_batch  # noqa: E402
from test_rw_route import route_model  # noqa: E402


def expert_options(expert):
    return {"wer": expert in ("wer", "both"), "mos": expert in ("mos", "both")}


def expert_model(expert, mode="cfm", schedule="parallel", **overrides):
    return route_model(mode, schedule, rw_route={"enabled": True, "experts": expert_options(expert)}, **overrides)


def projection(model, expert):
    return getattr(model.generator.estimator, "proj_out" if expert == "wer" else "proj_out_quality")


def constant_projection(model, expert, value):
    with torch.no_grad():
        projection(model, expert).weight.zero_()
        projection(model, expert).bias.fill_(value)


@pytest.mark.parametrize("expert", ["wer", "mos"])
def test_single_expert_has_only_one_projection_and_only_selected_reward_weights(expert):
    model = expert_model(expert)
    other = "mos" if expert == "wer" else "wer"
    assert projection(model, other) is None
    assert len([name for name, _ in model.generator.estimator.named_parameters() if "proj_out" in name]) == 2
    dual = expert_model("both")
    assert sum(p.numel() for p in dual.parameters()) - sum(p.numel() for p in model.parameters()) == 8 * 3 + 3
    scores = {expert: [1.0, 0.75, 0.0] if expert == "wer" else [1.0, 2.0, 5.0]}
    actual = model.quality_weighting(**scores)
    rewards = torch.tensor([0.0, 0.25, 1.0])
    expected = rewards * ((rewards - rewards.mean()) / (rewards.var(unbiased=False) + 1e-12).sqrt()).exp()
    torch.testing.assert_close(actual, expected[:, None])
    # Neither malformed shape nor NaN in an unused score influences this expert.
    scores[other] = torch.tensor([[float("nan")]])
    torch.testing.assert_close(model.quality_weighting(**scores), actual)
    metric = "intelligibility" if expert == "wer" else "quality"
    assert set(model.quality_weighting.last_metrics) == {
        f"{expert}_weight",
        *(f"{metric}/{name}" for name in ("reward_mean", "reward_std", "weight_mean", "weight_min", "weight_max")),
    }


@pytest.mark.parametrize("expert", ["wer", "mos"])
def test_selected_reward_distributed_statistics_use_one_column(expert, monkeypatch):
    rewards = torch.tensor([[0.0], [0.2], [0.7], [1.0], [0.4]])
    pieces = (rewards[:2], rewards[2:])

    def gather(outputs, value):
        if value.dtype == torch.long:
            for output, piece in zip(outputs, pieces):
                output.fill_(len(piece))
        else:
            assert value.shape == (3, 1)
            for output, piece in zip(outputs, pieces):
                output.zero_()
                output[: len(piece)].copy_(piece)

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    weighting = QualityWeighting(method="eawm", separate_rewards=True, reward_experts=expert_options(expert))
    local = pieces[1][:, 0]
    actual = weighting(**{expert: 1 - local if expert == "wer" else 1 + 4 * local})
    expected = rewards * ((rewards - rewards.mean()) / (rewards.var(unbiased=False) + 1e-12).sqrt()).exp()
    torch.testing.assert_close(actual, expected[2:])


@pytest.mark.parametrize("expert", ["wer", "mos"])
@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_single_expert_training_requires_only_its_score_and_reaches_shared_backbone(expert, mode, schedule):
    model = expert_model(expert, mode, schedule)
    batch = training_batch()
    batch.pop("mos" if expert == "wer" else "wer")
    with torch.no_grad():
        projection(model, expert).weight.normal_(std=0.1)
    loss = model.get_losses(batch)["diff_loss"]
    loss.backward()
    for parameter in (projection(model, expert).weight, model.generator.estimator.input_proj.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert set(model.generator.last_route_metrics) == {"intelligibility_loss" if expert == "wer" else "quality_loss"}
    model.eval()
    batch.pop(expert)
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])
    model.train()
    with pytest.raises(ValueError, match=f"requires {expert.upper()}"):
        model.get_losses(batch)


@pytest.mark.parametrize("expert", ["wer", "mos"])
@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_single_expert_uses_its_loss_coefficient_and_unweighted_mask_denominator(expert, mode, schedule, monkeypatch):
    model = expert_model(
        expert,
        mode,
        schedule,
        quality_weighting={"enabled": True, "method": "eawm", "wer_weight": 2.0, "mos_weight": 3.0},
    )
    constant_projection(model, expert, 1)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    loss, _ = model.generator.compute_loss(
        torch.zeros(2, 3, 3),
        torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]]]),
        torch.zeros(2, model.frontend.output_channels, 3),
        sample_weights=torch.tensor([[2.0], [3.0]]),
    )
    coefficient = 2 if expert == "wer" else 3
    torch.testing.assert_close(loss, torch.tensor(coefficient * (3 * 2 + 1 * 3) / 4))
    assert model.generator.rw_route_loss_weights == (coefficient,)


@pytest.mark.parametrize("expert", ["wer", "mos"])
@pytest.mark.parametrize("mode", ["cfm", "parallel", "streaming"])
@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
def test_single_expert_inference_uses_full_velocity_with_cfg_and_streaming(expert, mode, scheduler):
    model = expert_model(expert, "cfm" if mode == "cfm" else "cfm_forcing").eval()
    flow = model.generator
    flow.configure_sampling(scheduler=scheduler, power=2)
    constant_projection(model, expert, 2)
    cond, mask = torch.zeros(2, model.frontend.output_channels, 5), torch.ones(2, 1, 5)
    mask[1, :, 3:] = 0
    kwargs = {}
    if mode != "cfm":
        kwargs["generation_mode"] = mode
        flow.configure_streaming(
            chunk_duration=2 * 256 / 24000, context_duration=256 / 24000, lookahead_duration=256 / 24000
        )
    actual = flow(
        cond, mask, 4, temperature=0, guidance=[ConditionBranch(2, cond), ConditionBranch(-1, cond + 1)], **kwargs
    )
    torch.testing.assert_close(actual, (2 * mask).expand_as(actual))
    assert flow.estimator.rw_route_sampling.single_head == ("intel" if expert == "wer" else "nat")


@pytest.mark.parametrize("expert", ["wer", "mos"])
def test_sampling_overrides_cannot_select_disabled_expert(expert):
    model = expert_model(expert)
    estimator = model.generator.estimator
    other = "nat" if expert == "wer" else "intel"
    for options in (
        {"strategy": "non-blending", "head": other},
        {"strategy": "exp-blend"},
        {"strategy": "linear-blend"},
        {"strategy": "hard-switching"},
        {"strategy": "constant-blending", "gamma": 0.5},
    ):
        with pytest.raises(ValueError, match="Only RW-Route head"):
            estimator.resolve_rw_route_sampling(options)
    routing = estimator.resolve_rw_route_sampling(
        {"strategy": "constant-blending", "gamma": 1 if expert == "wer" else 0}
    )
    assert routing.single_head == ("intel" if expert == "wer" else "nat")
    parser = argparse.ArgumentParser()
    add_sampling_arguments(parser)
    configure_sampling(
        model, parser.parse_args(["--rw-route-strategy", "non-blending", "--rw-route-head", routing.single_head])
    )


@pytest.mark.parametrize("source_expert", ["legacy", "wer", "mos", "both"])
@pytest.mark.parametrize("target_expert", ["wer", "mos", "both"])
@pytest.mark.parametrize("loader", ["model", "generator"])
def test_warm_starts_preserve_available_heads_and_clone_only_new_ones(tmp_path, source_expert, target_expert, loader):
    source = build_eawm_model() if source_expert == "legacy" else expert_model(source_expert)
    for name, value in (("wer", 2), ("mos", -1)):
        if projection(source, name) is not None:
            constant_projection(source, name, value)
    checkpoint = tmp_path / "warm.ckpt"
    torch.save({"state_dict": source.state_dict()}, checkpoint)
    target = expert_model(target_expert)
    if loader == "model":
        target.load_pretrained_weights(checkpoint, strict=True)
    else:
        target.load_pretrained_generator(checkpoint, strict=True)
    for name in target.reward_experts.names:
        original = projection(source, name)
        if original is None:
            original = projection(source, "mos" if name == "wer" else "wer")
        torch.testing.assert_close(projection(target, name).bias, original.bias)


@pytest.mark.parametrize("loader", ["load_pretrained_weights", "load_pretrained_generator"])
def test_warm_start_copies_missing_branch_and_removes_disabled_blocks(tmp_path, loader):
    params = dict(GENERATOR_PARAMS, num_intel_layers=2, num_nat_layers=2)
    source = expert_model("mos", generator=params)
    source_blocks = source.generator.estimator.head_blocks
    assert list(source_blocks) == ["nat"]
    checkpoint = tmp_path / "private.ckpt"
    torch.save({"state_dict": source.state_dict()}, checkpoint)
    target = expert_model("wer", generator=params)
    getattr(target, loader)(checkpoint, strict=True)
    target_blocks = target.generator.estimator.head_blocks
    assert list(target_blocks) == ["intel"]
    torch.testing.assert_close(target_blocks["intel"].state_dict(), source_blocks["nat"].state_dict())


@pytest.mark.parametrize("expert", ["wer", "mos"])
def test_single_expert_checkpoint_restores_architecture_and_inference(tmp_path, expert):
    model = expert_model(expert).eval()
    constant_projection(model, expert, 2)
    checkpoint = tmp_path / "single.ckpt"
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
    assert restored.reward_experts.names == (expert,)
    assert projection(restored, "mos" if expert == "wer" else "wer") is None
    actual = restored.synthesise(torch.tensor([[1, 2, 3]]), torch.tensor([3]), 2, temperature=0)["mel"]
    torch.testing.assert_close(actual, torch.full_like(actual, 2))


@pytest.mark.parametrize("expert", ["wer", "mos"])
def test_hydra_expert_switch_changes_architecture_and_training_logs(expert, monkeypatch):
    other = "mos" if expert == "wer" else "wer"
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        config = compose(
            config_name="train", overrides=["experiment=emilia-20k", f"model.rw_route.experts.{other}=false"]
        )
    config.model.n_feats = 3
    config.model.n_vocab = 16
    config.model.spk_emb_dim = config.model.style_emb_dim = 0
    config.model.spk_drop_prob = config.model.style_drop_prob = config.model.joint_drop_prob = 0.0
    config.model.frontend.frontend_params.n_channels = 8
    config.model.frontend.frontend_params.prenet_n_heads = 1
    config.model.frontend.duration_predictor_params.filter_channels_dp = 8
    config.model.generator.update(GENERATOR_PARAMS)
    model = instantiate(config.model)
    assert projection(model, other) is None
    logged = {}
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    batch = training_batch()
    batch.pop(other)
    assert torch.isfinite(model.training_step(batch, 0)["loss"])
    expected = "intelligibility_loss" if expert == "wer" else "quality_loss"
    assert {key for key in logged if key.startswith("rw_route/")} == {f"rw_route/{expected}"}


@pytest.mark.parametrize(
    "options",
    [
        {"wer": False, "mos": False},
        {"wer": "false"},
        {"mos": 0},
        {"mos": None},
        {"unknown": True},
        ["wer"],
    ],
)
def test_invalid_expert_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        route_model(rw_route={"enabled": True, "experts": options})

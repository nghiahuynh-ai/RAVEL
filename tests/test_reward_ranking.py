from types import SimpleNamespace

import lightning
import pytest
import torch
from hydra import compose, initialize_config_dir

from test_rw_route import PROJECT_ROOT, TRAINING_MODES, constant_heads, route_model, training_batch
from momovoice.models.components.reward_ranking import RankingBatch, RewardRanking
from momovoice.models.momovoice import MoMoVoice


def ranked_model(mode="cfm", schedule="parallel", **options):
    ranking = {"enabled": True, "warmup_steps": 0, "ramp_steps": 0, **options}
    return route_model(mode, schedule, rw_route={"enabled": True, "ranking": ranking})


def test_exact_cdf_boundaries_ties_and_independence_from_batch_composition():
    # Both high and low boundaries land on tied scores. Include clipped values.
    wer = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.8, 1.5])
    mos = torch.tensor([0.5, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.5])
    ranking = RewardRanking().fit(wer, mos)
    scores = torch.cartesian_prod(wer, mos)
    a, b = scores.unbind(1)
    p_i = ((1 - wer).clamp(0, 1) <= (1 - a[:, None]).clamp(0, 1)).float().mean(1)
    p_n = (mos.clamp(1, 5) <= b[:, None].clamp(1, 5)).float().mean(1)
    expected = ((p_i >= 0.75) & (p_n <= 0.25)).long() - ((p_i <= 0.25) & (p_n >= 0.75)).long()
    assert set(expected.tolist()) == {-1, 0, 1}
    assert torch.equal(ranking(a, b, 0).preference, expected)
    assert torch.equal(ranking(a[:1], b[:1], 0).preference, expected[:1])
    assert torch.equal(ranking(a[1:], b[1:], 0).preference, expected[1:])


def test_calibration_uses_entire_training_filelist_once_and_survives_resume(tmp_path):
    model = ranked_model()
    metadata = ["a|s|t|txt|0.0|2", ["b", "s", "t", "txt", "0.8", "4"], "c|s|t|txt|0.3|3", "d|s|t|txt|0.2|5"]
    trainset = SimpleNamespace(metadata=metadata)
    model._trainer = SimpleNamespace(datamodule=SimpleNamespace(trainset=trainset))
    model.on_fit_start()
    assert model.reward_ranking([0.0, 0.8], [2, 4], 0).preference.tolist() == [1, -1]
    trainset.metadata = None
    model.on_train_start()
    checkpoint = tmp_path / "rank.ckpt"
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
    restored.on_fit_start()
    torch.testing.assert_close(restored.reward_ranking.cutoffs, model.reward_ranking.cutoffs)
    assert restored.reward_ranking.strength_at(0) == 0.5
    # Weights-only starts use the new corpus, even when loading a ranked model.
    fresh = ranked_model()
    fresh.load_pretrained_weights(checkpoint, strict=True)
    assert not fresh.reward_ranking.calibrated
    baseline = route_model()
    baseline.load_pretrained_weights(checkpoint, strict=True)
    torch.save({"state_dict": baseline.state_dict()}, checkpoint)
    fresh.load_pretrained_weights(checkpoint, strict=True)
    assert not fresh.reward_ranking.calibrated


def test_missing_calibration_fails_only_when_training():
    model = ranked_model()
    with pytest.raises(RuntimeError, match="training metadata"):
        model.on_fit_start()
    with pytest.raises(RuntimeError, match="not calibrated"):
        model.get_losses(training_batch())
    with pytest.raises(ValueError, match="row 2"):
        model.reward_ranking.fit_metadata(["a|s|t|txt|0.0|2", "b|s|t|txt|0.2|"])
    model.eval()
    model.on_validation_start()
    batch = training_batch()
    del batch["wer"], batch["mos"]
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])
    assert not model.generator.last_route_metrics


def test_ranked_and_unranked_models_match_without_conflicts_and_at_inference():
    baseline = route_model()
    ranked = ranked_model()
    ranked.load_state_dict({**baseline.state_dict(), "reward_ranking.cutoffs": ranked.reward_ranking.cutoffs})
    ranked.reward_ranking.fit([0.05, 0.3, 0.5, 0.8], [2, 3, 4, 4.5])
    batch = training_batch()
    batch["wer"] = torch.tensor([0.05, 0.8, 0.3, 0.5])
    batch["mos"] = torch.tensor([4.5, 2, 4, 3])
    for model in (baseline, ranked):
        constant_heads(model.generator.estimator, 0.9, -0.5)
    torch.manual_seed(19)
    reference = baseline.get_losses(batch)
    torch.manual_seed(19)
    actual = ranked.get_losses(batch)
    assert ranked.generator.last_route_metrics["rank_weighted_loss"] == 0
    for name in reference:
        torch.testing.assert_close(actual[name], reference[name], atol=0, rtol=0)
    args = (torch.tensor([[1, 2, 3]]), torch.tensor([3]), 3)
    reference_mel = baseline.eval().synthesise(*args, temperature=0)["mel"]
    actual_mel = ranked.eval().synthesise(*args, temperature=0)["mel"]
    torch.testing.assert_close(actual_mel, reference_mel, atol=0, rtol=0)


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_bounded_hinge_preserves_nonnegative_derivatives_and_respects_both_coefficients(strength):
    # Tied HL, tied LH, neutral, satisfied HL, violated LH, and zero competing weight.
    intel = torch.tensor([1.0, 1, 1, 0.5, 1, 1], requires_grad=True)
    nat = torch.tensor([1.0, 1, 1, 1, 2, 1], requires_grad=True)
    weights = torch.tensor([[0.75, 0.1]] * 5 + [[0.75, 0.0]])
    batch = RankingBatch(torch.tensor([1, -1, 0, 1, -1, 1]), margin=0.1, strength=strength)
    extra, metrics = batch.loss([intel, nat], weights, (2, 3))
    expected = 0.3 * 0.2 + 1.5 * 0.2 + 1.5 * (2.2 - 0.9)
    torch.testing.assert_close(metrics["rank_loss"], torch.tensor(expected))
    torch.testing.assert_close(extra, torch.tensor(expected * strength))
    torch.testing.assert_close(metrics["rank_zero_weight_fraction"], torch.tensor(1 / 6))
    total = (2 * weights[:, 0] * intel + 3 * weights[:, 1] * nat).sum() + extra
    total.backward()
    assert (intel.grad >= 0).all() and (nat.grad >= 0).all()
    torch.testing.assert_close(intel.grad, 2 * weights[:, 0] + strength * torch.tensor([0.33, -1.35, 0, 0, -1.35, 0]))
    torch.testing.assert_close(nat.grad, 3 * weights[:, 1] + strength * torch.tensor([-0.27, 1.65, 0, 0, 1.65, 0]))
    assert all(value.ndim == 0 and not value.requires_grad for value in metrics.values())


def test_copied_heads_move_toward_target_with_preferred_head_moving_faster():
    flow = ranked_model().generator
    predictions = [torch.zeros(2, 1, 1, requires_grad=True) for _ in range(2)]
    target = torch.ones_like(predictions[0])
    ranking = RankingBatch(torch.tensor([1, -1]), margin=0.001, strength=0.5)
    total = flow._flow_matching_loss(predictions, target, torch.ones_like(target), torch.ones(2, 2), ranking)
    total.backward()
    intel, nat = [v.detach() - 0.1 * v.grad for v in predictions]
    assert 0 < nat[0] < intel[0] < 1
    assert 0 < intel[1] < nat[1] < 1


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_ranked_training_matches_masked_objective_and_uses_one_backbone_pass(mode, schedule, monkeypatch):
    model = ranked_model(mode, schedule, margin=0.1)
    batch = training_batch()
    batch["wer"] = torch.tensor([0.05, 0.8, 0.05, 0.8])
    batch["mos"] = torch.tensor([2.0, 4.5, 4.5, 2.0])
    model.reward_ranking.fit([0.05, 0.3, 0.5, 0.8], [2, 3, 4, 4.5])
    batch["y"].fill_(1.0)
    batch["y"][1, :, 4:] = 999
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    net = model.generator.estimator
    constant_heads(net, 0, 0)
    calls = []
    hook = net.input_proj.register_forward_hook(lambda *_: calls.append(1))
    losses = model.get_losses(batch)
    hook.remove()
    assert calls == [1]
    weights = model.quality_weighting(batch["wer"], batch["mos"])
    lengths = batch["y_lengths"].float()
    base = (weights.sum(1) * lengths).sum() / lengths.sum()
    rank = 0.2 * (weights[0, 1] * lengths[0] + weights[1, 0] * lengths[1]) / lengths.sum()
    metrics = model.generator.last_route_metrics
    torch.testing.assert_close(metrics["rank_loss"], rank)
    torch.testing.assert_close(losses["diff_loss"], base + 0.5 * rank)
    assert metrics["rank_hl_fraction"] == metrics["rank_lh_fraction"] == 0.25
    assert metrics["rank_violation_fraction"] == 0.5
    losses["diff_loss"].backward()
    assert net.proj_out.bias.grad.abs().sum() > 0
    assert net.proj_out_quality.bias.grad.abs().sum() > 0
    model.eval()
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])
    assert not model.generator.last_route_metrics


def test_hydra_ranking_preset_and_step_schedule(monkeypatch):
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        base = compose(config_name="train", overrides=["experiment=emilia-20k"])
        cfg = compose(config_name="train", overrides=["experiment=emilia-20k-rank"])
    assert not base.model.rw_route.ranking.enabled
    assert cfg.model.rw_route.ranking.enabled and cfg.data.name == base.data.name
    model = route_model(rw_route=cfg.model.rw_route)
    batch = training_batch()
    model.reward_ranking.fit(batch["wer"], batch["mos"])
    logged = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kwargs: logged.update({name: value}))
    monkeypatch.setattr(model, "log_dict", lambda values, **kwargs: logged.update(values))
    for step, expected in [(0, 0), (10000, 0), (20000, 0.25), (30000, 0.5), (40000, 0.5)]:
        model._trainer = SimpleNamespace(global_step=step)
        model.training_step(batch, 0)
        assert logged["rw_route/rank_lambda"] == expected
        assert logged["rw_route/rank_loss"] > 0
        torch.testing.assert_close(
            logged["sub_loss/train_diff_loss"],
            logged["rw_route/intelligibility_loss"]
            + logged["rw_route/quality_loss"]
            + expected * logged["rw_route/rank_loss"],
        )


@pytest.mark.parametrize(
    "options",
    [
        {"margin": 0},
        {"margin": 1},
        {"lambda_rank": -0.01},
        {"lambda_rank": 1.01},
        {"low_quantile": 0.75},
        {"high_quantile": float("nan")},
        {"warmup_steps": -1},
        {"ramp_steps": 1.5},
        {"enabled": "yes"},
        {"method": "other"},
        {"preference": "raw"},
    ],
)
def test_invalid_ranking_settings(options):
    with pytest.raises(ValueError, match="ranking"):
        ranked_model(**options)


def test_ranking_requires_both_experts():
    for route in [{"enabled": False}, {"enabled": True, "experts": {"mos": False}}]:
        with pytest.raises(ValueError, match="both WER and MOS"):
            route_model(rw_route={**route, "ranking": {"enabled": True}})

import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.quality_weighting import QualityWeighting  # noqa: E402


def test_weights_follow_normalization_mixing_and_population_advantage_formula():
    weighting = QualityWeighting(wer_weight=0.25, mos_weight=0.75, beta=1.5, sync_distributed=False)

    # Normalized score pairs are (0, 0), (.5, .5), (.75, .25), (1, 1).
    # At WER/MOS weights .25/.75 this gives rewards [0, .5, .375, 1], mean .46875,
    # and population variance .1279296875.
    weights = weighting(
        torch.tensor([1.0, 0.5, 0.25, 0.0]),
        torch.tensor([1.0, 3.0, 2.0, 5.0]),
    )

    assert torch.allclose(
        weights,
        torch.tensor([0.29826964, 0.62617367, 0.52236415, 0.92218487]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_raw_scores_are_clipped_before_mixing():
    weighting = QualityWeighting(wer_weight=0.8, mos_weight=0.2, sync_distributed=False)

    weights = weighting(
        torch.tensor([-2.0, 0.0, 1.0, 9.0]),
        torch.tensor([-3.0, 1.0, 5.0, 20.0]),
    )

    # Clipping produces two rewards of .8 and two of .2, hence A=+/-1.
    assert torch.allclose(weights, torch.tensor([0.78484686, 0.78484686, 0.41515314, 0.41515314]))


def test_default_mix_uses_fixed_wer_and_mos_coefficients():
    weighting = QualityWeighting(sync_distributed=False)

    weighting(torch.tensor([0.092]), torch.tensor([3.4]))

    assert weighting.wer_weight == pytest.approx(0.4)
    assert weighting.mos_weight == pytest.approx(0.6)
    assert weighting.last_metrics["reward_mean"].item() == pytest.approx(0.7232)


@pytest.mark.parametrize("varying_metric", ["wer", "mos"])
def test_better_quality_increases_weight(varying_metric):
    weighting = QualityWeighting(sync_distributed=False)
    wer = torch.tensor([0.9, 0.5, 0.1]) if varying_metric == "wer" else torch.full((3,), 0.2)
    mos = torch.tensor([1.0, 3.0, 5.0]) if varying_metric == "mos" else torch.full((3,), 3.0)

    weights = weighting(wer, mos)

    assert torch.all(weights[1:] > weights[:-1])
    assert torch.all(weights > 0.2)
    assert torch.all(weights < 1.0)


@pytest.mark.parametrize(
    ("wer", "mos"),
    [
        ([0.2], [4.0]),
        ([0.2, 0.2, 0.2], [4.0, 4.0, 4.0]),
        # Distinct metrics can cancel into tied combined rewards at an equal mix.
        ([0.0, 0.5, 1.0], [1.0, 3.0, 5.0]),
    ],
)
def test_singletons_and_tied_rewards_have_neutral_weights(wer, mos):
    weighting = QualityWeighting(wer_weight=0.5, mos_weight=0.5, sync_distributed=False)

    weights = weighting(torch.tensor(wer), torch.tensor(mos))

    assert torch.allclose(weights, torch.full_like(weights, 0.6))
    assert not weights.requires_grad


def test_quality_weights_are_fixed_and_detached_from_score_inputs():
    weighting = QualityWeighting(sync_distributed=False)
    wer = torch.tensor([0.1, 0.4, 0.7, 0.2], requires_grad=True)
    mos = torch.tensor([1.5, 4.2, 3.5, 4.7], requires_grad=True)

    weights = weighting(wer, mos)

    assert list(weighting.parameters()) == []
    assert not weights.requires_grad
    assert weights.grad_fn is None
    assert wer.grad is None and mos.grad is None
    assert all(not value.requires_grad for value in weighting.last_metrics.values())


def test_fixed_reward_mix_controls_ranking_of_conflicting_scores():
    wer = torch.tensor([0.0, 1.0])
    mos = torch.tensor([1.0, 5.0])

    favor_wer = QualityWeighting(wer_weight=0.8, mos_weight=0.2, sync_distributed=False)(wer, mos)
    favor_mos = QualityWeighting(wer_weight=0.2, mos_weight=0.8, sync_distributed=False)(wer, mos)

    assert favor_wer[0] > favor_wer[1]
    assert favor_mos[0] < favor_mos[1]


@pytest.mark.parametrize("wer_weight,mos_weight", [(1.0, 0.0), (0.0, 1.0)])
def test_single_metric_mix_ignores_zero_weight_score(wer_weight, mos_weight):
    weighting = QualityWeighting(wer_weight=wer_weight, mos_weight=mos_weight, sync_distributed=False)
    wer = torch.tensor([0.1, 0.4, 0.7])
    mos = torch.tensor([1.5, 4.2, 3.5])
    reference = weighting(wer, mos)

    if wer_weight == 0.0:
        wer = 1.0 - wer
    else:
        mos = 6.0 - mos

    assert torch.equal(reference, weighting(wer, mos))


def test_quality_weighting_adds_no_checkpoint_state_and_tracks_device():
    weighting = QualityWeighting(sync_distributed=False)
    weighting.to(device="cpu", dtype=torch.float64)

    assert weighting.state_dict() == {}
    assert list(weighting.parameters()) == []
    weights = weighting(torch.tensor([0.1, 0.4]), torch.tensor([1.5, 4.2]))
    assert weights.device == torch.device("cpu")
    assert weights.dtype == torch.float32


def test_low_precision_inputs_use_float32_statistics():
    weighting = QualityWeighting(sync_distributed=False)
    wer = torch.tensor([0.1, 0.4, 0.7, 0.2], dtype=torch.float16)
    mos = torch.tensor([1.5, 4.2, 3.5, 4.7], dtype=torch.float16)

    weights = weighting(wer, mos)

    assert weights.dtype == torch.float32
    assert torch.equal(weights, weighting(wer.float(), mos.float()))


def test_distributed_unequal_batches_match_global_weights(monkeypatch):
    all_wer = torch.tensor([0.1, 0.4, 0.7, 0.2, 0.8])
    all_mos = torch.tensor([1.5, 4.2, 3.5, 4.7, 2.5])
    reference = QualityWeighting(wer_weight=0.35, mos_weight=0.65, sync_distributed=False)
    global_weights = reference(all_wer, all_mos)
    # Two ranks have unequal batch sizes; the first score gather must pad rank 0.
    sizes = [2, 3]
    normalized_scores = torch.stack((1.0 - all_wer, (all_mos - 1.0) / 4.0), dim=-1)
    rank_scores = [normalized_scores[:2], normalized_scores[2:]]
    active_rank = {"value": 0}
    gather_calls = []

    def gather(gathered, tensor):
        rank = active_rank["value"]
        assert not tensor.requires_grad
        if tensor.dtype == torch.long:
            assert tensor.tolist() == [sizes[rank]]
            for output, size in zip(gathered, sizes):
                output.fill_(size)
            gather_calls.append((rank, "sizes"))
            return
        assert tensor.shape == (3, 2)
        assert torch.allclose(tensor[: sizes[rank]], rank_scores[rank])
        assert torch.count_nonzero(tensor[sizes[rank] :]) == 0
        for output, scores in zip(gathered, rank_scores):
            output.zero_()
            output[: scores.shape[0]].copy_(scores)
        gather_calls.append((rank, "scores"))

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: active_rank["value"])
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    for rank, batch_slice in enumerate((slice(0, 2), slice(2, 5))):
        active_rank["value"] = rank
        weighting = QualityWeighting(wer_weight=0.35, mos_weight=0.65)
        local_weights = weighting(all_wer[batch_slice], all_mos[batch_slice])
        assert torch.allclose(local_weights, global_weights[batch_slice])
        assert not local_weights.requires_grad
        torch.testing.assert_close(weighting.last_metrics["reward_mean"], reference.last_metrics["reward_mean"])
        torch.testing.assert_close(weighting.last_metrics["weight_mean"], reference.last_metrics["weight_mean"])
    assert gather_calls == [(0, "sizes"), (0, "scores"), (1, "sizes"), (1, "scores")]


def test_distributed_synchronization_can_be_disabled(monkeypatch):
    def unexpected_gather(*_args, **_kwargs):
        pytest.fail("disabled synchronization must not gather scores")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_gather", unexpected_gather)

    weights = QualityWeighting(sync_distributed=False)(torch.tensor([0.2]), torch.tensor([4.0]))

    assert weights.item() == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("w_min", 0.0),
        ("w_min", 1.0),
        ("w_min", -0.2),
        ("w_min", 1.2),
        ("beta", 0.0),
        ("beta", -1.0),
        ("wer_weight", -0.1),
        ("mos_weight", -0.1),
        ("eps", 0.0),
        ("eps", -1e-6),
        ("sync_distributed", "false"),
        ("sync_distributed", "true"),
        ("sync_distributed", 0),
        ("sync_distributed", 1),
        ("sync_distributed", None),
    ]
    + [
        (parameter, value)
        for parameter in ("w_min", "beta", "wer_weight", "mos_weight", "eps")
        for value in (float("nan"), float("inf"))
    ],
)
def test_invalid_configuration_is_rejected(parameter, value):
    with pytest.raises(ValueError):
        QualityWeighting(**{parameter: value})


@pytest.mark.parametrize("wer_weight,mos_weight", [(0.0, 0.0), (0.4, 0.4), (0.8, 0.4)])
def test_reward_mix_must_sum_to_one(wer_weight, mos_weight):
    with pytest.raises(ValueError):
        QualityWeighting(wer_weight=wer_weight, mos_weight=mos_weight)


@pytest.mark.parametrize(
    ("wer", "mos"),
    [
        (torch.tensor([]), torch.tensor([])),
        (torch.tensor(0.2), torch.tensor(3.0)),
        (torch.ones(2, 1), torch.ones(2, 1)),
        (torch.ones(2), torch.ones(3)),
        (torch.tensor([float("nan"), 0.2]), torch.tensor([3.0, 4.0])),
        (torch.tensor([0.1, 0.2]), torch.tensor([float("inf"), 4.0])),
        (torch.tensor([float("-inf"), 0.2]), torch.tensor([3.0, 4.0])),
    ],
)
def test_invalid_score_batches_are_rejected(wer, mos):
    with pytest.raises(ValueError):
        QualityWeighting(sync_distributed=False)(wer, mos)


@pytest.mark.parametrize("method", ["pawm", "eawm"])
def test_coefficient_defaults_positional_calls_and_equal_legacy_alias_preserve_weights(method):
    wer, mos = torch.tensor([0.1, 0.4, 0.7]), torch.tensor([1.5, 4.2, 3.5])
    options = {"method": method, "sync_distributed": False}
    default = QualityWeighting(**options)
    explicit = QualityWeighting(**options, beta=1.0)
    positional = QualityWeighting(0.2, 2.5, method=method, sync_distributed=False)
    named = QualityWeighting(**options, beta=2.5)
    equal_aliases = QualityWeighting(**options, beta=2.5, alpha=2.5)

    assert default.beta == 1.0
    assert torch.equal(default(wer, mos), explicit(wer, mos))
    assert positional.beta == named.beta == equal_aliases.beta == 2.5
    assert torch.equal(positional(wer, mos), named(wer, mos))
    assert torch.equal(equal_aliases(wer, mos), named(wer, mos))


def test_conflicting_canonical_and_legacy_coefficients_are_rejected():
    with pytest.raises(ValueError, match="beta.*alpha|alpha.*beta"):
        QualityWeighting(beta=2.5, alpha=1.5)


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf")])
def test_legacy_alpha_alias_still_requires_a_finite_positive_coefficient(alpha):
    with pytest.raises(ValueError, match="beta|alpha"):
        QualityWeighting(alpha=alpha)

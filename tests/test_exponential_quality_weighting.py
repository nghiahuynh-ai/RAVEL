import math
import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.quality_weighting import QualityWeighting  # noqa: E402


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_matches_selected_base_times_population_standardized_exponential(use_reward_factor):
    weighting = QualityWeighting(
        method="eawm", wer_weight=0.25, mos_weight=0.75, beta=1.5,
        sync_distributed=False, use_reward_factor=use_reward_factor,
    )

    # Independently calculated rewards [0, .5, .375, 1] have mean .46875
    # and population variance .1279296875. No batch normalization of w is applied.
    weights = weighting(torch.tensor([1.0, 0.5, 0.25, 0.0]), torch.tensor([1.0, 3.0, 2.0, 5.0]))
    expected = [
        (reward if use_reward_factor else 1.0)
        * math.exp(1.5 * (reward - 0.46875) / math.sqrt(0.1279296875 + 1e-12))
        for reward in (0.0, 0.5, 0.375, 1.0)
    ]

    torch.testing.assert_close(weights, torch.tensor(expected), atol=1e-6, rtol=2e-6)
    assert weights[-1] > 1.0
    assert weights.mean() > 1.0
    assert (weights[0] == 0.0) if use_reward_factor else (weights[0] > 0.0)
    assert weighting.last_metrics["reward_mean"].item() == pytest.approx(0.46875)
    assert weighting.last_metrics["reward_std"].item() == pytest.approx(math.sqrt(0.1279296875))


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_clips_individual_raw_rewards_before_the_fixed_mixture(use_reward_factor):
    weights = QualityWeighting(
        method="eawm", wer_weight=0.8, mos_weight=0.2, sync_distributed=False, use_reward_factor=use_reward_factor
    )(
        torch.tensor([-2.0, 0.0, 1.0, 9.0]), torch.tensor([-3.0, 1.0, 5.0, 20.0])
    )

    # Clipped rewards are [.8, .8, .2, .2], with advantages approximately +/-1.
    high_base, low_base = (0.8, 0.2) if use_reward_factor else (1.0, 1.0)
    expected = torch.tensor([high_base * math.e, high_base * math.e, low_base / math.e, low_base / math.e])
    torch.testing.assert_close(weights, expected, atol=1e-6, rtol=2e-6)


@pytest.mark.parametrize("use_reward_factor", [True, False])
@pytest.mark.parametrize(
    "wer,mos,expected",
    [
        ([0.2], [4.0], [0.77]),
        ([0.2, 0.2, 0.2], [4.0, 4.0, 4.0], [0.77, 0.77, 0.77]),
        ([1.0, 1.0], [1.0, 1.0], [0.0, 0.0]),
        ([0.0, 0.0], [5.0, 5.0], [1.0, 1.0]),
    ],
)
def test_eawm_singletons_and_tied_rewards_keep_their_selected_base(wer, mos, expected, use_reward_factor):
    weights = QualityWeighting(method="eawm", sync_distributed=False, use_reward_factor=use_reward_factor)(
        torch.tensor(wer), torch.tensor(mos)
    )

    expected = torch.tensor(expected) if use_reward_factor else torch.ones(len(expected))
    torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-6)
    assert torch.isfinite(weights).all()


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_tied_combined_rewards_do_not_require_tied_individual_scores(use_reward_factor):
    weights = QualityWeighting(
        method="eawm", wer_weight=0.5, mos_weight=0.5, sync_distributed=False, use_reward_factor=use_reward_factor
    )(
        torch.tensor([0.0, 0.5, 1.0]), torch.tensor([1.0, 3.0, 5.0])
    )

    torch.testing.assert_close(weights, torch.full((3,), 0.5 if use_reward_factor else 1.0))


def test_eawm_has_no_sigmoid_floor_and_ignores_the_legacy_w_min():
    wer, mos = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 5.0])
    low_floor = QualityWeighting(method="eawm", w_min=0.01, sync_distributed=False)(wer, mos)
    high_floor = QualityWeighting(method="eawm", w_min=0.9, sync_distributed=False)(wer, mos)

    torch.testing.assert_close(low_floor, torch.tensor([0.0, math.e]))
    torch.testing.assert_close(high_floor, low_floor)


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_larger_beta_increases_all_positive_reward_pair_ratios_and_tilted_mean(use_reward_factor):
    rewards = torch.tensor([0.1, 0.4, 0.7, 1.0])
    wer, mos = 1 - rewards, 1 + 4 * rewards
    weights = torch.stack(
        [
            QualityWeighting(
                method="eawm", beta=beta, sync_distributed=False, use_reward_factor=use_reward_factor
            )(wer, mos)
            for beta in (0.1, 0.8, 2.0)
        ]
    )
    ratios = torch.stack([weights[:, j] / weights[:, i] for i in range(4) for j in range(i + 1, 4)], dim=1)
    tilted_mean = (weights * rewards).sum(dim=1) / weights.sum(dim=1)

    assert (ratios[1:] > ratios[:-1]).all()
    assert (tilted_mean[1:] > tilted_mean[:-1]).all()


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_detaches_metadata_and_metrics_and_adds_no_checkpoint_state(use_reward_factor):
    weighting = QualityWeighting(
        method="eawm", sync_distributed=False, use_reward_factor=use_reward_factor
    ).to(dtype=torch.float64)
    wer = torch.tensor([0.1, 0.4, 0.7], requires_grad=True)
    mos = torch.tensor([1.5, 4.2, 3.5], requires_grad=True)

    weights = weighting(wer, mos)

    assert weights.dtype == torch.float32
    assert weights.device == torch.device("cpu")
    assert not weights.requires_grad and weights.grad_fn is None
    assert wer.grad is None and mos.grad is None
    assert list(weighting.parameters()) == []
    assert weighting.state_dict() == {}
    assert all(value.dtype == torch.float32 and not value.requires_grad for value in weighting.last_metrics.values())


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_low_precision_inputs_use_float32_statistics(use_reward_factor):
    weighting = QualityWeighting(method="eawm", sync_distributed=False, use_reward_factor=use_reward_factor)
    wer = torch.tensor([0.1, 0.4, 0.7, 0.2], dtype=torch.float16)
    mos = torch.tensor([1.5, 4.2, 3.5, 4.7], dtype=torch.float16)

    weights = weighting(wer, mos)

    assert weights.dtype == torch.float32
    torch.testing.assert_close(weights, weighting(wer.float(), mos.float()))


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_distributed_unequal_batches_match_one_global_reward_group(monkeypatch, use_reward_factor):
    all_wer = torch.tensor([0.1, 0.4, 0.7, 0.2, 0.8])
    all_mos = torch.tensor([1.5, 4.2, 3.5, 4.7, 2.5])
    options = {
        "method": "eawm", "wer_weight": 0.35, "mos_weight": 0.65, "beta": 0.7,
        "use_reward_factor": use_reward_factor,
    }
    reference = QualityWeighting(**options, sync_distributed=False)
    expected = reference(all_wer, all_mos)
    sizes = [2, 3]
    scores = torch.stack((1 - all_wer, (all_mos - 1) / 4), dim=1)
    rank_scores = [scores[:2], scores[2:]]
    active_rank, calls = {"value": 0}, []

    def gather(outputs, value):
        rank = active_rank["value"]
        assert not value.requires_grad
        if value.dtype == torch.long:
            assert value.tolist() == [sizes[rank]]
            for output, size in zip(outputs, sizes):
                output.fill_(size)
            calls.append((rank, "sizes"))
        else:
            assert value.shape == (3, 2)
            torch.testing.assert_close(value[: sizes[rank]], rank_scores[rank])
            assert value[sizes[rank] :].count_nonzero() == 0
            for output, rank_value in zip(outputs, rank_scores):
                output.zero_()
                output[: rank_value.shape[0]].copy_(rank_value)
            calls.append((rank, "scores"))

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: active_rank["value"])
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    for rank, batch_slice in enumerate((slice(0, 2), slice(2, 5))):
        active_rank["value"] = rank
        weighting = QualityWeighting(**options)
        actual = weighting(all_wer[batch_slice], all_mos[batch_slice])
        torch.testing.assert_close(actual, expected[batch_slice])
        torch.testing.assert_close(weighting.last_metrics["reward_mean"], reference.last_metrics["reward_mean"])
        torch.testing.assert_close(weighting.last_metrics["weight_mean"], reference.last_metrics["weight_mean"])
    assert calls == [(0, "sizes"), (0, "scores"), (1, "sizes"), (1, "scores")]


def test_eawm_local_statistics_do_not_gather_scores(monkeypatch):
    def unexpected_gather(*args, **kwargs):
        pytest.fail("local EAWM statistics must not gather scores")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_gather", unexpected_gather)

    weights = QualityWeighting(method="eawm", sync_distributed=False)(torch.tensor([0.2]), torch.tensor([4.0]))

    torch.testing.assert_close(weights, torch.tensor([0.77]))


def test_eawm_reports_fp32_overflow_instead_of_clipping_or_normalizing():
    weighting = QualityWeighting(method="eawm", beta=1000.0, sync_distributed=False)

    with pytest.raises(FloatingPointError, match="beta|overflow|finite|FP32"):
        weighting(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 5.0]))


def test_eawm_log_space_avoids_intermediate_overflow_for_representable_final_weights():
    # A tiny mixture coefficient gives r~1e-38. beta*A~100 overflows exp
    # in FP32, while r*exp(beta*A) remains about 2.7e5 and is representable.
    weighting = QualityWeighting(method="eawm", wer_weight=1e-38, mos_weight=1.0, beta=2e34, sync_distributed=False)

    weights = weighting(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 1.0]))

    assert torch.isfinite(weights).all()
    assert 1e4 < weights[0] < 1e6
    assert weights[1] == 0.0


def test_eawm_keeps_representable_huge_weights_and_their_mean_finite():
    weighting = QualityWeighting(method="eawm", beta=89.0, sync_distributed=False)

    weights = weighting(torch.tensor([1.0, 1.0, 0.5, 0.5]), torch.tensor([1.0, 1.0, 3.0, 3.0]))

    expected = 0.5 * math.exp(89.0)
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights, torch.tensor([0.0, 0.0, expected, expected]), rtol=1e-5, atol=0.0)
    assert torch.isfinite(weighting.last_metrics["weight_mean"])
    torch.testing.assert_close(weighting.last_metrics["weight_mean"], torch.tensor(expected / 2), rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_eawm_neutral_advantages_remain_finite_for_a_huge_finite_beta(use_reward_factor):
    weighting = QualityWeighting(
        method="eawm", beta=1e300, sync_distributed=False, use_reward_factor=use_reward_factor
    )

    weights = weighting(torch.tensor([0.2, 0.2]), torch.tensor([4.0, 4.0]))

    torch.testing.assert_close(weights, torch.full((2,), 0.77 if use_reward_factor else 1.0))


def test_default_reward_factor_matches_explicit_true_bit_for_bit():
    wer, mos = torch.tensor([1.0, 0.2, 0.0]), torch.tensor([1.0, 4.0, 5.0])
    default = QualityWeighting(method="eawm", sync_distributed=False)
    explicit = QualityWeighting(method="eawm", sync_distributed=False, use_reward_factor=True)

    assert default.use_reward_factor is True
    assert torch.equal(default(wer, mos), explicit(wer, mos))


def test_disabling_reward_factor_preserves_score_dependent_advantages():
    weighting = QualityWeighting(method="eawm", sync_distributed=False, use_reward_factor=False)

    distinct = weighting(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 5.0]))
    torch.testing.assert_close(distinct, torch.tensor([1 / math.e, math.e]))
    assert weighting.last_metrics["reward_mean"].item() == pytest.approx(0.5)
    assert weighting.last_metrics["reward_std"].item() == pytest.approx(0.5)
    tied = weighting(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0]))
    assert torch.equal(tied, torch.ones(2))


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_reward_exponent_uses_normalized_clipped_mixed_reward_and_independent_base(use_reward_factor):
    weighting = QualityWeighting(
        method="eawm", exponential_input="reward", use_reward_factor=use_reward_factor,
        wer_weight=0.25, mos_weight=0.75, beta=1.5, sync_distributed=False,
    )

    weights = weighting(torch.tensor([2.0, 0.5, 0.25, -2.0]), torch.tensor([-3.0, 3.0, 2.0, 9.0]))

    rewards = [0.0, 0.5, 0.375, 1.0]
    expected = [(reward if use_reward_factor else 1.0) * math.exp(1.5 * reward) for reward in rewards]
    torch.testing.assert_close(weights, torch.tensor(expected), atol=1e-6, rtol=2e-6)
    assert weights[0] == (0.0 if use_reward_factor else 1.0)


@pytest.mark.parametrize("use_reward_factor", [True, False])
def test_reward_exponent_does_not_treat_positive_singletons_or_ties_as_neutral(use_reward_factor):
    weighting = QualityWeighting(
        method="eawm", exponential_input="reward", use_reward_factor=use_reward_factor, sync_distributed=False
    )

    singleton = weighting(torch.tensor([0.2]), torch.tensor([4.0]))
    tied = weighting(torch.tensor([0.2, 0.2]), torch.tensor([4.0, 4.0]))
    all_zero = weighting(torch.ones(2), torch.ones(2))

    expected = (0.77 if use_reward_factor else 1.0) * math.exp(0.77)
    torch.testing.assert_close(singleton, torch.tensor([expected]))
    torch.testing.assert_close(tied, torch.full((2,), expected))
    torch.testing.assert_close(all_zero, torch.full((2,), 0.0 if use_reward_factor else 1.0))


def test_reward_exponent_weights_are_batch_independent_and_keep_fp32_detached_scores():
    weighting = QualityWeighting(
        method="eawm", exponential_input="reward", use_reward_factor=False, sync_distributed=False
    ).to(dtype=torch.float64)
    wer = torch.tensor([0.1, 0.4, 0.7], requires_grad=True)
    mos = torch.tensor([1.5, 4.2, 3.5], requires_grad=True)

    together = weighting(wer, mos)
    separate = torch.cat([weighting(wer[index:index + 1], mos[index:index + 1]) for index in range(3)])

    assert torch.equal(together, separate)
    assert together.dtype == torch.float32
    assert not together.requires_grad and together.grad_fn is None
    assert wer.grad is None and mos.grad is None
    assert all(value.dtype == torch.float32 and not value.requires_grad for value in weighting.last_metrics.values())


def test_default_exponential_input_preserves_explicit_advantage_weights_bit_for_bit():
    wer, mos = torch.tensor([1.0, 0.2, 0.0]), torch.tensor([1.0, 4.0, 5.0])
    options = {"method": "eawm", "sync_distributed": False}
    default = QualityWeighting(**options)
    explicit = QualityWeighting(**options, exponential_input="advantage")

    assert default.exponential_input == "advantage"
    assert torch.equal(default(wer, mos), explicit(wer, mos))


def test_pawm_is_bit_identical_with_either_valid_reward_factor_flag():
    wer, mos = torch.tensor([1.0, 0.5, 0.25, 0.0]), torch.tensor([1.0, 3.0, 2.0, 5.0])
    options = {"method": "pawm", "wer_weight": 0.25, "mos_weight": 0.75, "beta": 1.5, "sync_distributed": False}
    expected = QualityWeighting(**options)(wer, mos)

    assert torch.equal(expected, QualityWeighting(**options, use_reward_factor=True)(wer, mos))
    assert torch.equal(expected, QualityWeighting(**options, use_reward_factor=False)(wer, mos))


def test_pawm_ignores_valid_exponential_input_choices():
    wer, mos = torch.tensor([1.0, 0.5, 0.25, 0.0]), torch.tensor([1.0, 3.0, 2.0, 5.0])
    options = {"method": "pawm", "sync_distributed": False}
    default = QualityWeighting(**options)(wer, mos)

    assert torch.equal(default, QualityWeighting(**options, exponential_input="advantage")(wer, mos))
    assert torch.equal(default, QualityWeighting(**options, exponential_input="reward")(wer, mos))


@pytest.mark.parametrize(
    "method,use_reward_factor,exponential_input",
    [
        ("pawm", True, "advantage"),
        ("eawm", True, "advantage"),
        ("eawm", False, "advantage"),
        ("eawm", True, "reward"),
        ("eawm", False, "reward"),
    ],
)
def test_legacy_alpha_and_canonical_beta_produce_identical_weights(method, use_reward_factor, exponential_input):
    wer, mos = torch.tensor([1.0, 0.2, 0.0]), torch.tensor([1.0, 4.0, 5.0])
    options = {
        "method": method, "use_reward_factor": use_reward_factor,
        "exponential_input": exponential_input, "sync_distributed": False,
    }
    canonical = QualityWeighting(**options, beta=2.5)
    legacy = QualityWeighting(**options, alpha=2.5)

    assert canonical.beta == legacy.beta == 2.5
    assert torch.equal(canonical(wer, mos), legacy(wer, mos))


@pytest.mark.parametrize("exponential_input", ["raw", "Reward", None])
def test_unknown_exponential_inputs_are_rejected(exponential_input):
    with pytest.raises(ValueError, match="exponential_input"):
        QualityWeighting(method="eawm", exponential_input=exponential_input)


@pytest.mark.parametrize("use_reward_factor", [0, "false", None])
def test_reward_factor_flag_requires_a_boolean(use_reward_factor):
    with pytest.raises(ValueError, match="use_reward_factor"):
        QualityWeighting(method="eawm", use_reward_factor=use_reward_factor)


@pytest.mark.parametrize("method", ["unknown", "EAWM", "", None])
def test_unknown_weighting_methods_are_rejected(method):
    with pytest.raises(ValueError, match="method"):
        QualityWeighting(method=method)


@pytest.mark.parametrize("beta", [0.0, -1.0, float("nan"), float("inf")])
def test_eawm_requires_a_finite_positive_beta(beta):
    with pytest.raises(ValueError, match="beta"):
        QualityWeighting(method="eawm", beta=beta)

import io
import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.quality_weighting import QualityWeighting


def test_weights_follow_normalization_mixing_and_population_advantage_formula():
    weighting = QualityWeighting(gamma_init=0.25, alpha=1.5, sync_distributed=False)

    # Normalized score pairs are (0, 0), (.5, .5), (.75, .25), (1, 1).
    # At gamma=.25 this gives rewards [0, .5, .375, 1], mean .46875,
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
    weighting = QualityWeighting(gamma_init=0.8, sync_distributed=False)

    weights = weighting(
        torch.tensor([-2.0, 0.0, 1.0, 9.0]),
        torch.tensor([-3.0, 1.0, 5.0, 20.0]),
    )

    # Clipping produces two rewards of .8 and two of .2, hence A=+/-1.
    assert torch.allclose(weights, torch.tensor([0.78484686, 0.78484686, 0.41515314, 0.41515314]))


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
        # Distinct metrics can cancel into tied combined rewards at gamma=.5.
        ([0.0, 0.5, 1.0], [1.0, 3.0, 5.0]),
    ],
)
def test_singletons_and_tied_rewards_have_neutral_weights_and_finite_gradients(wer, mos):
    weighting = QualityWeighting(sync_distributed=False)

    weights = weighting(torch.tensor(wer), torch.tensor(mos))
    weights.sum().backward()

    assert torch.allclose(weights, torch.full_like(weights, 0.6))
    assert weighting.gamma_logit.grad is not None
    assert torch.isfinite(weighting.gamma_logit.grad)
    assert weighting.gamma_logit.grad.item() == pytest.approx(0.0, abs=1e-5)


def test_gamma_is_owned_by_optimizer_and_learns_from_loss():
    weighting = QualityWeighting(sync_distributed=False)
    optimizer = torch.optim.SGD(weighting.parameters(), lr=0.1)
    assert any(parameter is weighting.gamma_logit for group in optimizer.param_groups for parameter in group["params"])
    initial_gamma = weighting.gamma.detach().clone()

    weights = weighting(
        torch.tensor([0.1, 0.4, 0.7, 0.2]),
        torch.tensor([1.5, 4.2, 3.5, 4.7]),
    )
    # Distinct flow errors couple reconstruction training to the metric mixture.
    loss = (weights * torch.tensor([3.0, 0.2, 1.7, 0.8])).mean()
    loss.backward()

    assert weighting.gamma_logit.grad is not None
    assert torch.isfinite(weighting.gamma_logit.grad)
    assert weighting.gamma_logit.grad.abs().item() > 1e-5
    optimizer.step()
    assert not torch.equal(initial_gamma, weighting.gamma.detach())


def test_gamma_gradient_includes_reward_normalization():
    weighting = QualityWeighting(sync_distributed=False)
    wer = torch.tensor([0.1, 0.4, 0.7, 0.2])
    mos = torch.tensor([1.5, 4.2, 3.5, 4.7])
    errors = torch.tensor([3.0, 0.2, 1.7, 0.8])

    (weighting(wer, mos) * errors).mean().backward()
    analytical_gradient = weighting.gamma_logit.grad.item()
    delta = 1e-3
    with torch.no_grad():
        weighting.gamma_logit.add_(delta)
        upper_loss = (weighting(wer, mos) * errors).mean().item()
        weighting.gamma_logit.sub_(2.0 * delta)
        lower_loss = (weighting(wer, mos) * errors).mean().item()
    numerical_gradient = (upper_loss - lower_loss) / (2.0 * delta)

    assert analytical_gradient == pytest.approx(numerical_gradient, rel=2e-3, abs=5e-5)


def test_checkpoint_restores_learned_mixture_and_weights():
    weighting = QualityWeighting(gamma_init=0.25, sync_distributed=False)
    with torch.no_grad():
        weighting.gamma_logit.add_(0.7)
    wer = torch.tensor([0.1, 0.4, 0.7, 0.2])
    mos = torch.tensor([1.5, 4.2, 3.5, 4.7])
    checkpoint = io.BytesIO()
    torch.save(weighting.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = QualityWeighting(sync_distributed=False)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))

    assert torch.equal(restored.gamma, weighting.gamma)
    assert torch.equal(restored(wer, mos), weighting(wer, mos))


@pytest.mark.parametrize("logit", [-1000.0, 1000.0])
def test_gamma_stays_numerically_inside_open_unit_interval(logit):
    weighting = QualityWeighting(sync_distributed=False)
    with torch.no_grad():
        weighting.gamma_logit.fill_(logit)

    assert 0.0 < weighting.gamma.item() < 1.0


def test_low_precision_inputs_use_float32_statistics():
    weighting = QualityWeighting(sync_distributed=False)
    wer = torch.tensor([0.1, 0.4, 0.7, 0.2], dtype=torch.float16)
    mos = torch.tensor([1.5, 4.2, 3.5, 4.7], dtype=torch.float16)

    weights = weighting(wer, mos)

    assert weights.dtype == torch.float32
    assert torch.equal(weights, weighting(wer.float(), mos.float()))


def test_distributed_unequal_batches_match_global_weights_and_gamma_gradients(monkeypatch):
    all_wer = torch.tensor([0.1, 0.4, 0.7, 0.2, 0.8])
    all_mos = torch.tensor([1.5, 4.2, 3.5, 4.7, 2.5])
    errors = torch.tensor([3.0, 0.2, 1.7, 0.8, 2.2])
    reference = QualityWeighting(gamma_init=0.35, sync_distributed=False)
    global_weights = reference(all_wer, all_mos)
    (global_weights * errors).sum().backward()
    expected_gamma_gradient = reference.gamma_logit.grad.clone()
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
    rank_gradients = []
    for rank, batch_slice in enumerate((slice(0, 2), slice(2, 5))):
        active_rank["value"] = rank
        weighting = QualityWeighting(gamma_init=0.35)
        local_weights = weighting(all_wer[batch_slice], all_mos[batch_slice])
        assert torch.allclose(local_weights, global_weights.detach()[batch_slice])
        (local_weights * errors[batch_slice]).sum().backward()
        rank_gradients.append(weighting.gamma_logit.grad)

    # Sum partial losses to compare the same global objective; averaging rank
    # means would change sample weighting when the two local sizes differ.
    assert torch.allclose(sum(rank_gradients), expected_gamma_gradient, atol=1e-6)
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
        ("alpha", 0.0),
        ("alpha", -1.0),
        ("gamma_init", 0.0),
        ("gamma_init", 1.0),
        ("eps", 0.0),
        ("eps", -1e-6),
    ]
    + [
        (parameter, value)
        for parameter in ("w_min", "alpha", "gamma_init", "eps")
        for value in (float("nan"), float("inf"))
    ],
)
def test_invalid_configuration_is_rejected(parameter, value):
    with pytest.raises(ValueError):
        QualityWeighting(**{parameter: value})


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

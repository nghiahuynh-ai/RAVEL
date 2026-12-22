from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from test_eawm_pretraining import build_eawm_model
from test_quality_pretraining import training_batch
from torch.utils.data import RandomSampler, SequentialSampler

from momovoice.data.reward_sampler import RewardStratifiedSampler
from momovoice.models.components.quality_weighting import QualityWeighting


@pytest.mark.parametrize("step,gamma", [(0, 1), (50000, 2), (100000, 3), (150000, 3)])
def test_competition_preserves_per_sample_weight_and_sharpens_odds(step, gamma):
    options = {"method": "eawm", "separate_rewards": True}
    weighting = QualityWeighting(**options, competition_gamma=3, competition_ramp_steps=100000)
    wer, mos = [0, 0.7, 0.2, 1, 0, 1], [2.2, 5, 4.2, 1, 1, 5]
    raw = QualityWeighting(**options)(wer, mos)
    actual = weighting(wer, mos, step=step)
    powers = raw.pow(gamma)
    expected = raw.sum(1, keepdim=True) * powers / powers.sum(1, keepdim=True).clamp_min(1e-12)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(1), raw.sum(1))
    assert weighting.last_metrics["competition_gamma"] == gamma
    assert actual[3].count_nonzero() == 0
    if step == 0:
        assert torch.equal(actual, raw)


def test_competition_handles_large_and_tied_weights_without_cubing_raw_values():
    weights = torch.tensor([[3e38, 3e38], [1e20, 2e20], [1e-30, 0]])
    actual = QualityWeighting._compete(weights, 3)
    torch.testing.assert_close(
        actual, torch.tensor([[3e38, 3e38], [1e20 / 3, 8e20 / 3], [1e-30, 0]]), atol=0, rtol=1e-6
    )


@pytest.mark.parametrize(
    "options",
    [
        {"competition_gamma": 0.5},
        {"competition_gamma": float("nan")},
        {"competition_ramp_steps": -1},
        {"competition_gamma": 3, "reward_experts": {"wer": False}},
    ],
)
def test_rejects_invalid_competition(options):
    with pytest.raises(ValueError, match="competition|both RW-Route"):
        QualityWeighting(method="eawm", separate_rewards=True, **options)


def test_optimizer_step_controls_weights_in_training_only():
    model = build_eawm_model(
        rw_route={"enabled": True},
        quality_weighting={"enabled": True, "method": "eawm", "competition_gamma": 3, "competition_ramp_steps": 10},
    )
    model._trainer = SimpleNamespace(global_step=5)
    batch = training_batch()
    loss = model.get_losses(batch)["diff_loss"]
    loss.backward()
    assert model.quality_weighting.last_metrics["competition_gamma"] == 2
    for head in (model.generator.estimator.proj_out, model.generator.estimator.proj_out_quality):
        assert head.weight.grad.abs().sum() > 0
    model.eval()
    del batch["wer"], batch["mos"]
    assert torch.isfinite(model.get_losses(batch)["diff_loss"])


def experiment(sampling):
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        name = f"emilia-20k-competitive-weighting-{sampling}"
        config = compose(config_name="train", overrides=[f"experiment={name}"])
        assert config.run_name == name
        return config


def scored_data(tmp_path, scores):
    train = tmp_path / "train.txt"
    valid = tmp_path / "valid.txt"
    train.write_text("".join(f"{i}.wav|s.npy|v.npy|text|{wer}|{mos}\n" for i, (wer, mos) in enumerate(scores)))
    valid.write_text("val.wav|s.npy|v.npy|text\n")
    return str(train), str(valid)


# The top reward in each column has ties, including all zero-WER items.
GROUPS = [(0, 5), (0, 1), (1, 5), (0.5, 3)]


def test_presets_differ_only_in_training_sampler(tmp_path):
    shuffled, stratified = experiment("shuffled"), experiment("stratified")
    assert shuffled.model == stratified.model and shuffled.trainer == stratified.trainer
    assert shuffled.model.quality_weighting.competition_gamma == 3
    assert shuffled.model.quality_weighting.competition_ramp_steps == 100000
    assert shuffled.trainer.max_steps == 1000000
    train, valid = scored_data(tmp_path, (GROUPS + [GROUPS[-1]]) * 20)
    for cfg, sampler_type in [(shuffled, RandomSampler), (stratified, RewardStratifiedSampler)]:
        data = instantiate(cfg.data, train_filelist_path=train, valid_filelist_path=valid)
        data.setup()
        sampler = data.train_dataloader().sampler
        assert isinstance(sampler, sampler_type)
        assert isinstance(data.val_dataloader().sampler, SequentialSampler)
    assert sampler.counts.tolist() == [5, 3, 3, 1]


def test_global_strata_sharded_across_ranks_and_reshuffled_each_epoch(tmp_path):
    scores = (GROUPS + [GROUPS[-1]]) * 20 + [GROUPS[-1]]
    train, valid = scored_data(tmp_path, scores)
    data = instantiate(
        experiment("stratified").data, train_filelist_path=train, valid_filelist_path=valid, batch_size=10
    )
    data.setup()
    samplers = []
    for rank in range(2):
        data.trainer = SimpleNamespace(world_size=2, global_rank=rank)
        samplers.append(data.train_dataloader().sampler)
    left, right = map(list, samplers)
    assert len(left) == len(right) == 51
    for start in range(0, 50, 10):
        batch = left[start : start + 10] + right[start : start + 10]
        assert len(set(batch)) == 20
        pairs = [tuple(map(float, data.trainset.metadata[i][4:])) for i in batch]
        assert [pairs.count(group) for group in GROUPS] == [8, 5, 5, 2]
    assert {tuple(map(float, data.trainset.metadata[i][4:])) for i in (left[-1], right[-1])} == set(GROUPS[1:3])
    assert list(samplers[0]) == left
    samplers[0].set_epoch(1)
    assert list(samplers[0]) != left


def test_missing_strata_and_missing_scores(tmp_path):
    train, valid = scored_data(tmp_path, [(0, 5)] * 29)
    data = instantiate(experiment("stratified").data, train_filelist_path=train, valid_filelist_path=valid)
    data.setup()
    sampler = data.train_dataloader().sampler
    assert sampler.counts.tolist() == [12, 0, 0, 0]
    assert len(set(list(sampler)[:12])) == 12
    data.trainset.metadata[0][4] = ""
    with pytest.raises(ValueError, match="WER and MOS"):
        data.train_dataloader()

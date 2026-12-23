import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from test_eawm_pretraining import TRAINING_MODES
from test_quality_pretraining import GENERATOR_PARAMS, training_batch
from test_rw_route import PROJECT_ROOT, route_model
from torch.utils.data import RandomSampler

SPLIT = {"enabled": True, "split_batch": True}


def test_random_split_preset_keeps_full_batch_eawm_and_drops_only_incomplete_training_batches():
    with initialize_config_dir(version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")):
        cfg = compose(config_name="train", overrides=["experiment=emilia-20k-ravel-random-batch-split"])
        original = compose(config_name="train", overrides=["experiment=emilia-20k"])
    assert cfg.model.quality_weighting == original.model.quality_weighting
    assert cfg.model.generator == original.model.generator
    assert cfg.model.rw_route.split_batch and not original.model.rw_route.split_batch
    assert cfg.model.rw_route.ncl_lambda == 0
    data = instantiate(cfg.data)
    data.trainset = data.validset = range(25)
    train = data.train_dataloader()
    assert isinstance(train.sampler, RandomSampler)
    assert [len(batch) for batch in train.batch_sampler] == [12, 12]
    assert [len(batch) for batch in data.val_dataloader().batch_sampler] == [12, 12, 1]


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("depth", [0, 1])
def test_shared_pass_and_disjoint_head_gradients_match_full_batch_slices(mode, schedule, depth, monkeypatch):
    torch.manual_seed(82)
    model = route_model(
        mode,
        schedule,
        rw_route=SPLIT,
        generator={**GENERATOR_PARAMS, "num_intel_layers": depth, "num_nat_layers": depth},
    )
    net = model.generator.estimator
    with torch.no_grad():
        for projection in (net.proj_out, net.proj_out_quality):
            projection.weight.normal_(std=0.1)
        for blocks in net.head_blocks.values():
            for block in blocks:
                block.attn_norm.linear.weight.normal_(std=0.1)
    batch = training_batch()
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    shared, sizes, captured = [], [], {}

    def capture_heads(module, args, kwargs, outputs):
        captured.update(args=args, kwargs=kwargs, outputs=outputs)

    handles = [
        net.norm_out.register_forward_hook(lambda _, args, output: shared.append(output)),
        net.register_forward_hook(capture_heads, with_kwargs=True),
        *[
            module.register_forward_pre_hook(lambda _, args: sizes.append(args[0].shape[0]))
            for module in (net.proj_out, net.proj_out_quality, *net.head_blocks["intel"], *net.head_blocks["nat"])
        ],
    ]
    try:
        loss = model.get_losses(batch)["diff_loss"]
    finally:
        for handle in handles:
            handle.remove()

    assert len(shared) == 1 and shared[0].size(0) == 4
    assert sizes == [2] * (2 + 2 * depth)
    rows = captured["kwargs"].pop("head_indices")
    assert torch.cat(rows).sort().values.tolist() == [0, 1, 2, 3]
    with torch.no_grad():
        full = net(*captured["args"], **captured["kwargs"])
    weights = model.quality_weighting(batch["wer"], batch["mos"])
    mask = captured["args"][1]
    expected = 0
    for i, output in enumerate(captured["outputs"]):
        idx = rows[i]
        torch.testing.assert_close(output, full[i][idx])
        grad = torch.autograd.grad(output.sum(), shared[0], retain_graph=True)[0]
        assert grad[rows[1 - i]].count_nonzero() == 0
        assert (grad[idx].abs().sum((1, 2)) > 0).all()
        error = (full[i][idx] - batch["y"][idx]).square() * mask[idx]
        expected += (error.sum((1, 2)) * weights[idx, i]).sum() / (mask[idx].sum() * error.size(1))
    torch.testing.assert_close(loss, expected)
    shared[0].retain_grad()
    loss.backward()
    assert (shared[0].grad.abs().sum((1, 2)) > 0).all()
    for param in (net.input_proj.weight, net.proj_out.weight, net.proj_out_quality.weight):
        assert param.grad.abs().sum() > 0


def test_partition_is_random_reproducible_and_independent_of_reward_values():
    flow = route_model(rw_route=SPLIT).generator
    x = torch.randn(12, 3, 8)
    weights = torch.rand(12, 2)

    def partition(values):
        return torch.cat(flow._training_reward_kwargs(None, values, x)["head_indices"])

    torch.manual_seed(11)
    first = partition(weights)
    assert not torch.equal(first[:6].sort().values, partition(weights)[:6].sort().values)
    torch.manual_seed(11)
    assert torch.equal(first, partition(weights.flip(1)))


@pytest.mark.parametrize("size", [1, 3])
def test_split_requires_even_training_batches_but_validation_keeps_every_sample(size):
    split = route_model(rw_route=SPLIT).generator
    baseline = route_model().generator
    baseline.load_state_dict(split.state_dict(), strict=True)
    x = torch.randn(size, 3, 4)
    mask = torch.ones(size, 1, 4)
    cond = torch.randn(size, split.estimator.input_proj.in_channels - 3, 4)
    with pytest.raises(ValueError, match="even per-device"):
        split.compute_loss(x, mask, cond, sample_weights=torch.ones(size, 2))
    split.eval()
    baseline.eval()
    torch.manual_seed(11)
    actual = split.compute_loss(x, mask, cond)
    torch.manual_seed(11)
    torch.testing.assert_close(actual, baseline.compute_loss(x, mask, cond))
    assert split.last_route_metrics == {}


def test_split_flag_requires_boolean():
    with pytest.raises(TypeError, match="split_batch"):
        route_model(rw_route={**SPLIT, "split_batch": "true"})


@pytest.mark.parametrize(
    "options",
    [
        {"enabled": False},
        {"experts": {"wer": False}},
        {"ncl_lambda": 0.5},
    ],
)
def test_split_rejects_incompatible_configs(options):
    with pytest.raises(ValueError, match="split_batch"):
        route_model(rw_route={**SPLIT, **options})

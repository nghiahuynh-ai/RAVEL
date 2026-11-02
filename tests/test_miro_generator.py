import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.generator import Generator, RewardTokenEmbedding  # noqa: E402


def _generator(**kwargs):
    options = dict(
        in_channels=7,
        out_channels=3,
        model_dim=16,
        num_layers=2,
        num_heads=2,
        head_dim=8,
        ff_mult=1,
        dropout=0.0,
        reward_num_bins=64,
    )
    options.update(kwargs)
    torch.manual_seed(182)
    model = Generator(**options)
    # A fresh DiT deliberately predicts zero. Activate its learned paths so
    # these checks detect reward-dependent predictions and attention leakage.
    with torch.no_grad():
        model.proj_out.weight.normal_(std=0.15)
        model.norm_out.linear.weight.normal_(std=0.03)
        for block in model.transformer_blocks:
            block.attn_norm.linear.weight.normal_(std=0.08)
    return model


def _inputs(batch=2, length=11, local=False):
    torch.manual_seed(24)
    x, cond = torch.randn(batch, 3, length), torch.randn(batch, 4, length)
    mask = torch.ones(batch, 1, length)
    times = torch.rand(batch, length) if local else torch.rand(batch)
    bins = torch.tensor([[3, 52]]).expand(batch, -1).clone()
    return x, mask, times, cond, bins


def test_reward_bins_use_unit_scale_sinusoidal_features():
    embedding = RewardTokenEmbedding(16)
    captured = {}
    handle = embedding.projection[0].register_forward_pre_hook(
        lambda _, args: captured.update(encoded=args[0].detach())
    )
    bins = torch.tensor([0, 1, 63])
    try:
        embedding(bins)
    finally:
        handle.remove()

    torch.testing.assert_close(captured["encoded"][:, 0], bins.float().sin())
    torch.testing.assert_close(captured["encoded"][:, 128], bins.float().cos())


@pytest.mark.parametrize("metric", [0, 1])
@pytest.mark.parametrize("local", [False, True])
def test_each_reward_changes_velocity_through_attention_tokens(metric, local):
    model = _generator(local_time_conditioning=local).eval()
    x, mask, times, cond, bins = _inputs(local=local)
    captured = {}

    def capture_prefix(_, args, kwargs):
        captured["tokens"] = args[0][:, :2].detach().clone()
        captured["mask"] = kwargs["mask"].detach().clone()
        captured["time_shape"] = args[1].shape

    handle = model.transformer_blocks[0].register_forward_pre_hook(capture_prefix, with_kwargs=True)
    try:
        baseline = model(x, mask, times, cond=cond, reward_bins=bins)
    finally:
        handle.remove()
    expected_tokens = torch.stack([module(bins[:, i]) for i, module in enumerate(model.reward_embeddings)], dim=1)
    torch.testing.assert_close(captured["tokens"], expected_tokens)
    assert captured["mask"].shape == (x.shape[0], x.shape[-1] + 2)
    assert captured["mask"][:, :2].all()
    assert captured["time_shape"] == ((2, 13, 16) if local else (2, 16))

    changed_bins = bins.clone()
    changed_bins[:, metric] = 63 - changed_bins[:, metric]
    changed = model(x, mask, times, cond=cond, reward_bins=changed_bins)

    assert baseline.shape == x.shape
    assert not torch.allclose(baseline, changed, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("checkpoint_activations", [False, True])
def test_both_reward_embeddings_receive_training_gradients(checkpoint_activations):
    model = _generator(checkpoint_activations=checkpoint_activations)
    x, mask, times, cond, bins = _inputs()

    model(x, mask, times, cond=cond, reward_bins=bins).square().mean().backward()

    for embedding in model.reward_embeddings:
        assert embedding.projection[0].weight.grad.abs().sum() > 0
        assert embedding.metric_identity.grad.abs().sum() > 0
        assert all(torch.isfinite(parameter.grad).all() for parameter in embedding.parameters())


@pytest.mark.parametrize("use_conv_pos_emb", [False, True])
@pytest.mark.parametrize("local", [False, True])
def test_reward_windows_match_independent_chunks_without_cross_window_leakage(use_conv_pos_emb, local):
    model = _generator(
        use_conv_pos_emb=use_conv_pos_emb,
        local_time_conditioning=local,
        spk_emb_dim=3,
        style_emb_dim=2,
    ).eval()
    x, mask, times, cond, bins = _inputs(batch=3, local=local)
    mask[1, :, 6:] = 0
    mask[2] = 0
    speaker, style = torch.randn(3, 3), torch.randn(3, 2)
    kwargs = dict(spk_vectors=speaker, style_vectors=style, reward_bins=bins)

    output = model(x, mask, times, cond=cond, window_size=4, **kwargs)
    independent = torch.cat(
        [
            model(
                x[:, :, start:start + 4],
                mask[:, :, start:start + 4],
                times[:, start:start + 4] if local else times,
                cond=cond[:, :, start:start + 4],
                **kwargs,
            )
            for start in range(0, x.shape[-1], 4)
        ],
        dim=-1,
    )
    torch.testing.assert_close(output, independent, atol=1e-6, rtol=1e-5)
    assert torch.isfinite(output).all()
    assert output[1, :, 6:].count_nonzero() == 0
    assert output[2].count_nonzero() == 0

    changed_x, changed_cond, changed_times = x.clone(), cond.clone(), times.clone()
    changed_x[:, :, :4] += 5
    changed_cond[:, :, :4] -= 4
    if local:
        changed_times[:, :4] = 1 - changed_times[:, :4]
    changed = model(changed_x, mask, changed_times, cond=changed_cond, window_size=4, **kwargs)
    assert not torch.allclose(output[0, :, :4], changed[0, :, :4])
    torch.testing.assert_close(output[:, :, 4:], changed[:, :, 4:])


def test_reward_prefix_keeps_causal_predictions_independent_of_future_frames_and_times():
    model = _generator(local_time_conditioning=True).eval()
    x, mask, times, cond, bins = _inputs(batch=1)
    times = torch.rand(1, x.shape[-1])
    output = model(x, mask, times, cond=cond, reward_bins=bins, causal=True)
    changed_x, changed_cond, changed_times = x.clone(), cond.clone(), times.clone()
    changed_x[:, :, 5:] += 5
    changed_cond[:, :, 5:] -= 7
    changed_times[:, 5:] = 1 - times[:, 5:]

    changed = model(changed_x, mask, changed_times, cond=changed_cond, reward_bins=bins, causal=True)

    torch.testing.assert_close(output[:, :, :5], changed[:, :, :5])
    assert not torch.allclose(output[:, :, 5:], changed[:, :, 5:])


def test_windowed_reward_tokens_backpropagate_with_activation_checkpointing():
    model = _generator(local_time_conditioning=True, checkpoint_activations=True)
    x, mask, times, cond, bins = _inputs(local=True)

    model(x, mask, times, cond=cond, window_size=4, reward_bins=bins).square().mean().backward()

    for embedding in model.reward_embeddings:
        assert embedding.projection[0].weight.grad.abs().sum() > 0
        assert all(torch.isfinite(parameter.grad).all() for parameter in embedding.parameters())


@pytest.mark.parametrize("times", [torch.tensor(0.3), torch.tensor([0.3])])
def test_windowed_rewards_support_broadcast_times_and_an_omitted_mask(times):
    model = _generator().eval()
    x, mask, _, cond, bins = _inputs()

    without_mask = model(x, None, times, cond=cond, window_size=4, reward_bins=bins)
    with_mask = model(x, mask, times, cond=cond, window_size=4, reward_bins=bins)

    torch.testing.assert_close(without_mask, with_mask)


def test_padding_cannot_change_valid_frames_and_stays_zero():
    model = _generator(local_time_conditioning=True).eval()
    x, mask, times, cond, bins = _inputs(local=True)
    mask[1, :, 4:] = 0
    output = model(x, mask, times, cond=cond, reward_bins=bins)
    changed_x, changed_cond, changed_times = x.clone(), cond.clone(), times.clone()
    changed_x[1, :, 4:] += 50
    changed_cond[1, :, 4:] -= 40
    changed_times[1, 4:] += 20

    changed = model(changed_x, mask, changed_times, cond=changed_cond, reward_bins=bins)

    torch.testing.assert_close(output, changed)
    assert changed[1, :, 4:].count_nonzero() == 0


def test_disabled_reward_path_adds_no_parameters_and_preserves_legacy_calls():
    torch.manual_seed(3)
    implicit = Generator(7, 3, model_dim=16, num_layers=1, num_heads=2, head_dim=8, dropout=0.0)
    torch.manual_seed(3)
    explicit = Generator(7, 3, model_dim=16, num_layers=1, num_heads=2, head_dim=8, dropout=0.0, reward_num_bins=0)
    assert not any("reward" in name for name in implicit.state_dict())
    assert implicit.state_dict().keys() == explicit.state_dict().keys()
    for name, parameter in implicit.state_dict().items():
        assert torch.equal(parameter, explicit.state_dict()[name])
    x, mask, times, cond, _ = _inputs()
    torch.testing.assert_close(implicit(x, mask, times, cond=cond), explicit(x, mask, times, cond=cond))


@pytest.mark.parametrize("reward_num_bins", [-1, 1.5, True])
def test_invalid_bin_counts_are_rejected(reward_num_bins):
    with pytest.raises(ValueError, match="reward_num_bins"):
        _generator(reward_num_bins=reward_num_bins)


@pytest.mark.parametrize(
    "reward_bins,error",
    [
        (None, "required"),
        (torch.tensor([[1, 2]]), "shape"),
        (torch.tensor([[1, 2], [3, 4]], dtype=torch.float32), "integer"),
        (torch.tensor([[True, False], [False, True]]), "integer"),
        (torch.tensor([[-1, 2], [3, 4]]), "must be in"),
        (torch.tensor([[1, 64], [3, 4]]), "must be in"),
    ],
)
def test_invalid_reward_bins_are_rejected(reward_bins, error):
    model = _generator()
    x, mask, times, cond, _ = _inputs()
    with pytest.raises(ValueError, match=error):
        model(x, mask, times, cond=cond, reward_bins=reward_bins)


def test_disabled_generator_rejects_unexpected_reward_bins():
    model = _generator(reward_num_bins=0)
    x, mask, times, cond, bins = _inputs()
    with pytest.raises(ValueError, match="without reward"):
        model(x, mask, times, cond=cond, reward_bins=bins)

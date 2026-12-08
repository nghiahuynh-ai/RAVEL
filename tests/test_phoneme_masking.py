import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.phoneme_masking import PhonemeConditionMasking


def aligned_inputs(lengths=(20, 13), channels=3):
    width = max(lengths)
    mask = (torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]).unsqueeze(1)
    condition = torch.ones(len(lengths), channels, width) * mask
    # A transition every five frames, including one-frame phonemes in other tests.
    ids = torch.arange(width) // 5
    alignment = torch.nn.functional.one_hot(ids).T.float().unsqueeze(0).expand(len(lengths), -1, -1) * mask
    return condition, mask, alignment


@pytest.mark.parametrize("mode", ["frame", "span", "boundary"])
def test_masks_exact_valid_frame_budget_without_changing_targets_or_padding(mode):
    condition, mask, alignment = aligned_inputs()
    originals = [value.clone() for value in (condition, mask, alignment)]
    module = PhonemeConditionMasking(3, mode=mode, probability=1.0)
    with torch.no_grad():
        module.mask_vector.copy_(torch.tensor([2.0, 3.0, 4.0]))

    output = module(condition, mask, alignment)
    changed = output.ne(condition).any(dim=1)

    assert output.shape == condition.shape
    assert changed.sum(dim=1).tolist() == [4, 2]  # floor(0.2 * valid length)
    assert not (changed & ~mask[:, 0]).any()
    torch.testing.assert_close(output.transpose(1, 2)[changed], module.mask_vector.expand(6, -1))
    torch.testing.assert_close(output.transpose(1, 2)[~changed], condition.transpose(1, 2)[~changed])
    for value, original in zip((condition, mask, alignment), originals):
        assert torch.equal(value, original)


def test_boundary_span_crosses_a_transition_and_ignores_the_padding_transition():
    condition, mask, _ = aligned_inputs((20, 16))
    ids = (torch.arange(20) >= 10).long()
    alignment = torch.nn.functional.one_hot(ids).T.float()[None].expand(2, -1, -1) * mask
    module = PhonemeConditionMasking(3, ratio=0.25, probability=1.0, span_frames=4)

    changed = module(condition, mask, alignment).ne(condition).any(dim=1)

    # Both sides of the only real transition are selected before fallback frames.
    assert changed[:, 8:12].all()
    assert changed[1].nonzero().flatten().tolist() == [8, 9, 10, 11]
    assert changed[0].sum() == 5


def test_span_mode_masks_one_short_contiguous_span_when_the_budget_is_one_span():
    condition, mask, _ = aligned_inputs((40,))
    module = PhonemeConditionMasking(3, mode="span", ratio=0.1, probability=1.0, span_frames=4)
    torch.manual_seed(2)

    selected = module(condition, mask).ne(condition).any(dim=1)[0].nonzero().flatten()

    assert selected.numel() == 4
    assert (selected[1:] - selected[:-1]).eq(1).all()


def test_truncated_boundary_span_retains_both_sides_of_the_transition():
    condition, mask, _ = aligned_inputs((10,))
    ids = (torch.arange(10) >= 5).long()
    alignment = torch.nn.functional.one_hot(ids).T.float()[None]
    module = PhonemeConditionMasking(3, probability=1.0, span_frames=4)

    selected = module(condition, mask, alignment).ne(condition).any(dim=1)[0].nonzero().flatten()

    assert selected.tolist() == [4, 5]


def test_boundary_mode_falls_back_to_spans_without_transitions():
    condition, mask, _ = aligned_inputs((40,))
    alignment = mask.float()  # One phoneme across the whole crop.
    module = PhonemeConditionMasking(3, ratio=0.1, probability=1.0)
    spans = PhonemeConditionMasking(3, mode="span", ratio=0.1, probability=1.0)
    torch.manual_seed(9)
    boundary_output = module(condition, mask, alignment)
    torch.manual_seed(9)
    span_output = spans(condition, mask)

    assert torch.equal(boundary_output, span_output)


@pytest.mark.parametrize("mode", ["frame", "span", "boundary"])
def test_short_and_empty_items_keep_at_least_one_valid_frame(mode):
    condition, mask, alignment = aligned_inputs((3, 1, 0))
    module = PhonemeConditionMasking(3, mode=mode, ratio=0.99, probability=1.0, span_frames=8)
    output = module(condition, mask, alignment)

    assert output.ne(condition).any(dim=1).sum(dim=1).tolist() == [2, 0, 0]
    assert output[2].eq(0).all()


def test_clean_item_probability_and_fresh_masks():
    condition, mask, alignment = aligned_inputs((20,) * 1000)
    module = PhonemeConditionMasking(3, mode="frame", probability=0.8)
    torch.manual_seed(37)
    first = module(condition, mask, alignment)
    second = module(condition, mask, alignment)

    counts = first.ne(condition).any(dim=1).sum(dim=1)
    assert set(counts.tolist()) == {0, 4}
    assert counts.gt(0).float().mean().item() == pytest.approx(0.8, abs=0.04)
    assert not torch.equal(first, second)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mask_vector_learns_and_only_retained_features_receive_condition_gradients(dtype):
    condition, mask, alignment = aligned_inputs()
    condition = condition.to(dtype=dtype).requires_grad_()
    module = PhonemeConditionMasking(3, probability=1.0)
    output = module(condition, mask, alignment)
    selected = output.detach().ne(condition.detach()).any(dim=1)
    output.sum().backward()

    assert output.dtype == dtype
    torch.testing.assert_close(module.mask_vector.grad, torch.full((3,), 6.0))
    torch.testing.assert_close(condition.grad, ((~selected[:, None]) & mask).to(dtype=dtype).expand_as(condition))


@pytest.mark.parametrize("options", [{"enabled": False}, {"ratio": 0.0}, {"probability": 0.0}])
def test_disabled_masking_adds_no_weights_and_preserves_the_random_stream(options):
    condition, mask, alignment = aligned_inputs()
    module = PhonemeConditionMasking(3, **options)
    rng = torch.get_rng_state().clone()

    assert module(condition, mask, alignment) is condition
    assert torch.equal(torch.get_rng_state(), rng)
    assert not module.state_dict()


def test_eval_is_an_exact_identity_without_random_draws():
    condition, mask, _ = aligned_inputs()
    module = PhonemeConditionMasking(3).eval()
    rng = torch.get_rng_state().clone()

    assert module(condition, mask) is condition  # No alignment needed during evaluation.
    assert torch.equal(torch.get_rng_state(), rng)


def test_all_clean_batch_still_connects_the_parameter_for_distributed_training():
    condition, mask, alignment = aligned_inputs((1, 1))
    module = PhonemeConditionMasking(3)
    module(condition, mask, alignment).sum().backward()
    assert module.mask_vector.grad is not None
    assert module.mask_vector.grad.eq(0).all()


@pytest.mark.parametrize(
    "options",
    [
        {"enabled": "true"},
        {"ratio": -0.1},
        {"ratio": 1.0},
        {"ratio": float("nan")},
        {"probability": 1.1},
        {"probability": float("inf")},
        {"mode": "phoneme"},
        {"span_frames": 1},
        {"span_frames": 2.5},
        {"span_frames": True},
    ],
)
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(ValueError, match="phoneme_masking"):
        PhonemeConditionMasking(3, **options)


def test_boundary_mode_requires_matching_alignment():
    condition, mask, _ = aligned_inputs()
    with pytest.raises(ValueError, match="alignment"):
        PhonemeConditionMasking(3)(condition, mask)


def build_model(mode="cfm", masking=None, schedule="parallel"):
    pytest.importorskip("x_transformers")
    from momovoice.models.momovoice import MoMoVoice

    return MoMoVoice(
        n_vocab=16,
        spk_emb_dim=0,
        style_emb_dim=0,
        n_feats=3,
        frontend=SimpleNamespace(
            frontend_params=SimpleNamespace(
                n_feats=3,
                n_channels=8,
                prenet=True,
                prenet_p_dropout=0.0,
                prenet_n_layers=1,
                prenet_n_heads=1,
                prenet_filter_channels=16,
            ),
            duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0),
        ),
        generator={
            "model_dim": 8,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 4,
            "ff_mult": 1,
            "dropout": 0.0,
            "use_conv_pos_emb": False,
        },
        cfm=SimpleNamespace(
            mode=mode,
            solver="euler",
            train_schedule=schedule,
            streaming_training_window_sizes=[4],
        ),
        vocoder="vocos",
        sample_rate=24000,
        out_size=None,
        phoneme_masking=masking,
    )


@pytest.mark.parametrize(
    "mode,schedule", [("cfm", "parallel"), ("cfm_forcing", "parallel"), ("cfm_forcing", "streaming")]
)
@pytest.mark.parametrize("out_size", [None, 12])
def test_only_generator_condition_changes_with_masking(mode, schedule, out_size):
    baseline = build_model(mode, schedule=schedule)
    masked = build_model(mode, {"probability": 1.0}, schedule)
    missing, unexpected = masked.load_state_dict(baseline.state_dict(), strict=False)
    assert missing == ["phoneme_masking.mask_vector"] and not unexpected
    # A freshly initialized DiT has a zero output head; open it to test gradient flow.
    with torch.no_grad():
        baseline.generator.estimator.proj_out.weight.normal_(std=0.1)
        masked.generator.estimator.proj_out.weight.copy_(baseline.generator.estimator.proj_out.weight)
    captured = {}

    def capture(name):
        def hook(_, args, kwargs):
            captured[name] = {
                "x": args[0].detach().clone(),
                "mask": args[1].clone(),
                "cond": kwargs["cond"].detach().clone(),
            }

        return hook

    handles = [
        model.generator.estimator.register_forward_pre_hook(capture(name), with_kwargs=True)
        for name, model in (("baseline", baseline), ("masked", masked))
    ]
    batch = dict(
        x=torch.tensor([[1, 2, 3], [4, 5, 0]]),
        x_lengths=torch.tensor([3, 2]),
        y=torch.randn(2, 3, 20),
        y_lengths=torch.tensor([20, 15]),
        durations=torch.tensor([[7, 7, 6], [8, 7, 0]]),
        out_size=out_size,
    )
    try:
        torch.manual_seed(21)
        random.seed(21)
        original = baseline(**batch)
        torch.manual_seed(21)
        random.seed(21)
        corrupted = masked(**batch)
    finally:
        for handle in handles:
            handle.remove()

    for index in (0, 1, 3):  # Duration loss, alignment loss and alignment path.
        torch.testing.assert_close(corrupted[index], original[index], rtol=0, atol=0)
    assert torch.equal(captured["baseline"]["mask"], captured["masked"]["mask"])
    counts = captured["masked"]["cond"].ne(captured["baseline"]["cond"]).any(dim=1).sum(dim=1)
    expected_lengths = torch.tensor([20, 15]) if out_size is None else torch.tensor([12, 12])
    assert counts.tolist() == (expected_lengths * 0.2).floor().long().tolist()
    corrupted[2].backward()
    assert torch.isfinite(corrupted[2])
    assert masked.phoneme_masking.mask_vector.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["cfm", "cfm_forcing"])
def test_validation_losses_are_identical_to_unmasked_model(mode):
    baseline = build_model(mode).eval()
    masked = build_model(mode, {"probability": 1.0}).eval()
    masked.load_state_dict(baseline.state_dict(), strict=False)
    batch = dict(
        x=torch.tensor([[1, 2, 3]]),
        x_lengths=torch.tensor([3]),
        y=torch.randn(1, 3, 20),
        y_lengths=torch.tensor([20]),
        durations=torch.tensor([[7, 7, 6]]),
    )
    torch.manual_seed(23)
    original = baseline(**batch)
    torch.manual_seed(23)
    actual = masked(**batch)
    for left, right in zip(original, actual):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("streaming", [False, True])
def test_synthesis_never_invokes_training_masking_even_in_train_mode(streaming, monkeypatch):
    model = build_model("cfm_forcing", {"probability": 1.0})

    def reject(*args, **kwargs):
        pytest.fail("Synthesis called the training-only masker.")

    monkeypatch.setattr(model.phoneme_masking, "forward", reject)
    inputs = dict(x=torch.tensor([[1, 2, 3]]), x_lengths=torch.tensor([3]), n_timesteps=2)
    if streaming:
        assert list(model.synthesise_stream(**inputs))
    else:
        assert model.synthesise(**inputs)["mel"].shape[-1] > 0


def test_checkpoint_roundtrip_and_legacy_warm_start(tmp_path):
    pytest.importorskip("x_transformers")
    import lightning
    from momovoice.models.momovoice import MoMoVoice

    legacy = build_model()
    enabled = build_model(masking={"ratio": 0.3, "mode": "span"})
    legacy_path = tmp_path / "legacy.ckpt"
    torch.save(
        {
            "state_dict": legacy.state_dict(),
            "hyper_parameters": dict(legacy.hparams),
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 0,
        },
        legacy_path,
    )
    # Simulate a checkpoint saved before the new constructor argument existed.
    payload = torch.load(legacy_path, weights_only=False)
    payload["hyper_parameters"].pop("phoneme_masking")
    torch.save(payload, legacy_path)
    restored_legacy = MoMoVoice.load_from_checkpoint(legacy_path, weights_only=False)
    assert restored_legacy.phoneme_masking.mask_vector is None
    enabled.load_pretrained_weights(legacy_path)
    assert enabled.phoneme_masking.mask_vector.eq(0).all()
    with torch.no_grad():
        enabled.phoneme_masking.mask_vector.fill_(0.7)
    path = tmp_path / "masked.ckpt"
    torch.save(
        {
            "state_dict": enabled.state_dict(),
            "hyper_parameters": dict(enabled.hparams),
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 1,
        },
        path,
    )
    restored = MoMoVoice.load_from_checkpoint(path, weights_only=False)
    assert restored.phoneme_masking.ratio == 0.3
    assert restored.phoneme_masking.mode == "span"
    torch.testing.assert_close(restored.phoneme_masking.mask_vector, enabled.phoneme_masking.mask_vector)

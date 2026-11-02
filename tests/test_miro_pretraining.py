import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.components.conditioning import ConditionBranch  # noqa: E402
from momovoice.models.components.flow_matching import CFMForcingGenerator, FlowMatchingGenerator  # noqa: E402
from momovoice.models.momovoice import MoMoVoice  # noqa: E402
from test_quality_pretraining import GENERATOR_PARAMS, training_batch  # noqa: E402


TRAINING_MODES = [("cfm", "parallel"), ("cfm_forcing", "parallel"), ("cfm_forcing", "streaming")]


def build_miro_model(mode="cfm", schedule="parallel", enabled=True, calibrate=True, **overrides):
    parameters = {
        "n_vocab": 16,
        "spk_emb_dim": 0,
        "style_emb_dim": 0,
        "n_feats": 3,
        "frontend": SimpleNamespace(
            frontend_params=SimpleNamespace(n_feats=3, n_channels=8, prenet=True, prenet_p_dropout=0.0),
            duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0),
        ),
        "generator": dict(GENERATOR_PARAMS),
        "cfm": SimpleNamespace(mode=mode, solver="euler", train_schedule=schedule, streaming_training_window_sizes=[2]),
        "vocoder": "vocos",
        "sample_rate": 24000,
        "out_size": None,
        "quality_weighting": {"enabled": False},
        "reward_conditioning": {"enabled": enabled, "num_bins": 4},
    }
    parameters.update(overrides)
    model = MoMoVoice(**parameters)
    if model.reward_conditioning is not None and calibrate:
        model.reward_conditioning.fit([0.0, 0.2, 0.6, 1.5], [1.0, 2.0, 4.0, 5.0])
    return model


class RecordingConstantEstimator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.0))
        self.bins = []

    def forward(self, x, mask, t, reward_bins=None, **kwargs):
        self.bins.append(reward_bins.detach().clone())
        return self.value.expand_as(x) * mask


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_metadata_changes_conditions_without_scaling_any_loss(mode, schedule):
    model = build_miro_model(mode, schedule)
    model.generator.estimator = estimator = RecordingConstantEstimator()
    batch = training_batch()
    torch.manual_seed(37)
    first = model.get_losses(batch)
    batch["wer"] = torch.tensor([1.5, 0.0, 1.5, 0.0])
    batch["mos"] = torch.tensor([1.0, 5.0, 1.0, 5.0])
    torch.manual_seed(37)
    second = model.get_losses(batch)

    assert not torch.equal(estimator.bins[0], estimator.bins[1])
    for name in first:
        torch.testing.assert_close(first[name], second[name])
    assert model.quality_weighting is None


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_miro_fm_is_the_ordinary_valid_frame_mean_and_rejects_loss_weights(mode, schedule, monkeypatch):
    model = build_miro_model(mode, schedule)
    model.generator.estimator = RecordingConstantEstimator()
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    target = torch.tensor([[[1.0, 1.0, 1.0]], [[2.0, 999.0, 999.0]]]).expand(-1, 3, -1)
    mask = torch.tensor([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]]])
    condition = torch.zeros(2, model.frontend.output_channels, 3)
    arguments = dict(x1=target, mask=mask, cond=condition, reward_bins=torch.tensor([[0, 0], [3, 3]]))

    loss, _ = model.generator.compute_loss(**arguments)

    torch.testing.assert_close(loss, torch.tensor(7.0 / 4.0))
    with pytest.raises(ValueError, match="unweighted FM"):
        model.generator.compute_loss(**arguments, sample_weights=torch.tensor([0.2, 0.8]))


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("training", [True, False])
def test_train_and_validation_forward_sample_bins_and_reach_both_reward_encoders(mode, schedule, training):
    torch.manual_seed(19)
    model = build_miro_model(mode, schedule).train(training)
    estimator = model.generator.estimator
    # DiT's zero output/gate initialization deliberately blocks upstream gradients
    # on its first update. Simulate nonzero learned gates to test the complete path.
    with torch.no_grad():
        estimator.proj_out.weight.normal_(std=0.1)
        estimator.norm_out.linear.weight.normal_(std=0.1)
        for block in estimator.transformer_blocks:
            block.attn_norm.linear.weight.normal_(std=0.1)
            block.attn_norm.linear.bias.normal_(std=0.1)
    captured = []
    handle = estimator.register_forward_pre_hook(
        lambda _module, _args, kwargs: captured.append(kwargs["reward_bins"]), with_kwargs=True
    )
    batch = training_batch()
    try:
        losses = model.get_losses(batch)
    finally:
        handle.remove()
    losses["diff_loss"].backward()

    assert torch.equal(captured[0], model.reward_conditioning(batch["wer"], batch["mos"]))
    for embedding in estimator.reward_embeddings:
        gradients = [parameter.grad for parameter in embedding.parameters()]
        assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
        assert sum(gradient.abs().sum() for gradient in gradients) > 0


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("missing", ["wer", "mos"])
def test_train_and_validation_require_both_scores(training, missing):
    model = build_miro_model().train(training)
    batch = training_batch()
    batch.pop(missing)

    with pytest.raises(ValueError, match="training and validation require WER and MOS"):
        model.get_losses(batch)


def test_miro_requires_one_score_pair_per_utterance():
    model = build_miro_model()
    batch = training_batch()
    batch["wer"] = torch.tensor([0.1])
    batch["mos"] = torch.tensor([4.0])

    with pytest.raises(ValueError, match="one score per sample"):
        model.get_losses(batch)


def test_disabled_miro_retains_legacy_state_and_accepts_unscored_batches():
    disabled = build_miro_model(enabled=False)
    legacy = build_miro_model(reward_conditioning=None)
    assert disabled.reward_conditioning is None
    assert disabled.generator.estimator.reward_embeddings is None
    assert all("reward" not in name for name in disabled.state_dict())
    disabled.load_state_dict(legacy.state_dict(), strict=True)
    batch = training_batch()
    batch.pop("wer")
    batch.pop("mos")

    assert all(torch.isfinite(loss) for loss in disabled.get_losses(batch).values())


def test_miro_cannot_be_combined_with_quality_loss_weighting():
    with pytest.raises(ValueError, match="mutually exclusive"):
        build_miro_model(quality_weighting={"enabled": True})


def calibration_metadata():
    return [[f"{index}.wav", "speaker.npy", "style.npy", "text", str(index / 10), str(index + 1)] for index in range(5)]


def test_fit_hook_calibrates_from_training_metadata_once_and_keeps_boundaries():
    model = build_miro_model(calibrate=False)
    trainset = SimpleNamespace(metadata=calibration_metadata())
    model._trainer = SimpleNamespace(datamodule=SimpleNamespace(trainset=trainset))

    model.on_fit_start()
    edges = model.reward_conditioning.bin_edges.clone()
    assert bool(model.reward_conditioning.calibrated)
    trainset.metadata = [["bad", "legacy", "metadata", "row"]]
    model.on_fit_start()
    model.on_validation_start()

    assert torch.equal(model.reward_conditioning.bin_edges, edges)


def test_validation_hook_uses_training_calibration_metadata():
    model = build_miro_model(calibrate=False)
    model._trainer = SimpleNamespace(
        datamodule=SimpleNamespace(trainset=SimpleNamespace(metadata=calibration_metadata()))
    )

    model.on_validation_start()

    assert bool(model.reward_conditioning.calibrated)


def test_checkpoint_restores_fixed_bins_and_resumes_without_calibration_data(tmp_path):
    original = build_miro_model()
    checkpoint = tmp_path / "miro.pt"
    torch.save({"state_dict": original.state_dict()}, checkpoint)
    restored = build_miro_model(calibrate=False)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True)["state_dict"], strict=True)

    restored.on_fit_start()
    restored.on_validation_start()

    assert torch.equal(original.reward_conditioning.bin_edges, restored.reward_conditioning.bin_edges)
    assert bool(restored.reward_conditioning.calibrated)
    assert torch.equal(
        original.reward_conditioning([0.1, 1.2], [2.5, 4.5]), restored.reward_conditioning([0.1, 1.2], [2.5, 4.5])
    )


def test_uncalibrated_fit_without_training_metadata_reports_required_action():
    with pytest.raises(RuntimeError, match="fixed reward calibration"):
        build_miro_model(calibrate=False).on_fit_start()


def test_warm_start_with_changed_bin_count_leaves_all_calibration_state_unfitted(tmp_path):
    original = build_miro_model()
    with torch.no_grad():
        original.generator.estimator.proj_out.bias.fill_(0.75)
    checkpoint = tmp_path / "four_bins.pt"
    torch.save({"state_dict": original.state_dict()}, checkpoint)
    target = build_miro_model(calibrate=False, reward_conditioning={"enabled": True, "num_bins": 8})

    target.load_pretrained_weights(checkpoint)

    assert not bool(target.reward_conditioning.calibrated)
    assert target.reward_conditioning.bin_edges.shape == (2, 7)
    assert torch.count_nonzero(target.reward_conditioning.bin_edges) == 0
    # Compatible learned tensors must still load while incompatible bin buffers
    # are omitted; the operation is a usable warm start, not an empty load.
    torch.testing.assert_close(target.generator.estimator.proj_out.bias, torch.full((3,), 0.75))


def test_warm_start_with_same_bin_count_restores_flag_and_boundaries_together(tmp_path):
    original = build_miro_model()
    checkpoint = tmp_path / "same_bins.pt"
    torch.save({"state_dict": original.state_dict()}, checkpoint)
    target = build_miro_model(calibrate=False)

    target.load_pretrained_weights(checkpoint)

    assert bool(target.reward_conditioning.calibrated)
    assert torch.equal(target.reward_conditioning.bin_edges, original.reward_conditioning.bin_edges)
    assert torch.equal(target.reward_conditioning([0.1], [4.5]), original.reward_conditioning([0.1], [4.5]))


@pytest.mark.parametrize("missing_key", ["bin_edges", "calibrated"])
@pytest.mark.parametrize("already_calibrated", [False, True])
def test_partial_warm_start_calibration_buffers_are_skipped_atomically(tmp_path, missing_key, already_calibrated):
    source = build_miro_model()
    source_state = source.state_dict()
    source_state.pop(f"reward_conditioning.{missing_key}")
    checkpoint = tmp_path / "partial_bins.pt"
    torch.save({"state_dict": source_state}, checkpoint)
    target = build_miro_model(calibrate=False)
    if already_calibrated:
        target.reward_conditioning.fit([0.0, 1.0, 2.0, 3.0], [1.0, 1.5, 2.0, 2.5])
    original_edges = target.reward_conditioning.bin_edges.clone()

    target.load_pretrained_weights(checkpoint)

    assert bool(target.reward_conditioning.calibrated) is already_calibrated
    assert torch.equal(target.reward_conditioning.bin_edges, original_edges)


@pytest.mark.parametrize("later_hook", ["on_validation_start", "on_train_start"])
@pytest.mark.parametrize("restore_calibrated_checkpoint", [False, True])
def test_delayed_checkpoint_restore_defers_calibration_until_validation_or_train_start(
    later_hook, restore_calibrated_checkpoint
):
    model = build_miro_model(calibrate=False)
    trainset = SimpleNamespace(metadata=calibration_metadata())
    model._trainer = SimpleNamespace(
        strategy=SimpleNamespace(restore_checkpoint_after_setup=True),
        datamodule=SimpleNamespace(trainset=trainset),
    )

    model.on_fit_start()

    assert not bool(model.reward_conditioning.calibrated)
    assert torch.count_nonzero(model.reward_conditioning.bin_edges) == 0
    if restore_calibrated_checkpoint:
        restored_state = build_miro_model().state_dict()
        model.load_state_dict(restored_state, strict=True)
        # The resumed calibration must make data access unnecessary. Malformed
        # metadata turns any accidental refit into an immediate test failure.
        trainset.metadata = [["legacy.wav", "speaker.npy", "style.npy", "text"]]
        expected_edges = restored_state["reward_conditioning.bin_edges"]
    else:
        reference = build_miro_model(calibrate=False)
        reference.reward_conditioning.fit_metadata(calibration_metadata())
        expected_edges = reference.reward_conditioning.bin_edges

    getattr(model, later_hook)()

    assert bool(model.reward_conditioning.calibrated)
    assert torch.equal(model.reward_conditioning.bin_edges, expected_edges)


def test_train_start_preserves_scheduler_resume_hook_while_calibrating_rewards():
    model = build_miro_model(calibrate=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (step + 1))
    model.ckpt_missing_scheduler_state = True
    model._trainer = SimpleNamespace(
        global_step=7,
        strategy=SimpleNamespace(restore_checkpoint_after_setup=True),
        datamodule=SimpleNamespace(trainset=SimpleNamespace(metadata=calibration_metadata())),
        lr_scheduler_configs=[SimpleNamespace(interval="step", scheduler=scheduler)],
    )
    model.on_fit_start()

    model.on_train_start()

    assert bool(model.reward_conditioning.calibrated)
    assert scheduler.last_epoch == 7
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


class RewardDependentEstimator(torch.nn.Module):
    """Analytic velocity makes the complete solver's guidance independently testable."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, mask, t, spk_vectors=None, style_vectors=None, cond=None, reward_bins=None, **kwargs):
        self.calls.append(
            {
                "x": x.clone(),
                "t": t.clone(),
                "cond": cond.clone(),
                "speaker": spk_vectors.clone(),
                "style": style_vectors.clone(),
                "bins": reward_bins.clone(),
            }
        )
        base = cond[:, :1] + spk_vectors.sum(dim=1)[:, None, None] + 2 * style_vectors.sum(dim=1)[:, None, None]
        reward = (2 * reward_bins[:, 0] + 3 * reward_bins[:, 1])[:, None, None]
        return (base + reward).expand_as(x) * mask


def analytic_generator(mode, scheduler="uniform"):
    generator_type = FlowMatchingGenerator if mode == "cfm" else CFMForcingGenerator
    generator = generator_type(
        in_channels=2,
        out_channel=2,
        condition_channels=2,
        cfm_params=SimpleNamespace(solver="euler", inference_mode="parallel", sampling_scheduler=scheduler),
        generator_params=dict(GENERATOR_PARAMS),
        spk_emb_dim=2,
        style_emb_dim=3,
        speaker_dropout=True,
        style_dropout=True,
        reward_num_bins=4,
        **({"sample_rate": 10, "hop_length": 1} if mode != "cfm" else {}),
    ).eval()
    if mode != "cfm":
        generator.configure_streaming(chunk_duration=0.3, context_duration=0.1, lookahead_duration=0.1)
    generator.estimator = RewardDependentEstimator()
    return generator


@pytest.mark.parametrize("mode,path", TRAINING_MODES)
@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
@pytest.mark.parametrize("target", ["default", "maximum", "minimum", "per_item"])
def test_full_sampling_paths_apply_exact_miro_high_low_guidance(mode, path, scheduler, target):
    generator = analytic_generator(mode, scheduler)
    condition = torch.tensor([0.5, 1.5])[:, None, None].expand(2, 2, 7)
    mask = torch.ones(2, 1, 7)
    speakers = torch.tensor([[0.2, 0.3], [0.4, 0.6]])
    styles = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    high = torch.full((2, 2), 3, dtype=torch.long)
    low = torch.zeros(2, 2, dtype=torch.long)
    omega = 2.0
    targets = {}
    if target == "maximum":
        targets, omega = {"reward_bins": [3, 3]}, 0.0
    elif target == "minimum":
        high = torch.zeros_like(high)
        targets, omega = {"reward_bins": [0, 0]}, 0.0
    elif target == "per_item":
        high = torch.tensor([[3, 1], [2, 3]])
        low = torch.tensor([[0, 2], [1, 0]])
        targets = {"reward_bins": high, "negative_reward_bins": low}
        omega = 0.5
    output = generator(
        condition,
        mask,
        n_timesteps=3,
        temperature=0.0,
        spk_vectors=speakers,
        style_vectors=styles,
        generation_mode=path,
        reward_guidance_scale=omega,
        **targets,
    )

    base = condition[:, :1] + speakers.sum(dim=1)[:, None, None] + 2 * styles.sum(dim=1)[:, None, None]
    high_value = (2 * high[:, 0] + 3 * high[:, 1])[:, None, None]
    low_value = (2 * low[:, 0] + 3 * low[:, 1])[:, None, None]
    expected = (base + (1 + omega) * high_value - omega * low_value).expand_as(output)
    torch.testing.assert_close(output, expected, atol=2e-5, rtol=1e-6)
    calls = generator.estimator.calls
    if omega:
        for positive, negative in zip(calls[::2], calls[1::2]):
            assert torch.equal(positive["bins"], high)
            assert torch.equal(negative["bins"], low)
            for name in ("x", "t", "cond", "speaker", "style"):
                assert torch.equal(positive[name], negative[name])
    else:
        assert all(torch.equal(call["bins"], high) for call in calls)


def test_reward_guidance_composes_with_speaker_style_guidance_coefficients():
    generator = analytic_generator("cfm_forcing")
    condition = torch.full((1, 2, 4), 2.0)
    speakers, styles = torch.ones(1, 2), torch.ones(1, 3)
    branches = [ConditionBranch(-1.0, torch.ones_like(condition), True, True), ConditionBranch(2.0, condition)]

    output = generator(
        condition,
        torch.ones(1, 1, 4),
        n_timesteps=2,
        temperature=0.0,
        spk_vectors=speakers,
        style_vectors=styles,
        guidance=branches,
        reward_guidance_scale=0.5,
    )

    # Null speaker/style vectors are zero: branch bases are 1 and 2+2+2*3=10.
    # Their coefficients sum to one, so MIRO's guided reward (1+.5)*15 is added once.
    torch.testing.assert_close(output, torch.full_like(output, -1.0 + 2.0 * 10.0 + 1.5 * 15.0))


def test_model_inference_defaults_and_per_item_overrides_reach_the_generator():
    model = build_miro_model(
        reward_conditioning={
            "enabled": True,
            "num_bins": 4,
            "positive_bins": [3, 2],
            "negative_bins": [0, 1],
            "guidance_scale": 1.5,
        }
    )

    defaults = model._prepare_reward_kwargs(2, torch.device("cpu"), None, None, None)
    overrides = model._prepare_reward_kwargs(2, torch.device("cpu"), [[2, 1], [1, 3]], [0, 0], 0.0)

    assert defaults["reward_bins"].tolist() == [[3, 2], [3, 2]]
    assert defaults["negative_reward_bins"].tolist() == [[0, 1], [0, 1]]
    assert defaults["reward_guidance_scale"] == 1.5
    assert overrides["reward_bins"].tolist() == [[2, 1], [1, 3]]
    assert overrides["negative_reward_bins"].tolist() == [[0, 0], [0, 0]]
    assert overrides["reward_guidance_scale"] == 0.0

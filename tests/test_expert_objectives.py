from pathlib import Path

import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.nn import functional as F
from torch.utils.data import DataLoader

from momovoice.models.components.expert_objectives import ExpertObjectives, MelDiscriminator, mel_gradient_loss
from momovoice.models.components.flow_matching import FlowTrainingState
from momovoice.models.components.reward_experts import RewardExperts
from momovoice.models.momovoice import MoMoVoice
from momovoice.models.phoneme_ctc import PhonemeCTC
from test_eawm_pretraining import TRAINING_MODES
from test_rw_route import route_model, training_batch


TEACHER_PARAMS = dict(n_feats=3, n_vocab=16, sample_rate=24000, hop_length=256, blank_token_id=0)


@pytest.fixture
def teacher_file(tmp_path):
    recognizer = PhonemeCTC(**TEACHER_PARAMS, channels=8, layers=2)
    path = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": recognizer.state_dict(), "hyper_parameters": dict(recognizer.hparams)}, path)
    return str(path)


def options(checkpoint, kind="mel_gradient"):
    return dict(enabled=True, ctc_checkpoint=checkpoint, ctc_weight=0.05, nat_objective=kind, time_min=0, time_max=1)


def test_ctc_strips_inserted_blanks_padding_and_rejects_impossible_repeats():
    teacher = PhonemeCTC(**TEACHER_PARAMS, channels=8, layers=2).eval()
    mel = torch.randn(3, 3, 5, requires_grad=True)
    lengths = torch.tensor([3, 2, 5])
    tokens = torch.tensor([[0, 2, 0, 2, 0, 5], [0, 2, 0, 2, 0, 0], [0, 0, 0, 0, 0, 0]])
    loss, fraction = teacher.loss(teacher(mel, lengths), lengths, tokens, torch.tensor([5, 5, 3]))
    logits = teacher(mel[:1, :, :3], lengths[:1])
    expected = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), torch.tensor([2, 2]), (3,), (2,))
    torch.testing.assert_close(loss, expected)
    assert fraction.item() == pytest.approx(1 / 3)
    loss.backward()
    assert mel.grad[0, :, :3].abs().sum() > 0
    assert mel.grad[0, :, 3:].count_nonzero() == mel.grad[1:].count_nonzero() == 0
    teacher.zero_grad(set_to_none=True)
    loss, frac = teacher.loss(teacher(mel[1:], lengths[1:]), lengths[1:], tokens[1:], torch.tensor([5, 3]))
    assert frac == loss == 0
    loss.backward()
    assert all(p.grad is not None and p.grad.count_nonzero() == 0 for p in teacher.parameters())


def test_ctc_validation_detects_blank_collapse_and_respects_repeat_boundaries():
    teacher = PhonemeCTC(**TEACHER_PARAMS, channels=8, layers=2)
    path = F.one_hot(torch.tensor([[2, 2, 0, 2, 5]]), num_classes=16).float()
    args = (torch.tensor([4]), torch.tensor([[0, 2, 0, 2, 0, 6]]), torch.tensor([5]))
    assert teacher._token_errors(path, *args) == (0, 2)
    assert teacher._token_errors(torch.zeros_like(path), *args) == (2, 2)


def test_mel_gradients_mask_boundary_and_match_manual_two_axis_loss():
    # Per-frame differences are 2, cross-frequency differences are 1.
    mel = torch.tensor([[[0.0, 2.0, 4.0, 99.0], [1.0, 3.0, 5.0, -999.0]]], requires_grad=True)
    mask = torch.tensor([[[1, 1, 1, 0]]])
    reference = torch.zeros_like(mel)
    loss = mel_gradient_loss(mel, reference, mask, scales=(1,))
    torch.testing.assert_close(loss, torch.tensor(3.0))
    loss.backward()
    assert mel.grad[..., -1].count_nonzero() == 0
    assert mel_gradient_loss(mel, mel + 1, mask) == 0
    assert torch.isfinite(mel_gradient_loss(mel[:, :1, :1], reference[:, :1, :1], mask[:, :, :1]))
    # A constant offset cancels out at each resolution, even for odd lengths.
    wide = torch.randn(1, 8, 12)
    valid = torch.arange(12)[None, None] < 9
    torch.testing.assert_close(
        mel_gradient_loss(wide, wide * 0, valid),
        mel_gradient_loss(wide[..., :9], wide[..., :9] * 0, valid[..., :9]),
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_gan_gradients_are_isolated_in_both_directions(mixed):
    torch.manual_seed(21)
    net = MelDiscriminator()
    real = torch.randn(2, 16, 19)
    fake = torch.randn_like(real, requires_grad=True)
    mask = torch.arange(19)[None, None, :] < torch.tensor([8, 19])[:, None, None]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
        adversarial, matching, discriminator = net.losses(fake, real, mask)
    for term in (adversarial, matching):
        term.backward(retain_graph=term is adversarial)
        assert fake.grad.abs().sum() > 0
        assert fake.grad[0, :, 8:].count_nonzero() == 0
        assert all(p.grad is None for p in net.parameters())
        fake.grad = None
    discriminator.backward()
    assert fake.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert any(p.grad.abs().sum() > 0 for p in net.parameters())


@pytest.mark.parametrize("kind", ["mel_gradient", "gan"])
def test_auxiliary_gradient_routing_and_time_filter(kind, teacher_file):
    objective = ExpertObjectives(RewardExperts(), TEACHER_PARAMS, 0.05, teacher_file, kind)
    reference = torch.randn(4, 3, 6)
    intel, nat = (torch.randn_like(reference, requires_grad=True) for _ in range(2))
    times = torch.tensor([0.1, 0.3, 0.8, 0.9])[:, None, None]
    state = FlowTrainingState(reference.clone(), times, (intel, nat))
    mask = torch.ones(4, 1, 6)
    batch = training_batch()
    i, n, d, logs = objective(state, reference, mask, batch["x"], batch["x_lengths"])
    assert logs["aux_fraction"] == 0.5
    assert i > 0 and n > 0
    i.backward()
    assert nat.grad is None
    n.backward()
    for head in (intel, nat):
        assert head.grad[[0, 3]].count_nonzero() == 0
        assert head.grad[1:3].abs().sum() > 0
    assert not objective.recognizer.training
    assert all(not p.requires_grad and p.grad is None for p in objective.recognizer.parameters())
    if kind == "gan":
        assert d > 0
        assert all(p.grad is None for p in objective.discriminator.parameters())
    state.times.fill_(0.1)
    i, n, d, inactive = objective(state, reference, mask, batch["x"], batch["x_lengths"])
    assert i == n == d == 0
    assert list(inactive) == list(logs)
    if kind == "gan":
        d.backward()
        assert all(p.grad is not None and p.grad.count_nonzero() == 0 for p in objective.discriminator.parameters())


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
@pytest.mark.parametrize("kind", ["mel_gradient", "gan"])
def test_auxiliaries_preserve_base_fm_and_validation(mode, schedule, kind, teacher_file):
    model = route_model(mode, schedule, expert_objectives=options(teacher_file, kind))
    baseline = route_model(mode, schedule)
    baseline.load_state_dict(model.state_dict(), strict=False)
    batch = training_batch()
    torch.manual_seed(123)
    base = baseline.get_losses(batch)
    torch.manual_seed(123)
    actual = model.get_losses(batch)
    metrics = model.generator.last_route_metrics
    assert metrics["ctc_loss"] > 0 and metrics["aux_fraction"] == 1
    torch.testing.assert_close(base["diff_loss"], metrics["intelligibility_loss"] + metrics["quality_loss"])
    expected = base["diff_loss"] + metrics["auxiliary_loss"] + metrics.get("discriminator_loss", 0)
    torch.testing.assert_close(actual["diff_loss"], expected)
    sum(actual.values()).backward()
    assert model.generator.estimator.proj_out.weight.grad.abs().sum() > 0
    assert model.generator.estimator.proj_out_quality.weight.grad.abs().sum() > 0
    assert all(not value.requires_grad for value in metrics.values())
    assert not any("recognizer" in key for key in model.state_dict())
    batch["wer"] = batch["mos"] = None
    torch.manual_seed(567)
    base_eval = baseline.eval().get_losses(batch)
    torch.manual_seed(567)
    actual_eval = model.eval().get_losses(batch)
    torch.testing.assert_close(base_eval, actual_eval)
    assert not model.generator.last_route_metrics
    model.train()
    assert not model.expert_objectives.recognizer.training


@pytest.mark.parametrize("kind", ["gan", "mel_gradient"])
def test_exact_velocity_recovers_target_and_masks_padding(kind):
    objective = ExpertObjectives(RewardExperts(wer=False), TEACHER_PARAMS, nat_objective=kind)
    target, noise = torch.randn(2, 2, 8, 11)
    t = torch.tensor([0.4, 0.7])[:, None, None]
    state = FlowTrainingState(noise + t * (target - noise), t, (target - noise,))
    mask = torch.ones(2, 1, 11)
    mask[0, :, 7:] = 0
    state.xt[0, :, 7:] = 10000
    _, _, _, metrics = objective(state, target, mask, None, None)
    assert metrics["mel_gradient_loss" if kind == "mel_gradient" else "feature_matching_loss"] < 1e-6


def test_invalid_settings(teacher_file):
    with pytest.raises(ValueError, match="ctc_checkpoint"):
        route_model(expert_objectives=options(None))
    with pytest.raises(ValueError, match="time_min"):
        route_model(expert_objectives={**options(teacher_file), "time_min": 1})
    with pytest.raises(ValueError, match="out_size"):
        route_model(expert_objectives=options(teacher_file), out_size=3)
    with pytest.raises(ValueError, match="Intel"):
        route_model(expert_objectives=options(teacher_file), rw_route={"enabled": True, "experts": {"wer": False}})
    with pytest.raises(ValueError, match="Nat"):
        route_model(expert_objectives=options(teacher_file), rw_route={"enabled": True, "experts": {"mos": False}})
    with pytest.raises(ValueError, match="n_feats"):
        PhonemeCTC.frozen(teacher_file, n_feats=4)
    with pytest.raises(FileNotFoundError, match="phoneme-ctc"):
        route_model(expert_objectives=options(teacher_file + ".missing")).on_fit_start()


def test_train_teacher_then_tts_checkpoint_loads_without_teacher(tmp_path):
    def trainer():
        return L.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
        )

    loader = DataLoader([training_batch(), training_batch()], batch_size=None)
    teacher = PhonemeCTC(**TEACHER_PARAMS, channels=8, layers=2)
    train_ctc = trainer()
    train_ctc.fit(teacher, loader, loader)
    checkpoint = tmp_path / "real-teacher.ckpt"
    train_ctc.save_checkpoint(checkpoint)
    assert train_ctc.callback_metrics["val/ctc"] > 0
    model = route_model(expert_objectives=options(str(checkpoint), "gan"), optimizer=torch.optim.Adam)
    initial = next(model.expert_objectives.discriminator.parameters()).detach().clone()
    train_tts = trainer()
    train_tts.fit(model, loader)
    assert not torch.equal(initial, next(model.expert_objectives.discriminator.parameters()))
    filename = tmp_path / "tts.ckpt"
    train_tts.save_checkpoint(filename)
    checkpoint.rename(tmp_path / "relocated.ckpt")
    loaded = MoMoVoice.load_from_checkpoint(filename, map_location="cpu", weights_only=False).eval()
    assert loaded.expert_objectives.recognizer is None
    assert torch.isfinite(loaded.get_losses(training_batch())["diff_loss"])


def test_hydra_presets():
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        teacher = compose(config_name="train", overrides=["experiment=emilia-20k-phoneme-ctc"])
        assert isinstance(instantiate(teacher.model), PhonemeCTC)
        assert teacher.callbacks.model_checkpoint.monitor == "val/ctc"
        for suffix, objective in (("mel", "mel_gradient"), ("gan", "gan")):
            cfg = compose(config_name="train", overrides=[f"experiment=emilia-20k-ctc-{suffix}", "trainer=ddp"])
            assert cfg.model.expert_objectives.nat_objective == objective
            assert cfg.model.generator.num_intel_layers == cfg.model.generator.num_nat_layers == 2
            assert cfg.trainer.max_steps > 0 and not cfg.test


def online_options(kind="mel_gradient", **overrides):
    return {
        **options(None, kind),
        "ctc_mode": "online",
        "ctc_all_times": True,
        "recognizer_channels": 8,
        "recognizer_layers": 2,
        "time_min": 0.3,
        "time_max": 0.8,
        **overrides,
    }


@pytest.mark.parametrize("mixed", [False, True])
def test_online_ctc_scores_clean_intel_estimate_at_all_times_with_fixed_recognizer(mixed):
    torch.manual_seed(10)
    batch = training_batch()
    obj = route_model(expert_objectives=online_options()).expert_objectives
    recognizer = obj.recognizer
    times = torch.tensor([0.0, 0.2, 0.9, 1.0])[:, None, None]
    reference = batch["y"].requires_grad_()
    noise, intel, nat = torch.randn(3, *reference.shape)
    intel.requires_grad_()
    nat.requires_grad_()
    mask = (torch.arange(reference.size(-1))[None, :] < batch["y_lengths"][:, None])[:, None, :]
    xt = (1 - times) * noise + times * reference.detach()
    state = FlowTrainingState(xt, times, (intel, nat))
    calls = []

    def record(module, inputs):
        calls.append((module.training, inputs[0].detach().clone()))

    handle = recognizer.register_forward_pre_hook(record)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
        i, n, _, metrics = obj(state, reference, mask, batch["x"], batch["x_lengths"])
        real, feasible, _ = recognizer.real_mel_loss(batch)
    handle.remove()
    assert [training for training, _ in calls] == [False, True]
    torch.testing.assert_close(calls[0][1], xt + (1 - times) * intel)
    torch.testing.assert_close(calls[1][1], reference)
    assert metrics["aux_fraction"] == 0 and n == 0
    assert metrics["ctc_feasible_fraction"] == feasible == 1
    assert i > 0 and recognizer.training
    i.backward()
    assert all(g.abs().sum() > 0 for g in intel.grad[:3])
    assert intel.grad[-1].count_nonzero() == 0
    assert nat.grad is None and all(p.grad is None for p in recognizer.parameters())
    intel.grad = None
    real.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in recognizer.parameters())
    assert any(p.grad.abs().sum() > 0 for p in recognizer.parameters())
    assert reference.grad is intel.grad is nat.grad is None


@pytest.mark.parametrize("mode,schedule", TRAINING_MODES)
def test_online_ctc_warmup_only_delays_generator_supervision(mode, schedule):
    model = route_model(
        mode,
        schedule,
        expert_objectives=online_options(
            "none",
            ctc_warmup_steps=2,
            ctc_ramp_steps=2,
            recognizer_weight=0.4,
        ),
    )
    obj = model.expert_objectives
    assert [obj.intel_ctc_weight(step) for step in range(5)] == pytest.approx([0, 0, 0.025, 0.05, 0.05])
    batch = training_batch()
    losses = model.get_losses(batch)
    metrics = model.generator.last_route_metrics
    assert metrics["ctc_loss"] == metrics["ctc_weight"] == 0
    assert metrics["real_ctc_loss"] > 0
    torch.testing.assert_close(losses["recognizer_loss"], 0.4 * metrics["real_ctc_loss"])
    losses["recognizer_loss"].backward()
    assert all(p.grad is None for p in model.generator.parameters())
    assert all(p.grad is None for p in model.frontend.parameters())
    assert any(p.grad is not None for p in obj.recognizer.parameters())
    assert "recognizer_loss" not in model.eval().get_losses(batch)


@pytest.mark.parametrize("kind", ["gan", "mel_gradient"])
def test_online_training_checkpoint_and_resume(tmp_path, kind):
    def trainer(steps):
        return L.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=steps,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
        )

    loader = DataLoader([training_batch(), training_batch()], batch_size=None)
    kwargs = dict(
        optimizer=torch.optim.Adam,
        expert_objectives=online_options(kind, ctc_ramp_steps=4),
        validation_generation_samples=0,
    )
    model = route_model(**kwargs)
    initial = model.expert_objectives.recognizer.output_proj.weight.detach().clone()
    first = trainer(2)
    first.fit(model, loader, loader)
    assert first.callback_metrics["val/recognizer/ctc"] > 0
    assert torch.isfinite(first.callback_metrics["val/recognizer/token_error_rate"])
    assert first.callback_metrics["rw_route/ctc_weight_step"].item() == pytest.approx(0.025)
    weights = model.expert_objectives.recognizer.output_proj.weight.detach()
    assert not torch.equal(weights, initial)
    path = tmp_path / "online.ckpt"
    first.save_checkpoint(path)
    restored = MoMoVoice.load_from_checkpoint(path, map_location="cpu", weights_only=False).eval()
    torch.testing.assert_close(restored.expert_objectives.recognizer.output_proj.weight, weights)
    assert torch.isfinite(restored.get_losses(training_batch())["diff_loss"])
    second = trainer(3)
    second.fit(route_model(**kwargs), loader, loader, ckpt_path=path, weights_only=False)
    assert second.global_step == 3
    assert second.callback_metrics["rw_route/ctc_weight_step"].item() == pytest.approx(0.0375)


def test_online_ctc_config_and_presets():
    for overrides in (
        dict(ctc_mode="bad"),
        dict(ctc_checkpoint="teacher.ckpt"),
        dict(ctc_ramp_steps=-1),
        dict(ctc_all_times=1),
        dict(recognizer_weight=0),
        dict(recognizer_layers=0),
    ):
        with pytest.raises(ValueError):
            route_model(expert_objectives=online_options(**overrides))
    with initialize_config_dir(version_base="1.3", config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        for suffix, objective in (("mel", "mel_gradient"), ("gan", "gan")):
            cfg = compose(config_name="train", overrides=[f"experiment=emilia-20k-online-ctc-{suffix}", "trainer=ddp"])
            aux = cfg.model.expert_objectives
            assert aux.ctc_mode == "online" and aux.ctc_checkpoint is None
            assert aux.ctc_ramp_steps == 50000 and aux.ctc_all_times
            assert aux.nat_objective == objective
            assert cfg.model.generator.num_layers == 16
            assert cfg.model.generator.num_intel_layers == cfg.model.generator.num_nat_layers == 4

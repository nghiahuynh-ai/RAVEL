import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.components.conditioning import (
    ConditionBranch,
    ConditionDropout,
    guidance_coefficients,
    sample_condition_dropout,
)
from momovoice.models.components.flow_matching import CFMForcingGenerator
from momovoice.models.momovoice import MoMoVoice


GENERATOR_PARAMS = {
    "model_dim": 8,
    "num_layers": 1,
    "num_heads": 2,
    "head_dim": 4,
    "ff_mult": 1,
    "dropout": 0.0,
    "use_conv_pos_emb": False,
}


def build_model(**overrides):
    frontend = SimpleNamespace(
        frontend_params=SimpleNamespace(n_feats=4, n_channels=8, prenet=True, prenet_p_dropout=0.0),
        duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0),
    )
    parameters = {
        "n_vocab": 16,
        "spk_emb_dim": 3,
        "style_emb_dim": 2,
        "n_feats": 4,
        "frontend": frontend,
        "generator": dict(GENERATOR_PARAMS),
        "cfm": SimpleNamespace(
            mode="cfm_forcing", solver="euler", inference_mode="parallel", streaming_training_window_sizes=[3, 5]
        ),
        "vocoder": "vocos",
        "sample_rate": 24000,
        "out_size": None,
        "spk_drop_prob": 0.1,
        "style_drop_prob": 0.1,
        "joint_drop_prob": 0.1,
    }
    parameters.update(overrides)
    return MoMoVoice(**parameters)


def synthesis_inputs():
    return {
        "x": torch.randint(1, 16, (1, 5)),
        "x_lengths": torch.tensor([5]),
        "spk_vectors": torch.randn(1, 3),
        "style_vectors": torch.randn(1, 2),
    }


class CountingEstimator(torch.nn.Module):
    """Wraps the real estimator and records the conditioning of every call."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = []

    def forward(self, x, mask, t, spk_vectors=None, style_vectors=None, cond=None, **kwargs):
        self.calls.append(
            {
                "spk_vectors": None if spk_vectors is None else spk_vectors.clone(),
                "style_vectors": None if style_vectors is None else style_vectors.clone(),
                "cond": cond.clone(),
            }
        )
        return self.inner(x, mask, t, spk_vectors=spk_vectors, style_vectors=style_vectors, cond=cond, **kwargs)


def test_joint_dropout_makes_the_unconditional_field_common_enough_to_learn():
    """Independent draws alone would leave the branch guidance extrapolates from at 1%."""
    torch.manual_seed(0)

    drop_speaker, drop_style = sample_condition_dropout(20000, 0.1, 0.1, 0.1, "cpu")

    assert drop_speaker.float().mean() == pytest.approx(0.19, abs=0.02)
    assert drop_style.float().mean() == pytest.approx(0.19, abs=0.02)
    assert (drop_speaker & drop_style).float().mean() == pytest.approx(0.109, abs=0.02)


def test_a_run_that_never_drops_a_condition_draws_no_random_numbers():
    """An existing run has to resume with its random stream where it left off."""
    assert sample_condition_dropout(8, 0.0, 0.0, 0.0, "cpu") == (None, None)

    torch.manual_seed(0)
    before = torch.rand(3)
    torch.manual_seed(0)
    sample_condition_dropout(8, 0.0, 0.0, 0.0, "cpu")
    assert torch.equal(torch.rand(3), before)


def test_a_dropped_condition_is_replaced_by_its_learned_null_vector():
    dropout = ConditionDropout(3, 2)
    with torch.no_grad():
        dropout.null_speaker.copy_(torch.tensor([7.0, 8.0, 9.0]))
    speakers, styles = torch.ones(2, 3), torch.ones(2, 2)

    dropped_speakers, kept_styles = dropout(speakers, styles, torch.tensor([True, False]), None)

    assert torch.equal(dropped_speakers[0], torch.tensor([7.0, 8.0, 9.0]))
    assert torch.equal(dropped_speakers[1], speakers[1])
    assert kept_styles is styles

    # A sampling branch drops the condition for the whole batch rather than per item.
    whole_batch, _ = dropout(speakers, styles, True, False)
    assert torch.equal(whole_batch, torch.tensor([[7.0, 8.0, 9.0], [7.0, 8.0, 9.0]]))


def test_dropping_a_condition_the_model_never_learned_to_drop_is_reported():
    dropout = ConditionDropout(0, 2)

    with pytest.raises(ValueError, match="spk_drop_prob"):
        dropout(torch.ones(1, 3), torch.ones(1, 2), True, False)


def test_a_model_trained_without_guidance_carries_no_extra_parameters():
    """Its checkpoints have to keep loading into the CFG-capable class unchanged."""
    plain = build_model(spk_drop_prob=0.0, style_drop_prob=0.0, joint_drop_prob=0.0)

    assert [name for name, _ in plain.named_parameters() if "null" in name] == []
    assert set(build_model().state_dict()) - set(plain.state_dict()) == {
        "frontend.condition_dropout.null_speaker",
        "frontend.condition_dropout.null_style",
        "generator.condition_dropout.null_speaker",
        "generator.condition_dropout.null_style",
    }


def test_dropping_a_condition_the_model_does_not_have_is_a_configuration_error():
    with pytest.raises(ValueError, match="spk_drop_prob is set"):
        build_model(spk_emb_dim=0)


def test_guidance_coefficients_walk_up_one_condition_at_a_time():
    assert guidance_coefficients(1.0, 1.0) == (0.0, 0.0, 1.0)
    assert guidance_coefficients(2.0, 2.0) == (-1.0, 0.0, 2.0)
    assert guidance_coefficients(3.0, 1.0) == (-2.0, 2.0, 1.0)
    assert sum(guidance_coefficients(2.5, 1.5)) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="style_guidance_scale must be non-negative"):
        guidance_coefficients(1.0, -0.5)


def test_a_guided_step_is_the_coefficient_weighted_sum_of_its_branches():
    class ConditioningDependentEstimator(torch.nn.Module):
        """A velocity that depends only on what the branch was conditioned on."""

        def forward(self, x, mask, t, spk_vectors=None, style_vectors=None, cond=None, causal=False):
            value = spk_vectors.sum() * 10.0 + style_vectors.sum() + cond.sum()
            return torch.full_like(x, float(value))

    generator = CFMForcingGenerator(
        in_channels=2,
        out_channel=2,
        condition_channels=2,
        cfm_params=SimpleNamespace(solver="euler", inference_mode="parallel"),
        generator_params=dict(GENERATOR_PARAMS),
        spk_emb_dim=3,
        style_emb_dim=2,
        speaker_dropout=True,
        style_dropout=True,
    )
    generator.estimator = ConditioningDependentEstimator()
    conditions = {
        (False, False): torch.ones(1, 2, 4),
        (False, True): torch.full((1, 2, 4), 2.0),
        (True, True): torch.full((1, 2, 4), 3.0),
    }
    speakers, styles = torch.full((1, 3), 0.5), torch.full((1, 2), 0.25)

    def velocity(branches):
        prepared = generator._prepare_branches(conditions[(False, False)], speakers, styles, branches)
        return generator._guided_velocity(torch.zeros(1, 2, 4), torch.ones(1, 1, 4), torch.zeros(1, 4), prepared)

    def branch(coefficient, drops):
        return ConditionBranch(coefficient, conditions[drops], *drops)

    conditional = velocity([branch(1.0, (False, False))])
    speaker_only = velocity([branch(1.0, (False, True))])
    unconditional = velocity([branch(1.0, (True, True))])

    for spk_scale, style_scale in ((1.0, 1.0), (2.0, 2.0), (3.0, 1.0), (1.0, 2.5)):
        coefficients = guidance_coefficients(spk_scale, style_scale)
        branches = [
            branch(coefficient, drops)
            for coefficient, drops in zip(coefficients, ((True, True), (False, True), (False, False)))
            if coefficient != 0.0
        ]
        expected = (
            unconditional
            + spk_scale * (speaker_only - unconditional)
            + style_scale * (conditional - speaker_only)
        )
        assert torch.allclose(velocity(branches), expected, atol=1e-4)


def test_branches_must_share_the_frame_grid_the_durations_set():
    generator = CFMForcingGenerator(
        in_channels=2,
        out_channel=2,
        condition_channels=2,
        cfm_params=SimpleNamespace(solver="euler", inference_mode="parallel"),
        generator_params=dict(GENERATOR_PARAMS),
        spk_emb_dim=3,
        style_emb_dim=2,
        speaker_dropout=True,
        style_dropout=True,
    )

    with pytest.raises(ValueError, match="same frame grid"):
        generator._prepare_branches(
            torch.ones(1, 2, 4),
            torch.zeros(1, 3),
            torch.zeros(1, 2),
            [ConditionBranch(1.0, torch.ones(1, 2, 7), True, True)],
        )


@pytest.mark.parametrize(
    ("spk_guidance_scale", "style_guidance_scale", "branches"),
    [(1.0, 1.0, 1), (2.0, 2.0, 2), (1.0, 3.0, 2), (2.0, 1.5, 3)],
)
def test_only_the_branches_the_scales_ask_for_are_evaluated(spk_guidance_scale, style_guidance_scale, branches):
    torch.manual_seed(0)
    model = build_model().eval()
    estimator = CountingEstimator(model.generator.estimator)
    model.generator.estimator = estimator

    model.synthesise(
        **synthesis_inputs(),
        n_timesteps=3,
        spk_guidance_scale=spk_guidance_scale,
        style_guidance_scale=style_guidance_scale,
        return_alignment=False,
    )

    assert len(estimator.calls) == 3 * branches
    # Each branch conditions on phoneme features built under its own dropout, so a
    # branch that drops a condition cannot be reusing the conditional frame condition.
    conditions = {tuple(call["cond"].flatten().tolist()) for call in estimator.calls}
    assert len(conditions) == branches


def test_guidance_leaves_the_conditional_durations_alone():
    """Guidance shapes the acoustics; the frame grid is settled before the first step."""
    torch.manual_seed(0)
    model = build_model().eval()
    inputs = synthesis_inputs()

    lengths = {
        scale: int(
            model.synthesise(
                **inputs,
                n_timesteps=2,
                spk_guidance_scale=scale,
                style_guidance_scale=scale,
                return_alignment=False,
            )["mel_lengths"][0]
        )
        for scale in (1.0, 2.0, 4.0)
    }

    assert len(set(lengths.values())) == 1


def test_scales_of_one_sample_exactly_as_an_unguided_model_does():
    torch.manual_seed(0)
    model = build_model().eval()
    inputs = synthesis_inputs()

    torch.manual_seed(3)
    unguided = model.synthesise(**inputs, n_timesteps=3, return_alignment=False)["mel"]
    torch.manual_seed(3)
    guided = model.synthesise(
        **inputs, n_timesteps=3, spk_guidance_scale=1.0, style_guidance_scale=1.0, return_alignment=False
    )["mel"]

    assert torch.equal(unguided, guided)


def test_guiding_a_condition_the_model_does_not_have_is_reported():
    torch.manual_seed(0)
    model = build_model(style_emb_dim=0, style_drop_prob=0.0, joint_drop_prob=0.0).eval()
    inputs = synthesis_inputs()
    inputs["style_vectors"] = None

    with pytest.raises(ValueError, match="style_guidance_scale is set"):
        model.synthesise(**inputs, n_timesteps=2, style_guidance_scale=2.0, return_alignment=False)


def record_frontend_calls(model):
    calls = []
    model.frontend.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append((args, kwargs)) or None, with_kwargs=True
    )
    return calls


def training_batch(batch_size=2):
    return {
        "x": torch.randint(1, 16, (batch_size, 6)),
        "x_lengths": torch.tensor([6, 5][:batch_size]),
        "y": torch.randn(batch_size, 4, 20),
        "y_lengths": torch.tensor([20, 18][:batch_size]),
        "spk_vectors": torch.randn(batch_size, 3),
        "style_vectors": torch.randn(batch_size, 2),
    }


def test_training_drops_conditions_for_the_generator_but_not_for_the_alignment():
    """A guided sample takes its durations from the conditional frontend, so training
    has to leave the duration predictor and the MAS prior conditioned as well.

    Both views come out of one call over the batch stacked twice: the first half keeps
    its conditions for the alignment, the second half is dropped for the generator.
    """
    torch.manual_seed(0)
    model = build_model(spk_drop_prob=1.0, style_drop_prob=1.0, joint_drop_prob=0.0)
    frontend_calls = record_frontend_calls(model)
    generator_calls = []
    original_compute_loss = model.generator.compute_loss

    def recording_compute_loss(**kwargs):
        generator_calls.append(kwargs)
        return original_compute_loss(**kwargs)

    model.generator.compute_loss = recording_compute_loss
    batch = training_batch()

    model(**batch)

    assert len(frontend_calls) == 1
    args, kwargs = frontend_calls[0]
    assert args[0].shape[0] == 2 * batch["x"].shape[0]
    assert torch.equal(args[0], torch.cat([batch["x"], batch["x"]]))
    for name in ("drop_speaker", "drop_style"):
        conditional_half, dropped_half = kwargs[name].chunk(2)
        assert not conditional_half.any() and dropped_half.all()
    assert torch.all(generator_calls[0]["drop_speaker"]) and torch.all(generator_calls[0]["drop_style"])


def test_training_without_guidance_runs_the_frontend_over_the_batch_once():
    torch.manual_seed(0)
    model = build_model(spk_drop_prob=0.0, style_drop_prob=0.0, joint_drop_prob=0.0)
    frontend_calls = record_frontend_calls(model)
    batch = training_batch()

    model(**batch)

    assert len(frontend_calls) == 1
    args, kwargs = frontend_calls[0]
    assert args[0].shape == batch["x"].shape
    assert kwargs == {}


def test_the_alignment_and_the_generator_see_the_halves_they_were_given():
    """The split only matters for dropped items, so check it where the two differ."""
    torch.manual_seed(0)
    model = build_model(spk_drop_prob=1.0, style_drop_prob=1.0, joint_drop_prob=0.0)
    batch = training_batch()
    inputs = (batch["x"], batch["x_lengths"], batch["spk_vectors"], batch["style_vectors"])
    drop = torch.ones(batch["x"].shape[0], dtype=torch.bool)

    model.eval()  # prenet dropout would otherwise separate the two calls on its own
    conditional, generator_view, logw, x_mask = model._frontend_views(*inputs, drop, drop)
    expected_conditional, expected_logw, expected_mask = model.frontend(*inputs)
    expected_dropped, _, _ = model.frontend(*inputs, drop_speaker=drop, drop_style=drop)

    assert torch.allclose(conditional, expected_conditional, atol=1e-6)
    assert torch.allclose(generator_view, expected_dropped, atol=1e-6)
    assert torch.allclose(logw, expected_logw, atol=1e-6)
    assert torch.equal(x_mask, expected_mask)
    assert not torch.allclose(conditional, generator_view)


def test_the_null_vectors_are_trained_by_the_flow_matching_loss():
    torch.manual_seed(0)
    model = build_model(spk_drop_prob=1.0, style_drop_prob=1.0, joint_drop_prob=0.0)
    # AdaLN-zero starts every layer that reads the flow-time embedding at zero, so
    # nothing feeding it - the speaker projection included - has a gradient until they
    # move. Perturb them to see the condition path as it is once training is under way.
    torch.nn.init.normal_(model.generator.estimator.proj_out.weight, std=0.1)
    for block in model.generator.estimator.transformer_blocks:
        torch.nn.init.normal_(block.attn_norm.linear.weight, std=0.1)
    torch.nn.init.normal_(model.generator.estimator.norm_out.linear.weight, std=0.1)

    dur_loss, align_loss, diff_loss, _ = model(
        x=torch.randint(1, 16, (2, 6)),
        x_lengths=torch.tensor([6, 5]),
        y=torch.randn(2, 4, 20),
        y_lengths=torch.tensor([20, 18]),
        spk_vectors=torch.randn(2, 3),
        style_vectors=torch.randn(2, 2),
    )
    (dur_loss + align_loss + diff_loss).backward()

    for name, parameter in model.named_parameters():
        if "null" in name:
            assert parameter.grad is not None and parameter.grad.norm() > 0, name

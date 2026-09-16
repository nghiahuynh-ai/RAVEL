import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import generate
import generate_by_metadata


def prompt_args(**overrides):
    """Command-line defaults for the prompt options generate.py resolves rows against."""
    return SimpleNamespace(
        **{
            "ref_audio": None,
            "speaker_audio": None,
            "style_audio": None,
            "style_description": None,
            "speaker_vector": None,
            "style_vector": None,
            **overrides,
        }
    )


def row(**overrides):
    return {
        "text": "text",
        "basename": None,
        "speaker_audio": None,
        "style_audio": None,
        "style_description": None,
        **overrides,
    }


def test_rows_may_name_one_reference_or_a_speaker_and_style_pair():
    text_path = Path("prompts.txt")

    assert generate.parse_prompt_line("just text", 1, text_path) == (None, None, "just text")
    assert generate.parse_prompt_line("ref.wav|text", 2, text_path) == ("ref.wav", "ref.wav", "text")
    assert generate.parse_prompt_line("spk.wav|style.wav|text", 3, text_path) == ("spk.wav", "style.wav", "text")


def test_metadata_rows_are_rejected_with_the_script_that_handles_them():
    with pytest.raises(ValueError, match="generate_by_metadata.py"):
        generate.parse_prompt_line("a.wav|spk.npy|style.npy|text", 4, Path("prompts.txt"))


def test_a_style_description_is_marked_rather_than_guessed_from_the_field():
    assert generate.split_style_source("prompts/style.wav") == ("prompts/style.wav", None)
    assert generate.split_style_source("text: a calm older man ") == (None, "a calm older man")
    with pytest.raises(ValueError, match="Empty style description"):
        generate.split_style_source("text:  ")


def test_rows_are_named_after_their_prompt_and_separated_when_they_share_one():
    rows = [
        {"line_number": 1, "speaker_audio": None, "style_audio": None},
        {"line_number": 2, "speaker_audio": "prompts/alice.wav", "style_audio": None},
        {"line_number": 3, "speaker_audio": "prompts/bob.wav", "style_audio": "prompts/alice.wav"},
        {"line_number": 4, "speaker_audio": "prompts/bob.wav", "style_audio": None},
    ]

    assert generate.build_prompt_output_names(rows) == {
        1: None,
        2: "alice",
        3: "bob_r000003",
        4: "bob_r000004",
    }


def test_a_row_prompt_wins_over_the_command_line_and_ref_audio_fills_the_rest():
    args = prompt_args(ref_audio="cli.wav")

    assert generate.prompt_sources(row(), args) == ("cli.wav", "cli.wav", None)
    assert generate.prompt_sources(row(speaker_audio="row.wav"), args) == ("row.wav", "cli.wav", None)
    assert generate.prompt_sources(row(style_description="excited"), args) == ("cli.wav", None, "excited")

    described = prompt_args(ref_audio="cli.wav", style_description="calm")
    assert generate.prompt_sources(row(), described) == ("cli.wav", None, "calm")
    assert generate.prompt_sources(row(style_audio="row.wav"), described) == ("cli.wav", "row.wav", None)


def test_a_vector_whose_width_disagrees_with_the_checkpoint_is_reported():
    with pytest.raises(ValueError, match="4-dimensional vector"):
        generate.as_condition_vector(torch.zeros(1, 4), 8, "speaker", "prompt.wav")
    with pytest.raises(ValueError, match="non-finite"):
        generate.as_condition_vector(torch.tensor([[float("nan"), 0.0]]), 2, "style", "prompt.wav")


class FakeSpeakerModel:
    def __init__(self):
        self.calls = []

    def __call__(self, waveform):
        self.calls.append(tuple(waveform.shape))
        return torch.full((1, 4), float(len(self.calls)))


class FakeClspModel:
    def __init__(self):
        self.audio_calls = []
        self.text_calls = []

    def __call__(self, audio=None, audio_lens=None, text=None, **kwargs):
        if text is not None:
            self.text_calls.append(tuple(text))
            return None, torch.full((1, 3), float(len(self.text_calls))), None
        self.audio_calls.append(tuple(audio.shape))
        return torch.full((1, 3), float(len(self.audio_calls))), None, None


def build_encoder(monkeypatch, tmp_path):
    """A PromptEncoder reading fixed waveforms, with neither real model loaded."""
    monkeypatch.setattr(generate, "load_speaker_prompt", lambda path, *_: torch.zeros(16000))
    monkeypatch.setattr(generate, "load_style_prompt", lambda path, *_: torch.zeros(8000))
    checkpoint, config = tmp_path / "model.pth", tmp_path / "s3.yaml"
    checkpoint.touch()
    config.touch()
    return generate.PromptEncoder(
        "cpu",
        repository_path=tmp_path,
        checkpoint_path=checkpoint,
        config_path=config,
        clsp_model_id="yfyeung/CLSP",
    )


@pytest.fixture
def encoder(monkeypatch, tmp_path):
    """A PromptEncoder holding fake models that record what they were asked to embed.

    Both loaders fail the test if they are reached, so an encoder that already holds
    a model never pays for it twice.
    """
    monkeypatch.setattr(generate, "load_speaker_model", lambda *args: pytest.fail("speaker encoder loaded"))
    monkeypatch.setattr(generate, "load_clsp_model", lambda *args: pytest.fail("style encoder loaded"))
    prompt_encoder = build_encoder(monkeypatch, tmp_path)
    prompt_encoder.speaker_model = FakeSpeakerModel()
    prompt_encoder.speaker_sample_rate = 16000
    prompt_encoder.clsp_model = FakeClspModel()
    return prompt_encoder


def test_an_encoder_is_only_loaded_when_a_row_needs_it(monkeypatch, tmp_path):
    """A speaker-only checkpoint must not pay for CLSP, which is the larger load."""
    monkeypatch.setattr(generate, "load_speaker_model", lambda *args: (FakeSpeakerModel(), 16000, None))
    monkeypatch.setattr(generate, "load_clsp_model", lambda *args: pytest.fail("style encoder loaded"))
    encoder = build_encoder(monkeypatch, tmp_path)

    generate.attach_condition_vectors(
        [row()],
        prompt_args(ref_audio="alice.wav"),
        SimpleNamespace(spk_emb_dim=4, style_emb_dim=0),
        encoder,
        "cpu",
    )

    assert encoder.speaker_model is not None and encoder.clsp_model is None


def test_each_distinct_prompt_is_embedded_once_however_many_rows_use_it(encoder):
    first = encoder.speaker_vector("alice.wav")

    assert torch.equal(encoder.speaker_vector("alice.wav"), first)
    encoder.speaker_vector("bob.wav")
    assert encoder.speaker_model.calls == [(1, 16000), (1, 16000)]

    style = encoder.style_vector_from_audio("alice.wav")
    assert torch.equal(encoder.style_vector_from_audio("alice.wav"), style)
    assert encoder.clsp_model.audio_calls == [(1, 8000)]

    description = encoder.style_vector_from_description("a calm older man")
    assert torch.equal(encoder.style_vector_from_description("a calm older man"), description)
    assert encoder.clsp_model.text_calls == [("a calm older man",)]


def test_a_clip_used_as_both_prompts_is_embedded_by_each_encoder(encoder):
    """The two vectors describe different things, so one clip needs both models."""
    encoder.speaker_vector("alice.wav")
    encoder.style_vector_from_audio("alice.wav")

    assert encoder.speaker_model.calls == [(1, 16000)]
    assert encoder.clsp_model.audio_calls == [(1, 8000)]


def test_each_row_is_conditioned_on_the_prompt_it_named(encoder):
    model = SimpleNamespace(spk_emb_dim=4, style_emb_dim=3)
    texts = [
        row(text="first"),
        row(text="second", speaker_audio="bob.wav", style_description="a calm older man"),
    ]

    conditioned = generate.attach_condition_vectors(
        texts, prompt_args(ref_audio="alice.wav"), model, encoder, "cpu"
    )

    assert [item["speaker_source"] for item in conditioned] == ["alice.wav", "bob.wav"]
    assert [item["style_source"] for item in conditioned] == ["alice.wav", "text:a calm older man"]
    assert [tuple(item["speaker_vector"].shape) for item in conditioned] == [(1, 4), (1, 4)]
    assert [tuple(item["style_vector"].shape) for item in conditioned] == [(1, 3), (1, 3)]


def test_extracted_vectors_condition_the_batch_they_were_extracted_for(encoder):
    model = SimpleNamespace(spk_emb_dim=4, style_emb_dim=3)
    texts = [row(text="first", speaker_audio="alice.wav"), row(text="second", speaker_audio="bob.wav")]

    batch = generate.attach_condition_vectors(texts, prompt_args(ref_audio="alice.wav"), model, encoder, "cpu")
    speakers, styles = generate_by_metadata.batch_condition_vectors(batch, model, "cpu", None, None)

    assert speakers.shape == (2, 4) and styles.shape == (2, 3)
    # One row per item, in the batch's own order, rather than a broadcast pair.
    assert torch.equal(speakers, torch.cat([item["speaker_vector"] for item in batch]))
    assert not torch.equal(speakers[0], speakers[1])


def test_a_checkpoint_without_conditioning_takes_no_vectors(encoder):
    model = SimpleNamespace(spk_emb_dim=0, style_emb_dim=0)

    conditioned = generate.attach_condition_vectors(
        [row()], prompt_args(ref_audio="alice.wav"), model, encoder, "cpu"
    )

    assert conditioned[0]["speaker_vector"] is None and conditioned[0]["style_vector"] is None
    assert encoder.speaker_model.calls == [] and encoder.clsp_model.audio_calls == []


def test_saved_vectors_are_named_after_the_prompt_they_were_extracted_from(tmp_path):
    texts = [
        {
            "speaker_vector": torch.ones(1, 4),
            "style_vector": torch.zeros(1, 3),
            "speaker_source": "prompts/alice.wav",
            "style_source": "text:a calm older man",
        },
        # A second row on the same prompts must not write the files a second time.
        {
            "speaker_vector": torch.ones(1, 4),
            "style_vector": torch.zeros(1, 3),
            "speaker_source": "prompts/alice.wav",
            "style_source": "text:a calm older man",
        },
    ]

    generate.save_prompt_vectors(texts, tmp_path)

    description = generate.prompt_vector_stem("text:a calm older man")
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        ["alice.speaker.npy", f"{description}.style.npy"]
    )
    assert np.load(tmp_path / "alice.speaker.npy").shape == (4,)


def test_an_override_vector_is_not_written_back_out(encoder, tmp_path, monkeypatch):
    model = SimpleNamespace(spk_emb_dim=4, style_emb_dim=3)
    monkeypatch.setattr(generate, "load_speaker_vector", lambda *args: torch.ones(1, 4))
    args = prompt_args(ref_audio="alice.wav", speaker_vector="vectors/000000010.npy")

    conditioned = generate.attach_condition_vectors([row()], args, model, encoder, "cpu")
    # A directory of its own: the encoder fixture keeps its stand-in model files in tmp_path.
    saved = tmp_path / "vectors"
    generate.save_prompt_vectors(conditioned, saved)

    assert encoder.speaker_model.calls == []
    assert [path.name for path in saved.iterdir()] == ["alice.style.npy"]

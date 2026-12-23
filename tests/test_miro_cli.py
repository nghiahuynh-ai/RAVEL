import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import generate  # noqa: E402
import generate_by_metadata  # noqa: E402
import generate_long_by_metadata  # noqa: E402


OPTIONS = {"reward_bins": [63, 47], "negative_reward_bins": [0, 2], "reward_guidance_scale": 0.0}
FLAGS = ["--reward-bins", "63", "47", "--negative-reward-bins", "0", "2", "--reward-guidance-scale", "0"]


@pytest.mark.parametrize("entrypoint", [generate, generate_by_metadata, generate_long_by_metadata])
def test_all_generation_parsers_expose_explicit_reward_controls(entrypoint, monkeypatch):
    required = [entrypoint.__name__, "--momovoice-checkpoint", "model.ckpt", "--output-dir", "outputs"]
    monkeypatch.setattr(sys, "argv", required + FLAGS)

    args = entrypoint.parse_args()

    assert generate_by_metadata.reward_kwargs_from_args(args) == OPTIONS


@pytest.mark.parametrize("entrypoint", [generate, generate_by_metadata, generate_long_by_metadata])
def test_omitting_reward_flags_preserves_model_defaults(entrypoint, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", [entrypoint.__name__, "--momovoice-checkpoint", "model.ckpt", "--output-dir", "outputs"]
    )

    args = entrypoint.parse_args()

    assert args.reward_bins is None and args.negative_reward_bins is None and args.reward_guidance_scale is None
    assert generate_by_metadata.reward_kwargs_from_args(args) == {}


@pytest.mark.parametrize(
    "flags",
    [
        ["--reward-bins", "-1", "63"],
        ["--negative-reward-bins", "0", "-1"],
        ["--reward-guidance-scale", "-1"],
        ["--reward-guidance-scale", "nan"],
        ["--reward-guidance-scale", "inf"],
    ],
)
def test_parser_rejects_invalid_reward_controls(flags):
    parser = generate_by_metadata.build_argument_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["--momovoice-checkpoint", "model.ckpt", "--output-dir", "outputs", *flags])


class RecordingModel:
    def __init__(self):
        self.calls = []

    def to(self, _device):
        return self

    def synthesise(self, x, x_lengths, **kwargs):
        self.calls.append(kwargs)
        return {
            "mel": torch.zeros(x.shape[0], 3, 2),
            "mel_lengths": torch.full_like(x_lengths, 2),
            "rtf": 0.1,
        }


def fake_process_texts(texts, **_kwargs):
    return {
        "x": torch.ones(len(texts), 1, dtype=torch.long),
        "x_lengths": torch.ones(len(texts), dtype=torch.long),
        "x_orig": texts,
        "x_phones": ["phones"] * len(texts),
    }


@pytest.mark.parametrize("mode", ["parallel", "streaming"])
def test_batch_synthesis_passes_reward_controls_to_model(mode, monkeypatch):
    monkeypatch.setattr(generate_by_metadata, "process_texts", fake_process_texts)
    monkeypatch.setattr(generate_by_metadata, "to_waveform", lambda *_args: np.zeros(8, dtype=np.float32))
    model = RecordingModel()
    vocoder = SimpleNamespace(to=lambda _device: None)

    outputs = generate_by_metadata.synthesise_batch(
        ["first", "second"], model, vocoder, "cpu", n_timesteps=2, temperature=1.0,
        length_scale=1.0, speaker_vectors=None, style_vectors=None, generation_mode=mode, lang="en", **OPTIONS,
    )

    assert len(outputs) == 2
    assert model.calls[0]["generation_mode"] == mode
    assert {name: model.calls[0][name] for name in OPTIONS} == OPTIONS


def test_default_synthesis_does_not_send_new_arguments_to_legacy_model(monkeypatch):
    monkeypatch.setattr(generate_by_metadata, "process_texts", fake_process_texts)
    model = RecordingModel()

    generate_by_metadata.synthesise(
        ["text"], model, "cpu", n_timesteps=2, temperature=1.0, length_scale=1.0, lang="en"
    )

    assert all(name not in model.calls[0] for name in OPTIONS)


def test_batch_recovery_keeps_reward_controls_after_splitting(monkeypatch):
    calls = []

    def fake_synthesis(texts, *_args, **kwargs):
        calls.append((len(texts), {name: kwargs[name] for name in OPTIONS}))
        if len(texts) > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [{"waveform": np.zeros(8), "start_t": dt.datetime.now(), "rtf": 0.1}]

    monkeypatch.setattr(generate_by_metadata, "synthesise_batch", fake_synthesis)
    stats = {"rtfs": [], "rtfs_w": [], "gpu_retries": 0, "failed": 0, "splits": 0}

    results = generate_by_metadata.synthesise_with_recovery(
        [{"text": "first"}, {"text": "second"}], None, None, "cpu",
        speaker_vector=None, style_vector=None, memory_estimator=generate_by_metadata.MemoryEstimator(),
        max_oom_wait_seconds=0.0, sample_rate=24000, stats=stats, synth_kwargs=OPTIONS,
    )

    assert len(results) == 2 and stats["splits"] == 1
    assert calls == [(2, OPTIONS), (1, OPTIONS), (1, OPTIONS)]


def test_scored_metadata_does_not_implicitly_request_reference_quality(tmp_path):
    metadata = tmp_path / "scored.txt"
    metadata.write_text("audio.wav|speaker.npy|style.npy|Say these words.|0.9|1.1\n", encoding="utf-8")
    args = SimpleNamespace(texts=None, text_file=str(metadata), lang="en", max_texts=None)

    rows = generate_by_metadata.load_texts(args)

    assert rows[0]["text"] == "Say these words."
    assert rows[0]["speaker_vector_path"] == "speaker.npy"
    assert all(name not in rows[0] for name in OPTIONS)
    assert generate_by_metadata.reward_kwargs_from_args(args) == {}


@pytest.mark.parametrize("entrypoint", [generate, generate_by_metadata, generate_long_by_metadata])
def test_generation_entrypoints_forward_controls_to_recovery(entrypoint, tmp_path, monkeypatch):
    metadata = tmp_path / "scored.txt"
    metadata.write_text("audio.wav|speaker.npy|style.npy|Hello.|0.9|1.1\n", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", [
            entrypoint.__name__, "--momovoice-checkpoint", "model.ckpt", "--output-dir", str(tmp_path),
            "--text-file", str(metadata), *FLAGS,
        ],
    )
    rows = [{"text": "Hello.", "basename": "audio", "speaker_vector_path": "speaker.npy",
             "style_vector_path": "style.npy"}]
    model = SimpleNamespace(generator=SimpleNamespace(inference_mode="parallel"))
    monkeypatch.setattr(generate_by_metadata, "load_texts", lambda _args: rows)
    monkeypatch.setattr(generate_by_metadata, "load_momovoice_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(generate_by_metadata, "configure_sampling", lambda *_args: None)
    monkeypatch.setattr(generate_by_metadata, "configure_streaming", lambda *_args: None)
    monkeypatch.setattr(generate_by_metadata, "save_to_folder", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(entrypoint, "load_vocos", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(generate, "load_prompted_texts", lambda _args: rows)
    monkeypatch.setattr(generate, "attach_condition_vectors", lambda texts, *_args: texts)
    monkeypatch.setattr(generate, "PromptEncoder", lambda *_args, **_kwargs: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(generate_long_by_metadata, "load_long_texts", lambda _args: rows)
    monkeypatch.setattr(generate_long_by_metadata.sf, "write", lambda *_args, **_kwargs: None)
    captured = []

    def recover(batch, *_args, **kwargs):
        captured.append(kwargs["synth_kwargs"])
        return [(item, {"waveform": np.zeros(8), "rtf": 0.1}) for item in batch]

    monkeypatch.setattr(generate_by_metadata, "synthesise_with_recovery", recover)

    entrypoint.main()

    assert captured
    assert {name: captured[0][name] for name in OPTIONS} == OPTIONS

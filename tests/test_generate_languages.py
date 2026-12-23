import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import generate_by_metadata


def test_generation_output_dir_is_keyed_by_generation_parameters():
    output_dir = generate_by_metadata.generation_output_dir(
        "outputs",
        "/models/step_0579999.ckpt",
        "vi",
        10,
        0,
        32,
        1.0,
        "parallel",
    )

    assert output_dir == Path("outputs/VI_0579999_000000010_000000000_32_1.0_parallel")


def test_output_vector_index_is_read_from_the_vector_filename():
    assert generate_by_metadata.output_vector_index("vectors/speaker-000000010.npy", "speaker") == 10
    assert generate_by_metadata.output_vector_index("vectors/style-000000000.npy", "style") == 0


def test_tapered_output_directory_includes_the_schedule_and_power():
    output_dir = generate_by_metadata.generation_output_dir(
        "outputs",
        "/models/step_0579999.ckpt",
        "vi",
        10,
        0,
        16,
        1.0,
        "parallel",
        sampling_scheduler="tapered",
        sampling_power=2.0,
    )
    assert output_dir.name == "VI_0579999_000000010_000000000_16_1.0_parallel_tapered_p2"


def test_generation_parser_exposes_sampling_overrides_and_preserves_checkpoint_defaults():
    parser = generate_by_metadata.build_argument_parser()
    required = ["--momovoice-checkpoint", "model.ckpt", "--output-dir", "outputs"]
    defaults = parser.parse_args(required)
    assert defaults.sampling_scheduler is None
    assert defaults.sampling_power is None

    tapered = parser.parse_args(required + ["--sampling-scheduler", "tapered", "--sampling-power", "4"])
    assert tapered.sampling_scheduler == "tapered"
    assert tapered.sampling_power == 4.0


def test_process_text_selects_the_training_compatible_cleaner(monkeypatch):
    calls = []

    def fake_text_to_sequence(text, lang, cleaner_names):
        calls.append((text, lang, cleaner_names))
        return [1, 2], "ignored"

    monkeypatch.setattr(generate_by_metadata, "text_to_sequence", fake_text_to_sequence)

    generate_by_metadata.process_text("Hello.", device="cpu", lang="en")
    generate_by_metadata.process_text("Xin chào.", device="cpu", lang="vi")

    assert calls == [
        ("Hello.", "en", ["english_cleaners2"]),
        ("Xin chào.", "vi", ["vietnamese_cleaners"]),
    ]


def test_english_text_files_do_not_use_the_vietnamese_normalizer(tmp_path, monkeypatch):
    text_file = tmp_path / "texts.txt"
    text_file.write_text("item.wav|Dr. Smith has two apples.\n", encoding="utf-8")
    args = SimpleNamespace(texts=None, text_file=str(text_file), lang="en", max_texts=None)

    monkeypatch.setattr(generate_by_metadata, "text_normalize", lambda _: (_ for _ in ()).throw(AssertionError("unexpected")))

    assert generate_by_metadata.load_texts(args) == [{"text": "Dr. Smith has two apples.", "basename": "item"}]


def test_scored_metadata_preserves_transcript_vectors_and_source_basename(tmp_path):
    metadata_directory = tmp_path / "CV3-Eval-filelists"
    metadata_directory.mkdir()
    text_file = metadata_directory / "en.txt"
    args = SimpleNamespace(texts=None, text_file=str(text_file), lang="en", max_texts=None)
    metadata = "/data/CV3-Eval/data/subjective_zeroshot/clip.wav|speaker.npy|style.npy|Say these words."
    expected = [{
        "text": "Say these words.",
        "basename": "subjective_zeroshot/subjective_zeroshot_clip",
        "speaker_vector_path": "speaker.npy",
        "style_vector_path": "style.npy",
    }]

    for suffix in ("", "|0.12|4.3", "|0.12|", "||4.3"):
        text_file.write_text(f"{metadata}{suffix}\n", encoding="utf-8")
        assert generate_by_metadata.load_texts(args) == expected


def test_process_texts_pads_rows_to_the_longest_sequence(monkeypatch):
    monkeypatch.setattr(
        generate_by_metadata,
        "text_to_sequence",
        lambda text, lang, cleaner_names: ([1] * len(text), "ignored"),
    )

    batch = generate_by_metadata.process_texts(["abc", "a"], device="cpu", lang="en")

    # intersperse() puts a blank between phonemes and at both ends: 2n + 1.
    assert batch["x"].shape == (2, 7)
    assert batch["x_lengths"].tolist() == [7, 3]
    assert batch["x"][1, 3:].tolist() == [0, 0, 0, 0]
    assert batch["x_orig"] == ["abc", "a"]


def test_build_batches_groups_similar_lengths_without_losing_items():
    items = [{"text": "x" * length, "index": index} for index, length in enumerate([50, 1, 40, 2, 30, 3])]

    batches = generate_by_metadata.build_batches(items, batch_size=2)

    assert [[item["index"] for item in batch] for batch in batches] == [[1, 3], [5, 4], [2, 0]]
    assert generate_by_metadata.build_batches(items, batch_size=2, length_bucketing=False) == [
        items[0:2], items[2:4], items[4:6],
    ]
    assert generate_by_metadata.build_batches(items, batch_size=1) == [[item] for item in items]


def test_output_filename_prefers_the_basename_over_the_position():
    assert generate_by_metadata.output_filename({"basename": "clip-7", "index": 2}) == "clip-7"
    assert generate_by_metadata.output_filename({"basename": None, "index": 2}) == "2"


def test_a_batch_that_does_not_fit_is_split_instead_of_dropped(monkeypatch):
    """An OOM means this batch was too big, not that any single item is too big."""
    attempted = []

    def fake_synthesise_batch(texts, model, vocoder, device, **kwargs):
        attempted.append(len(texts))
        if len(texts) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [
            {
                "start_t": dt.datetime.now(),
                "waveform": np.zeros(24000, dtype=np.float32),
                "rtf": 0.5,
                "cgl_ms": [10.0, 20.0],
                "ttfc_ms": 30.0,
                "ttfc_w_ms": 35.0,
            }
            for _ in texts
        ]

    monkeypatch.setattr(generate_by_metadata, "synthesise_batch", fake_synthesise_batch)
    batch = [{"text": "text", "index": index, "basename": None} for index in range(4)]
    stats = {"rtfs": [], "rtfs_w": [], "gpu_retries": 0, "failed": 0, "splits": 0}

    results = generate_by_metadata.synthesise_with_recovery(
        batch, model=None, vocoder=None, device="cpu",
        speaker_vector=None, style_vector=None,
        memory_estimator=generate_by_metadata.MemoryEstimator(), max_oom_wait_seconds=0.0,
        sample_rate=24000, stats=stats, synth_kwargs={},
    )

    assert [item["index"] for item, _ in results] == [0, 1, 2, 3]
    assert attempted == [4, 2, 2]
    assert stats["splits"] == 1
    assert stats["failed"] == 0
    # Two successful sub-batches, each timed once despite containing two items.
    assert stats["cgl_ms"] == [10.0, 20.0, 10.0, 20.0]
    assert stats["ttfc_ms"] == [30.0, 30.0]
    assert stats["ttfc_w_ms"] == [35.0, 35.0]


def test_a_single_item_that_never_fits_is_skipped_not_raised(monkeypatch):
    def always_oom(texts, model, vocoder, device, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(generate_by_metadata, "synthesise_batch", always_oom)
    stats = {"rtfs": [], "rtfs_w": [], "gpu_retries": 0, "failed": 0, "splits": 0}

    results = generate_by_metadata.synthesise_with_recovery(
        [{"text": "text", "index": 0, "basename": None}], model=None, vocoder=None, device="cpu",
        speaker_vector=None, style_vector=None,
        memory_estimator=generate_by_metadata.MemoryEstimator(), max_oom_wait_seconds=0.0,
        sample_rate=24000, stats=stats, synth_kwargs={},
    )

    assert results == []
    assert stats["failed"] == 1
    assert not stats.get("cgl_ms")
    assert not stats.get("ttfc_ms")

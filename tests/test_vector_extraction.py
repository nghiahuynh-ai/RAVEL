import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.vector_extraction import pending_entries, save_vector


def test_vector_extraction_uses_the_requested_metadata_field(tmp_path):
    speaker_path = tmp_path / "vectors" / "speaker.npy"
    style_path = tmp_path / "vectors" / "style.npy"
    filelist = tmp_path / "train.txt"
    filelist.write_text(f"audio.wav|{speaker_path}|{style_path}|text\n", encoding="utf-8")

    entry = ["audio.wav", str(speaker_path), str(style_path), "text"]
    assert list(pending_entries(filelist, vector_field=1)) == [entry]
    save_vector(np.array([0.1, 0.2]), speaker_path)
    assert list(pending_entries(filelist, vector_field=1)) == []
    assert list(pending_entries(filelist, vector_field=2)) == [entry]
    assert np.allclose(np.load(speaker_path), np.array([0.1, 0.2], dtype=np.float32))


def test_vector_extraction_rejects_non_vector_outputs(tmp_path):
    with pytest.raises(ValueError, match="one-dimensional"):
        save_vector(np.ones((1, 2)), tmp_path / "vector.npy")


def test_extraction_scripts_skip_existing_targets_without_loading_models(tmp_path, monkeypatch, capsys):
    from scripts.extract_speaker_vectors import main as extract_speaker_vectors
    from scripts.extract_style_vectors import main as extract_style_vectors

    speaker_path = tmp_path / "speaker.npy"
    style_path = tmp_path / "style.npy"
    save_vector(np.array([0.1]), speaker_path)
    save_vector(np.array([0.2]), style_path)
    filelist = tmp_path / "train.txt"
    filelist.write_text(f"audio.wav|{speaker_path}|{style_path}|text\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_speaker_vectors.py",
            "--filelist",
            str(filelist),
            "--repository-path",
            str(tmp_path / "missing_w2v_repository"),
            "--checkpoint",
            str(tmp_path / "missing_checkpoint.pth"),
            "--skip-existing",
        ],
    )
    extract_speaker_vectors()
    assert "All speaker-vector files already exist." in capsys.readouterr().out

    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_style_vectors.py", "--filelist", str(filelist), "--skip-existing"],
    )
    extract_style_vectors()
    assert "All style-vector files already exist." in capsys.readouterr().out


def test_speaker_extraction_processes_filelist_in_batches(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from scripts import extract_speaker_vectors

    filelist = tmp_path / "train.txt"
    output_paths = [tmp_path / f"speaker-{index}.npy" for index in range(3)]
    filelist.write_text(
        "".join(
            f"audio-{index}.wav|{output_path}|style-{index}.npy|text\n"
            for index, output_path in enumerate(output_paths)
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint.pth"
    config = tmp_path / "train.yaml"
    checkpoint.touch()
    config.touch()

    class SpeakerModel:
        def __init__(self):
            self.batch_shapes = []

        def __call__(self, audio):
            self.batch_shapes.append(tuple(audio.shape))
            return torch.stack((audio.sum(dim=1), audio[:, 0]), dim=1)

    model = SpeakerModel()
    samples = {
        "audio-0.wav": torch.tensor([1.0, 2.0]),
        "audio-1.wav": torch.tensor([3.0, 4.0, 5.0]),
        "audio-2.wav": torch.tensor([6.0]),
    }
    monkeypatch.setattr(
        extract_speaker_vectors,
        "load_speaker_model",
        lambda *args: (model, 16000, None),
    )
    monkeypatch.setattr(extract_speaker_vectors, "load_audio", lambda path, *_: samples[path])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_speaker_vectors.py",
            "--filelist",
            str(filelist),
            "--repository-path",
            str(tmp_path),
            "--checkpoint",
            str(checkpoint),
            "--config",
            str(config),
            "--device",
            "cpu",
            "--batch-size",
            "2",
        ],
    )

    extract_speaker_vectors.main()

    # Bucketed by length: the 1- and 2-sample clips share a batch, the 3-sample one follows.
    assert model.batch_shapes == [(2, 2), (1, 3)]
    assert np.allclose(np.load(output_paths[0]), [3.0, 1.0])
    assert np.allclose(np.load(output_paths[1]), [12.0, 3.0])
    assert np.allclose(np.load(output_paths[2]), [6.0, 6.0])


def test_style_extraction_processes_filelist_in_batches(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from scripts import extract_style_vectors

    filelist = tmp_path / "train.txt"
    output_paths = [tmp_path / f"style-{index}.npy" for index in range(3)]
    filelist.write_text(
        "".join(
            f"audio-{index}.wav|speaker-{index}.npy|{output_path}|text\n"
            for index, output_path in enumerate(output_paths)
        ),
        encoding="utf-8",
    )

    class StyleModel:
        def __init__(self):
            self.calls = []

        def __call__(self, *, audio, audio_lens, freeze_audio_encoder):
            self.calls.append((tuple(audio.shape), audio_lens.cpu().tolist(), freeze_audio_encoder))
            return torch.stack((audio_lens.float(), audio[:, 0]), dim=1), None, None

    model = StyleModel()
    samples = {
        "audio-0.wav": torch.tensor([1.0, 2.0]),
        "audio-1.wav": torch.tensor([3.0, 4.0, 5.0]),
        "audio-2.wav": torch.tensor([6.0]),
    }
    monkeypatch.setattr(extract_style_vectors, "load_clsp_model", lambda *args: model)
    monkeypatch.setattr(extract_style_vectors, "load_audio", lambda path, *_: samples[path])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_style_vectors.py",
            "--filelist",
            str(filelist),
            "--device",
            "cpu",
            "--batch-size",
            "2",
        ],
    )

    extract_style_vectors.main()

    assert model.calls == [((2, 2), [1, 2], True), ((1, 3), [3], True)]
    assert np.allclose(np.load(output_paths[0]), [2.0, 1.0])
    assert np.allclose(np.load(output_paths[1]), [3.0, 3.0])
    assert np.allclose(np.load(output_paths[2]), [1.0, 6.0])


def write_caption_metadata(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_style_extraction_embeds_metadata_captions(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from scripts import extract_style_vectors

    output_paths = [tmp_path / "styles" / "finegrained" / f"style-{index}.npy" for index in range(3)]
    filelist = tmp_path / "test-finegrained.txt"
    filelist.write_text(
        "".join(
            f"audio-{index}.wav|speaker-{index}.npy|{output_path}|transcript\n"
            for index, output_path in enumerate(output_paths)
        ),
        encoding="utf-8",
    )
    # The metadata names its own audio path; only style_npy ties a row to the filelist.
    # style-2 has no row, so it must be reported rather than embedded.
    metadata = tmp_path / "test-finegrained.jsonl"
    captions = {output_paths[0]: "a long fine-grained description", output_paths[1]: "short one"}
    write_caption_metadata(
        metadata,
        [
            {"audio": f"/elsewhere/{index}.wav", "style_npy": str(path), "caption_type": "finegrained", "caption": caption}
            for index, (path, caption) in enumerate(reversed(captions.items()))
        ],
    )

    calls = []

    def model(*, text, freeze_text_encoder):
        calls.append((list(text), freeze_text_encoder))
        return None, torch.tensor([[float(len(t)), 0.0] for t in text]), None

    monkeypatch.setattr(extract_style_vectors, "load_clsp_model", lambda *args: model)
    monkeypatch.setattr(
        extract_style_vectors, "load_audio", lambda *args: pytest.fail("text extraction must not read audio")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_style_vectors.py",
            "--filelist", str(filelist),
            "--source", "text",
            "--metadata", str(metadata),
            "--device", "cpu",
            "--batch-size", "2",
        ],
    )

    extract_style_vectors.main()

    # One batch of both captions, shortest first.
    assert calls == [(["short one", "a long fine-grained description"], True)]
    for output_path, caption in captions.items():
        assert np.allclose(np.load(output_path), [len(caption), 0.0])
    assert not output_paths[2].exists()
    output = capsys.readouterr()
    assert f"Skipping {output_paths[2]}: no caption" in output.out + output.err
    assert "Skipped 1 entry with no caption" in output.out


def test_style_extraction_from_text_requires_metadata(tmp_path, monkeypatch):
    from scripts import extract_style_vectors

    filelist = tmp_path / "test.txt"
    filelist.write_text(f"a.wav|s.npy|{tmp_path / 'style.npy'}|text\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["extract_style_vectors.py", "--filelist", str(filelist), "--source", "text"])
    with pytest.raises(SystemExit):
        extract_style_vectors.main()


def test_style_extraction_from_unmatched_metadata_never_loads_the_model(tmp_path, monkeypatch, capsys):
    from scripts import extract_style_vectors

    # A global filelist paired with fine-grained metadata: the style paths never meet.
    filelist = tmp_path / "test-global.txt"
    filelist.write_text(f"a.wav|s.npy|{tmp_path / 'global' / 'a.npy'}|text\n", encoding="utf-8")
    metadata = tmp_path / "test-finegrained.jsonl"
    write_caption_metadata(
        metadata,
        [
            {"style_npy": str(tmp_path / "finegrained" / "a.npy"), "caption_type": "finegrained", "caption": "f"},
            # Right path, but no caption to embed.
            {"style_npy": str(tmp_path / "global" / "a.npy"), "caption_type": "global", "caption": ""},
        ],
    )
    monkeypatch.setattr(extract_style_vectors, "load_clsp_model", lambda *args: pytest.fail("model loaded"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_style_vectors.py", "--filelist", str(filelist), "--source", "text", "--metadata", str(metadata)],
    )

    extract_style_vectors.main()

    assert "No pending entry has a caption" in capsys.readouterr().out


def test_caption_metadata_rejects_conflicting_rows(tmp_path):
    from scripts.extract_style_vectors import load_captions

    metadata = tmp_path / "test.jsonl"
    write_caption_metadata(
        metadata,
        [
            {"style_npy": "/s/a.npy", "caption": "same"},
            {"style_npy": "/s//a.npy", "caption": "same"},
            {"style_npy": "/s/b.npy", "caption": "one"},
        ],
    )
    assert load_captions(metadata) == {"/s/a.npy": "same", "/s/b.npy": "one"}

    write_caption_metadata(metadata, [{"style_npy": "/s/a.npy", "caption": "one"}, {"style_npy": "/s/a.npy", "caption": "two"}])
    with pytest.raises(ValueError, match="different caption"):
        load_captions(metadata)


def test_pending_entries_lists_each_directory_once(tmp_path, monkeypatch):
    from scripts import vector_extraction

    directory = tmp_path / "vectors"
    directory.mkdir()
    count = 40
    for index in range(0, count, 2):
        save_vector(np.array([float(index)]), directory / f"speaker-{index}.npy")
    (directory / "speaker-1.npy").mkdir()

    filelist = tmp_path / "train.txt"
    filelist.write_text(
        "".join(
            f"audio-{index}.wav|{directory / f'speaker-{index}.npy'}|style-{index}.npy|text\n"
            for index in range(count)
        ),
        encoding="utf-8",
    )

    scanned = []
    real_scandir = os.scandir
    monkeypatch.setattr(
        vector_extraction.os, "scandir", lambda path: (scanned.append(str(path)), real_scandir(path))[1]
    )

    pending = list(vector_extraction.pending_entries(filelist, vector_field=1))

    # Odd indices were never written, and the directory named speaker-1.npy is not a vector.
    assert [entry[0] for entry in pending] == [f"audio-{index}.wav" for index in range(1, count, 2)]
    assert scanned == [str(directory)], "each output directory must be listed exactly once"
    assert len(list(vector_extraction.pending_entries(filelist, vector_field=1, overwrite=True))) == count


def test_pending_entries_streams_without_reading_the_whole_filelist(tmp_path, monkeypatch):
    from scripts import vector_extraction

    # Entries are buffered a chunk at a time, so the tail of the file is untouched
    # until the consumer asks for it.
    monkeypatch.setattr(vector_extraction, "PREFETCH_ENTRIES", 2)

    filelist = tmp_path / "train.txt"
    filelist.write_text(
        f"a.wav|{tmp_path / 'a.npy'}|{tmp_path / 'sa.npy'}|text\n"
        f"b.wav|{tmp_path / 'b.npy'}|{tmp_path / 'sb.npy'}|text\n"
        "this line is not valid metadata\n",
        encoding="utf-8",
    )

    entries = vector_extraction.pending_entries(filelist, vector_field=1)
    assert next(entries)[0] == "a.wav"
    assert next(entries)[0] == "b.wav"
    with pytest.raises(ValueError, match="Invalid metadata"):
        next(entries)


def test_pending_entries_handles_missing_directories_and_relative_paths(tmp_path, monkeypatch):
    from scripts import vector_extraction

    monkeypatch.chdir(tmp_path)
    save_vector(np.array([0.1]), tmp_path / "here.npy")
    filelist = tmp_path / "train.txt"
    filelist.write_text(
        f"a.wav|here.npy|style.npy|text\n"
        f"b.wav|{tmp_path / 'absent' / 'gone.npy'}|style.npy|text\n",
        encoding="utf-8",
    )

    pending = vector_extraction.pending_entries(filelist, vector_field=1)
    assert [entry[0] for entry in pending] == ["b.wav"]


def test_speaker_extraction_skips_audio_that_disappeared(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from scripts import extract_speaker_vectors

    filelist = tmp_path / "train.txt"
    output_paths = [tmp_path / f"speaker-{index}.npy" for index in range(3)]
    filelist.write_text(
        "".join(
            f"audio-{index}.wav|{output_path}|style-{index}.npy|text\n"
            for index, output_path in enumerate(output_paths)
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint.pth"
    config = tmp_path / "train.yaml"
    checkpoint.touch()
    config.touch()

    # audio-1 was converted to .flac mid-run; audio-2 is caught half-written.
    samples = {"audio-0.wav": torch.tensor([1.0, 2.0])}
    errors = {
        "audio-1.wav": FileNotFoundError("audio-1.wav"),
        "audio-2.wav": RuntimeError("Error opening 'audio-2.wav': File contains data in an unknown format."),
    }

    def load_audio(audio_path, *_):
        if audio_path in samples:
            return samples[audio_path]
        # Neither the .wav nor its .flac sibling is there.
        raise errors.get(audio_path, FileNotFoundError(audio_path))

    monkeypatch.setattr(
        extract_speaker_vectors,
        "load_speaker_model",
        lambda *args: (lambda audio: torch.stack((audio.sum(dim=1), audio[:, 0]), dim=1), 16000, None),
    )
    monkeypatch.setattr(extract_speaker_vectors, "load_audio", load_audio)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_speaker_vectors.py",
            "--filelist", str(filelist),
            "--repository-path", str(tmp_path),
            "--checkpoint", str(checkpoint),
            "--config", str(config),
            "--device", "cpu",
            "--batch-size", "2",
        ],
    )

    extract_speaker_vectors.main()

    assert np.allclose(np.load(output_paths[0]), [3.0, 1.0])
    assert not output_paths[1].exists()
    assert not output_paths[2].exists()
    output = capsys.readouterr().out + capsys.readouterr().err
    assert "Skipped 2 file(s)" in output


def test_style_extraction_skips_audio_that_disappeared(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from scripts import extract_style_vectors

    filelist = tmp_path / "train.txt"
    output_paths = [tmp_path / f"style-{index}.npy" for index in range(2)]
    filelist.write_text(
        "".join(
            f"audio-{index}.wav|speaker-{index}.npy|{output_path}|text\n"
            for index, output_path in enumerate(output_paths)
        ),
        encoding="utf-8",
    )

    def load_audio(audio_path, *_):
        # audio-0 is gone in both formats; audio-1 survives only as .flac.
        if audio_path.startswith("audio-0"):
            raise FileNotFoundError(audio_path)
        if audio_path.endswith(".wav"):
            raise RuntimeError(f"Error opening '{audio_path}': System error.")
        return torch.tensor([6.0])

    monkeypatch.setattr(
        extract_style_vectors,
        "load_clsp_model",
        lambda *args: (
            lambda *, audio, audio_lens, freeze_audio_encoder: (
                torch.stack((audio_lens.float(), audio[:, 0]), dim=1),
                None,
                None,
            )
        ),
    )
    monkeypatch.setattr(extract_style_vectors, "load_audio", load_audio)
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_style_vectors.py", "--filelist", str(filelist), "--device", "cpu", "--batch-size", "2"],
    )

    extract_style_vectors.main()

    assert not output_paths[0].exists()
    assert np.allclose(np.load(output_paths[1]), [1.0, 6.0])
    assert "Skipped 1 file(s)" in capsys.readouterr().out


def test_readable_audio_falls_back_to_the_flac_sibling(tmp_path):
    from scripts.vector_extraction import readable_audio

    attempted = []

    def load(audio_path):
        attempted.append(audio_path)
        if audio_path.endswith(".wav"):
            raise RuntimeError(f"Error opening '{audio_path}': System error.")
        return audio_path

    batch = [[f"/corpus/shard/clip-{index}.wav", "s.npy", "t.npy", "text"] for index in range(3)]
    entries, audio, unreadable = readable_audio(batch, load)

    assert entries == batch
    assert audio == [f"/corpus/shard/clip-{index}.flac" for index in range(3)]
    assert unreadable == []
    # The filelist's own path leads once; after that the directory is known to be flac.
    assert attempted == [
        "/corpus/shard/clip-0.wav",
        "/corpus/shard/clip-0.flac",
        "/corpus/shard/clip-1.flac",
        "/corpus/shard/clip-2.flac",
    ]


def test_readable_audio_memo_is_per_directory_and_spans_batches(tmp_path):
    from scripts.vector_extraction import readable_audio

    attempted = []

    def load(audio_path):
        attempted.append(audio_path)
        if audio_path.endswith(".wav"):
            raise FileNotFoundError(audio_path)
        return audio_path

    preferred = {}
    readable_audio([["/a/one.wav", "s.npy", "t.npy", "x"]], load, preferred)
    attempted.clear()
    # Same directory in a later batch: no failed .wav open. A new directory pays one.
    readable_audio([["/a/two.wav", "s.npy", "t.npy", "x"], ["/b/one.wav", "s.npy", "t.npy", "x"]], load, preferred)

    assert attempted == ["/a/two.flac", "/b/one.wav", "/b/one.flac"]
    assert preferred == {"/a": ".flac", "/b": ".flac"}


def test_readable_audio_reports_the_filelist_path_when_both_fail(tmp_path):
    from scripts.vector_extraction import audio_candidates, readable_audio

    def load(audio_path):
        raise FileNotFoundError(f"missing {audio_path}")

    batch = [["/corpus/shard/clip.wav", "s.npy", "t.npy", "text"]]
    entries, audio, unreadable = readable_audio(batch, load)

    assert entries == [] and audio == []
    assert unreadable[0][0] == "/corpus/shard/clip.wav"
    assert "clip.wav" in str(unreadable[0][1])
    # An entry that already names a .flac has nothing to fall back to.
    assert audio_candidates("/corpus/shard/clip.flac") == ("/corpus/shard/clip.flac",)


def test_prefetch_computes_ahead_but_preserves_order():
    from scripts.vector_extraction import prefetch

    started, order = [], []
    lock = __import__("threading").Lock()

    def transform(item):
        with lock:
            started.append(item)
        return item * 10

    results = []
    for value in prefetch(range(6), transform, depth=2):
        results.append(value)
        # Later items are already in flight while this one is being consumed.
        order.append(len(started))

    assert results == [0, 10, 20, 30, 40, 50]
    assert order[0] >= 2, "prefetch must run ahead of the consumer"


def test_drain_reraises_write_failures():
    from concurrent.futures import ThreadPoolExecutor

    from scripts.vector_extraction import drain

    def boom():
        raise OSError("disk went away")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = deque([pool.submit(boom)])
        with pytest.raises(OSError, match="disk went away"):
            drain(futures)


def test_save_vector_creates_each_directory_once(tmp_path, monkeypatch):
    from scripts import vector_extraction

    made = []
    real_mkdir = Path.mkdir

    def counting(self, *args, **kwargs):
        made.append(str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", counting)

    created = set()
    for index in range(5):
        vector_extraction.save_vector(np.array([float(index)]), tmp_path / "out" / f"v{index}.npy", created)
    vector_extraction.save_vector(np.array([9.0]), tmp_path / "other" / "v.npy", created)

    assert made == [str(tmp_path / "out"), str(tmp_path / "other")]
    assert np.allclose(np.load(tmp_path / "out" / "v3.npy"), [3.0])
    # No temporary files survive a successful write.
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [f"v{i}.npy" for i in range(5)]


def test_readable_audio_parallel_loading_preserves_order():
    from concurrent.futures import ThreadPoolExecutor

    from scripts.vector_extraction import readable_audio

    def load(audio_path):
        if audio_path.endswith(".wav"):
            raise FileNotFoundError(audio_path)
        return audio_path

    batch = [[f"/d/clip-{i}.wav", "s.npy", "t.npy", "x"] for i in range(12)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries, audio, unreadable = readable_audio(batch, load, {}, pool)

    assert unreadable == []
    assert entries == batch
    assert audio == [f"/d/clip-{i}.flac" for i in range(12)]


def test_shards_are_disjoint_and_cover_the_filelist(tmp_path):
    import argparse as _argparse

    from scripts.vector_extraction import pending_entries, shard_argument

    filelist = tmp_path / "train.txt"
    count = 50
    filelist.write_text(
        "".join(
            f"audio-{i}.wav|{tmp_path / f'spk-{i}.npy'}|{tmp_path / f'sty-{i}.npy'}|text\n" for i in range(count)
        ),
        encoding="utf-8",
    )

    whole = [e[0] for e in pending_entries(filelist, vector_field=1)]
    shards = [[e[0] for e in pending_entries(filelist, vector_field=1, shard=(i, 4))] for i in range(4)]

    assert sorted(sum(shards, [])) == sorted(whole)
    assert sum(len(s) for s in shards) == count, "shards must not overlap"
    assert all(shards), "every shard gets work"

    # A shard's membership depends only on line position, so finishing work elsewhere
    # never moves an entry between shards.
    save_vector(np.array([1.0]), tmp_path / "spk-0.npy")
    assert [e[0] for e in pending_entries(filelist, vector_field=1, shard=(1, 4))] == shards[1]

    assert shard_argument("2/8") == (2, 8)
    for bad in ("3", "4/4", "-1/4", "a/4", "1/0"):
        with pytest.raises(_argparse.ArgumentTypeError):
            shard_argument(bad)


def test_extractors_stay_on_the_shared_pipeline():
    """Both extractors must route through extract_vectors rather than each growing a copy."""
    import inspect

    from scripts import extract_speaker_vectors, extract_style_vectors

    for module in (extract_speaker_vectors, extract_style_vectors):
        source = inspect.getsource(module)
        name = module.__name__
        assert "extract_vectors(" in source, f"{name} must use the shared pipeline"
        assert "add_common_arguments(" in source, f"{name} must use the shared CLI"
        # Pipeline internals belong in one place; a copy here is how the two drifted before.
        for leaked in ("ThreadPoolExecutor", "prefetch(", "drain(", "readable_audio(", "save_vector("):
            assert leaked not in source, f"{name} re-implements {leaked} instead of reusing it"


def test_common_arguments_are_identical_for_both_extractors():
    import argparse as _argparse

    from scripts.vector_extraction import add_common_arguments

    def flags(noun):
        parser = add_common_arguments(_argparse.ArgumentParser(), noun)
        return sorted(option for action in parser._actions for option in action.option_strings)

    assert flags("speaker") == flags("style")
    assert "--shard" in flags("speaker") and "--batch-size" in flags("speaker")


def test_bucketing_cuts_padding_and_keeps_every_entry(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from scripts import vector_extraction

    # Alternating short/long clips: the pathological case for in-order batching.
    lengths = [10, 100] * 16
    entries = [[f"a-{i}.wav", str(tmp_path / f"v-{i}.npy"), "s.npy", "t"] for i in range(len(lengths))]
    audio = {f"a-{i}.wav": torch.ones(n) for i, n in enumerate(lengths)}

    padded = []

    def embed(samples):
        width = max(s.shape[-1] for s in samples)
        padded.append(width * len(samples))
        return torch.stack([torch.tensor([s.shape[-1], 0.0]) for s in samples])

    def run(bucket_batches):
        padded.clear()
        skipped = vector_extraction.extract_vectors(
            iter(entries), lambda p: audio[p], embed, vector_field=1,
            description="t", model_name="m", batch_size=4, bucket_batches=bucket_batches,
        )
        return skipped, sum(padded)

    skipped_plain, cost_plain = run(1)      # window == one batch => no reordering
    skipped_bucket, cost_bucket = run(8)    # window of 8 batches => sorted

    assert skipped_plain == skipped_bucket == 0
    assert cost_bucket < cost_plain / 1.5, f"bucketing should cut padded work: {cost_plain} -> {cost_bucket}"
    # Every entry still gets its own vector, with the right length recorded.
    for i, n in enumerate(lengths):
        assert np.load(tmp_path / f"v-{i}.npy")[0] == n


def build_w2v_sv_checkout(tmp_path):
    """The directory layout w2v_sv_imports insists on before shadowing anything."""
    for relative in ("recipes/DeepASV", "deeplab/pretrained/audio2vector/module/transformers/src"):
        (tmp_path / relative).mkdir(parents=True)
    return tmp_path


def test_w2v_sv_imports_undoes_the_shadowing_the_bundled_transformers_needs(tmp_path, monkeypatch):
    """CLSP is loaded after the speaker model in generate.py, by the installed Transformers.

    The bundled 4.57 copy has to be shadowed in to build the speaker model, and it
    monkeypatches a two-argument smart_apply onto torch.nn.Module while doing so.
    Left behind, Transformers 5 finds the attribute already present, skips installing
    its own three-argument version, and calls the stale one on the next model load.
    """
    import types

    import torch

    from scripts import extract_speaker_vectors

    checkout = build_w2v_sv_checkout(tmp_path)
    installed = types.ModuleType("transformers")
    monkeypatch.setitem(sys.modules, "transformers", installed)
    monkeypatch.delitem(sys.modules, "transformers.utils", raising=False)
    path_before = list(sys.path)

    with extract_speaker_vectors.w2v_sv_imports(checkout):
        assert "transformers" not in sys.modules
        assert str(checkout / "deeplab/pretrained/audio2vector/module/transformers/src") in sys.path
        # Stand in for what the bundled copy does while it initializes a model.
        sys.modules["transformers"] = types.ModuleType("transformers")
        sys.modules["transformers.utils"] = types.ModuleType("transformers.utils")
        torch.nn.Module.smart_apply = lambda self, function: None

    assert sys.modules["transformers"] is installed
    assert "transformers.utils" not in sys.modules
    assert sys.path == path_before
    assert "smart_apply" not in vars(torch.nn.Module)


def test_w2v_sv_imports_restores_a_smart_apply_that_was_already_installed(tmp_path):
    import torch

    from scripts import extract_speaker_vectors

    def smart_apply(self, function, name=""):
        return None

    torch.nn.Module.smart_apply = smart_apply
    try:
        with extract_speaker_vectors.w2v_sv_imports(build_w2v_sv_checkout(tmp_path)):
            torch.nn.Module.smart_apply = lambda self, function: None
        assert torch.nn.Module.smart_apply is smart_apply
    finally:
        del torch.nn.Module.smart_apply

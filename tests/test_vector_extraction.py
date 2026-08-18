import sys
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

    assert pending_entries(filelist, vector_field=1) == [["audio.wav", str(speaker_path), str(style_path), "text"]]
    save_vector(np.array([0.1, 0.2]), speaker_path)
    assert pending_entries(filelist, vector_field=1) == []
    assert pending_entries(filelist, vector_field=2) == [["audio.wav", str(speaker_path), str(style_path), "text"]]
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

    assert model.batch_shapes == [(2, 3), (1, 1)]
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

    assert model.calls == [((2, 3), [2, 3], True), ((1, 1), [1], True)]
    assert np.allclose(np.load(output_paths[0]), [2.0, 1.0])
    assert np.allclose(np.load(output_paths[1]), [3.0, 3.0])
    assert np.allclose(np.load(output_paths[2]), [1.0, 6.0])

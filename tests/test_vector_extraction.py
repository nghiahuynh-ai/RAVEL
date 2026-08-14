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
        ],
    )
    extract_speaker_vectors()
    assert "All speaker-vector files already exist." in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["extract_style_vectors.py", "--filelist", str(filelist)])
    extract_style_vectors()
    assert "All style-vector files already exist." in capsys.readouterr().out

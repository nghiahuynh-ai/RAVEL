import sys
from pathlib import Path

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.data.filelist import (
    load_speaker_vector,
    load_style_vector,
    parse_filelist,
    stack_speaker_vectors,
    stack_style_vectors,
)


def test_filelist_loads_per_sample_speaker_and_style_vectors(tmp_path):
    first_speaker_vector = tmp_path / "first_speaker.npy"
    second_speaker_vector = tmp_path / "second_speaker.npy"
    first_style_vector = tmp_path / "first_style.npy"
    second_style_vector = tmp_path / "second_style.npy"
    np.save(first_speaker_vector, np.array([0.1, 0.2, 0.3], dtype=np.float64))
    np.save(second_speaker_vector, np.array([0.4, 0.5, 0.6], dtype=np.float32))
    np.save(first_style_vector, np.array([0.7, 0.8], dtype=np.float64))
    np.save(second_style_vector, np.array([0.9, 1.0], dtype=np.float32))

    filelist = tmp_path / "train.txt"
    filelist.write_text(
        f"audio_1.wav|{first_speaker_vector}|{first_style_vector}|first transcript\n"
        f"audio_2.wav|{second_speaker_vector}|{second_style_vector}|second transcript\n",
        encoding="utf-8",
    )

    entries = parse_filelist(filelist)
    speaker_vectors = stack_speaker_vectors([load_speaker_vector(entry[1]) for entry in entries])
    style_vectors = stack_style_vectors([load_style_vector(entry[2]) for entry in entries])

    assert speaker_vectors.dtype == torch.float32
    assert speaker_vectors.shape == (2, 3)
    assert torch.allclose(speaker_vectors[0], torch.tensor([0.1, 0.2, 0.3]))
    assert style_vectors.dtype == torch.float32
    assert style_vectors.shape == (2, 2)
    assert torch.allclose(style_vectors[0], torch.tensor([0.7, 0.8]))


def test_filelist_rejects_legacy_speaker_labels(tmp_path):
    filelist = tmp_path / "legacy.txt"
    filelist.write_text("audio.wav|3|style.npy|transcript\n", encoding="utf-8")

    with pytest.raises(ValueError, match="speaker embedding path"):
        parse_filelist(filelist)

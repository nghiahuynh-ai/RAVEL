import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import momovoice.generate_long_by_metadata as generate_long_by_metadata


def test_chunk_text_matches_f5_punctuation_and_utf8_byte_packing():
    text = "Xin chào bạn. Đây là một câu dài! Tôi khỏe."

    chunks = generate_long_by_metadata.chunk_text(text, max_chars=35)

    assert chunks == ["Xin chào bạn.", "Đây là một câu dài!", "Tôi khỏe."]


def test_chunk_text_keeps_cjk_punctuation_without_inserting_spaces():
    assert generate_long_by_metadata.chunk_text("你好。世界。", max_chars=18) == ["你好。世界。"]
    assert generate_long_by_metadata.chunk_text("你好。世界。", max_chars=9) == ["你好。", "世界。"]


def test_chunk_text_rejects_nonpositive_limit():
    with pytest.raises(ValueError, match="at least 1"):
        generate_long_by_metadata.chunk_text("text", max_chars=0)


def test_expand_long_texts_preserves_source_and_chunk_order():
    items = [
        {"text": "First. Second.", "basename": "one"},
        {
            "text": "Third. Fourth.",
            "basename": "two",
            "speaker_vector_path": "speaker.npy",
            "style_vector_path": "style.npy",
        },
    ]

    chunks = generate_long_by_metadata.expand_long_texts(items, max_chars=8)

    assert [(item["source_index"], item["chunk_index"]) for item in chunks] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert [item["text"] for item in chunks] == ["First.", "Second.", "Third.", "Fourth."]
    assert chunks[-1]["speaker_vector_path"] == "speaker.npy"


def test_plain_text_file_is_loaded_as_one_long_document(tmp_path):
    text_file = tmp_path / "chapter.txt"
    text_file.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
    args = SimpleNamespace(
        text_file=str(text_file),
        texts=None,
        lang="en",
        text_normalize=False,
    )

    assert generate_long_by_metadata.load_long_texts(args) == [
        {
            "text": "First paragraph.\n\nSecond paragraph.",
            "basename": "chapter",
        }
    ]


def test_metadata_text_file_keeps_generate_filelist_behavior(tmp_path, monkeypatch):
    text_file = tmp_path / "metadata.txt"
    text_file.write_text("audio.wav|speaker.npy|style.npy|Long text.\n", encoding="utf-8")
    args = SimpleNamespace(text_file=str(text_file), texts=None)
    expected = [{"text": "Long text.", "basename": "audio"}]
    monkeypatch.setattr(generate_long_by_metadata.generate_by_metadata, "load_texts", lambda passed: expected)

    assert generate_long_by_metadata.load_long_texts(args) is expected


def test_cross_fade_waveforms_matches_f5_linear_join():
    first = np.ones(6, dtype=np.float32)
    second = np.zeros(6, dtype=np.float32)

    joined = generate_long_by_metadata.cross_fade_waveforms([first, second], sample_rate=4, duration=0.5)

    np.testing.assert_allclose(joined, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0])


def test_zero_cross_fade_concatenates_chunks():
    joined = generate_long_by_metadata.cross_fade_waveforms(
        [np.array([1, 2]), np.array([3, 4])], sample_rate=24000, duration=0
    )
    np.testing.assert_array_equal(joined, [1, 2, 3, 4])

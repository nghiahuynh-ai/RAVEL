import sys
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import generate


def test_generation_output_dir_is_keyed_by_generation_parameters():
    output_dir = generate.generation_output_dir(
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
    assert generate.output_vector_index("vectors/speaker-000000010.npy", "speaker") == 10
    assert generate.output_vector_index("vectors/style-000000000.npy", "style") == 0


def test_process_text_selects_the_training_compatible_cleaner(monkeypatch):
    calls = []

    def fake_text_to_sequence(text, lang, cleaner_names):
        calls.append((text, lang, cleaner_names))
        return [1, 2], "ignored"

    monkeypatch.setattr(generate, "text_to_sequence", fake_text_to_sequence)

    generate.process_text("Hello.", device="cpu", lang="en")
    generate.process_text("Xin chào.", device="cpu", lang="vi")

    assert calls == [
        ("Hello.", "en", ["english_cleaners2"]),
        ("Xin chào.", "vi", ["vietnamese_cleaners"]),
    ]


def test_english_text_files_do_not_use_the_vietnamese_normalizer(tmp_path, monkeypatch):
    text_file = tmp_path / "texts.txt"
    text_file.write_text("item.wav|Dr. Smith has two apples.\n", encoding="utf-8")
    args = SimpleNamespace(texts=None, text_file=str(text_file), lang="en", max_texts=None)

    monkeypatch.setattr(generate, "text_normalize", lambda _: (_ for _ in ()).throw(AssertionError("unexpected")))

    assert generate.load_texts(args) == [{"text": "Dr. Smith has two apples.", "basename": "item"}]

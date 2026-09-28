import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.text import cleaners  # noqa: E402


class FakePhonemizer:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def phonemize(self, words, **kwargs):
        self.calls.append(list(words))
        return [self.outputs[word] for word in words]


def test_vietnamese_cleaner_replaces_only_d_r_tr_onsets(monkeypatch):
    hn = FakePhonemizer(
        {
            "dạ": "zaː",
            "ra": "za",
            "trà": "caː",
            "chào": "caːw",
            "vàng": "vaːŋ",
            "ghế": "ɣe",
        }
    )
    sgn = FakePhonemizer({"dạ": "ja", "ra": "ɣa", "trà": "ca"})
    monkeypatch.setattr(cleaners, "vi_phonemizer", hn)
    monkeypatch.setattr(cleaners, "vi_sgn_phonemizer", sgn)

    result = cleaners.vietnamese_cleaners("Dạ ra trà chào vàng ghế")

    assert result == "jaː ra craː caːw vaːŋ ɣe"
    assert hn.calls == [["dạ", "ra", "trà", "chào", "vàng", "ghế"]]
    assert sgn.calls == [["dạ", "ra", "trà"]]


def test_vietnamese_cleaner_keeps_hanoi_output_when_no_hybrid_onset(monkeypatch):
    hn = FakePhonemizer({"chào": "caːw", "vàng": "vaːŋ"})
    sgn = FakePhonemizer({})
    monkeypatch.setattr(cleaners, "vi_phonemizer", hn)
    monkeypatch.setattr(cleaners, "vi_sgn_phonemizer", sgn)

    assert cleaners.vietnamese_cleaners("Chào vàng") == "caːw vaːŋ"
    assert sgn.calls == []


def test_saigon_cleaner_keeps_existing_onset_and_oi_corrections(monkeypatch):
    hn = FakePhonemizer({"nối": "noɜj"})
    sgn = FakePhonemizer(
        {
            "trà": "caː",
            "chà": "craː",
            "ra": "ɣa",
            "ga": "ra",
            "vàng": "jaːŋ",
            "nối": "nɔɜ",
        }
    )
    monkeypatch.setattr(cleaners, "vi_phonemizer", hn)
    monkeypatch.setattr(cleaners, "vi_sgn_phonemizer", sgn)

    result = cleaners.vietnamese_sgn_cleaners("Trà chà ra ga vàng nối")

    assert result == "craː caː ra ɣa vaːŋ noɜj"
    assert hn.calls == [["nối"]]

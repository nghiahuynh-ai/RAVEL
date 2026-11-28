import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.data.filelist import parse_filelist
from momovoice.data.mel_datamodule import MelBatchCollate, MelDataset
from momovoice.data.text_mel_datamodule import TextMelBatchCollate, TextMelDataset


def test_quality_filelist_preserves_columns_and_raw_score_strings(tmp_path):
    filelist = tmp_path / "train.txt"
    filelist.write_text(
        "legacy.wav|speaker.npy|style.npy|old transcript\n"
        "quality.wav|speaker.npy|style.npy|new transcript|1.4|6.2\n",
        encoding="utf-8",
    )

    entries = parse_filelist(filelist)

    assert entries[0] == ["legacy.wav", "speaker.npy", "style.npy", "old transcript"]
    assert entries[1] == ["quality.wav", "speaker.npy", "style.npy", "new transcript", "1.4", "6.2"]
    assert "|".join(entries[1]) == "quality.wav|speaker.npy|style.npy|new transcript|1.4|6.2"


@pytest.mark.parametrize("score", ["bad", "nan", "inf", "-inf"])
@pytest.mark.parametrize("field", ["WER", "MOS"])
def test_quality_filelist_rejects_invalid_scores_with_line_context(tmp_path, score, field):
    filelist = tmp_path / "bad.txt"
    wer, mos = (score, "4.0") if field == "WER" else ("0.1", score)
    filelist.write_text(
        "legacy.wav|speaker.npy|style.npy|text\n"
        f"bad.wav|speaker.npy|style.npy|text|{wer}|{mos}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=f"Invalid {field} score") as error:
        parse_filelist(filelist)

    assert f"{filelist}:2" in str(error.value)


@pytest.mark.parametrize("suffix", ["|0.1", "|0.1|4.0|extra"])
def test_quality_filelist_requires_fixed_score_columns(tmp_path, suffix):
    filelist = tmp_path / "partial.txt"
    filelist.write_text(f"audio.wav|speaker.npy|style.npy|text{suffix}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected audio_path"):
        parse_filelist(filelist)


@pytest.mark.parametrize(
    "dataset_class,collate_class", [(TextMelDataset, TextMelBatchCollate), (MelDataset, MelBatchCollate)]
)
@pytest.mark.parametrize("scored", [True, False])
def test_quality_scores_flow_from_metadata_to_batch(tmp_path, monkeypatch, dataset_class, collate_class, scored):
    filelist = tmp_path / "data.txt"
    suffixes = ["|0.15|4.4", "|1.4|6.2"] if scored else ["", ""]
    filelist.write_text(
        "".join(f"{i}.wav|speaker.npy|style.npy|text{suffix}\n" for i, suffix in enumerate(suffixes)),
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_class, "get_mel", lambda self, path: torch.ones(3, int(path[0]) + 2))
    kwargs = {}
    if dataset_class is TextMelDataset:
        kwargs["cleaners"] = ["english_cleaners2"]
        monkeypatch.setattr(dataset_class, "get_text", lambda *args, **kwargs: (torch.tensor([1, 2]), "text"))
        monkeypatch.setattr(dataset_class, "get_speaker_vector", lambda *args: torch.ones(3))
        monkeypatch.setattr(dataset_class, "get_style_vector", lambda *args: torch.ones(2))
    dataset = dataset_class(filelist, **kwargs)
    samples = sorted(list(dataset), key=lambda item: item["filepath"])

    batch = collate_class()(samples)

    assert batch["filepaths"] == ["0.wav", "1.wav"]
    assert batch["y"].shape == (2, 3, 3)
    assert batch["y_lengths"].tolist() == [2, 3]
    if scored:
        assert samples[1]["wer"] == 1.4
        assert samples[1]["mos"] == 6.2
        torch.testing.assert_close(batch["wer"], torch.tensor([0.15, 1.4]))
        torch.testing.assert_close(batch["mos"], torch.tensor([4.4, 6.2]))
    else:
        assert samples[0]["wer"] is None and samples[0]["mos"] is None
        assert batch["wer"] is None and batch["mos"] is None


@pytest.mark.parametrize("collate_class", [TextMelBatchCollate, MelBatchCollate])
@pytest.mark.parametrize(
    "scores,error",
    [
        ([{"wer": 0.1, "mos": 4.0}, {}], "Cannot mix samples"),
        ([{"wer": 0.1, "mos": 4.0}, {"wer": 0.2, "mos": None}], "Cannot mix samples"),
    ],
)
def test_quality_collate_rejects_incomplete_score_columns(collate_class, scores, error):
    # Scores are checked before audio/text collation, yielding a useful data error.
    with pytest.raises(ValueError, match=error):
        collate_class()(scores)


@pytest.mark.parametrize("expert", ["wer", "mos"])
@pytest.mark.parametrize(
    "dataset_class,collate_class", [(TextMelDataset, TextMelBatchCollate), (MelDataset, MelBatchCollate)]
)
def test_single_reward_metadata_reaches_batch_without_dummy_scores(
    tmp_path, monkeypatch, expert, dataset_class, collate_class
):
    filelist = tmp_path / "single_reward.txt"
    suffixes = ["|0.15|", "|0.8|"] if expert == "wer" else ["||2.0", "||4.5"]
    filelist.write_text("".join(f"{i}.wav|speaker.npy|style.npy|text{suffix}\n" for i, suffix in enumerate(suffixes)))
    monkeypatch.setattr(dataset_class, "get_mel", lambda self, path: torch.ones(3, int(path[0]) + 2))
    kwargs = {}
    if dataset_class is TextMelDataset:
        kwargs["cleaners"] = ["english_cleaners2"]
        monkeypatch.setattr(dataset_class, "get_text", lambda *args, **kwargs: (torch.tensor([1, 2]), "text"))
        monkeypatch.setattr(dataset_class, "get_speaker_vector", lambda *args: torch.ones(3))
        monkeypatch.setattr(dataset_class, "get_style_vector", lambda *args: torch.ones(2))
    dataset = dataset_class(filelist, **kwargs)
    batch = collate_class()(sorted(list(dataset), key=lambda item: item["filepath"]))
    torch.testing.assert_close(batch[expert], torch.tensor([0.15, 0.8] if expert == "wer" else [2.0, 4.5]))
    assert batch["mos" if expert == "wer" else "wer"] is None

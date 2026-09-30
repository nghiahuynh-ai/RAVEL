import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.data import text_mel_datamodule as data_module  # noqa: E402
from momovoice.text import UnknownCleanerException, cleaners  # noqa: E402
from momovoice.text.speaker_cleaners import SpeakerCleanerSelector  # noqa: E402


STANDARD = ["vietnamese_cleaners"]
SOUTHERN = ["vietnamese_sgn_cleaners"]


def test_selects_directory_glob_and_exact_embedding_with_default_fallback():
    selector = SpeakerCleanerSelector(
        STANDARD,
        "vi",
        OmegaConf.create(
            {
                "hcm": "vietnamese_sgn_cleaners",
                "*/south/*.npy": SOUTHERN,
                "/vectors/hcm/special.npy": STANDARD,
            }
        ),
    )

    assert selector("/vectors/hcm/one.npy") == SOUTHERN
    assert selector("/vectors/one.npy", "/audio/hcm/one.wav") == SOUTHERN
    assert selector("/vectors/south/train/one.npy") == SOUTHERN
    assert selector("/vectors/hcm/special.npy", "/audio/hcm/one.wav") == STANDARD
    assert selector("/vectors/hcm_extra/one.npy") == STANDARD
    assert selector() == STANDARD


def test_conflicting_rules_fail_but_agreeing_rules_are_allowed():
    mapping = {"hcm": SOUTHERN, "*/train/*": STANDARD}
    selector = SpeakerCleanerSelector(STANDARD, "vi", mapping)
    with pytest.raises(ValueError, match="Conflicting speaker_cleaners"):
        selector("/vectors/hcm/train/one.npy")

    mapping["*/train/*"] = SOUTHERN
    assert (
        SpeakerCleanerSelector(STANDARD, "vi", mapping)("/vectors/hcm/train/one.npy")
        == SOUTHERN
    )


@pytest.mark.parametrize(
    ("mapping", "error", "message"),
    [
        ([], ValueError, "must map"),
        ({"": SOUTHERN}, ValueError, "keys must not be empty"),
        ({"hcm": []}, ValueError, "At least one"),
        ({"hcm": ["missing_cleaner"]}, UnknownCleanerException, "Unknown cleaner"),
        ({"hcm": ["english_cleaners2"]}, ValueError, "compatible"),
    ],
)
def test_invalid_overrides_fail_at_setup(mapping, error, message):
    with pytest.raises(error, match=message):
        SpeakerCleanerSelector(STANDARD, "vi", mapping)


@pytest.mark.parametrize("mapping", [None, {}])
def test_omitted_overrides_keep_existing_behavior(mapping):
    assert SpeakerCleanerSelector("english_cleaners2", "en", mapping)(
        "speaker.npy"
    ) == ["english_cleaners2"]


def test_spk00_spk01_config_routes_rows_in_both_splits(tmp_path, monkeypatch):
    filelist = tmp_path / "data.txt"
    filelist.write_text(
        "/audio/SPK00/one.wav|/vectors/SPK00/one.npy|/styles/one.npy|Xin chào.\n"
        "/audio/SPK01/two.wav|/vectors/SPK01/two.npy|/styles/two.npy|Xin chào.\n",
        encoding="utf-8",
    )

    with initialize_config_dir(
        version_base="1.3", config_dir=str(PROJECT_ROOT / "configs")
    ):
        config = compose(config_name="train", overrides=["experiment=spk00-spk01"])
    config.data.train_filelist_path = str(filelist)
    config.data.valid_filelist_path = str(filelist)
    module = instantiate(config.data)
    module.setup()

    monkeypatch.setattr(cleaners, "vietnamese_cleaners", lambda text: "c")
    monkeypatch.setattr(cleaners, "vietnamese_hn_cleaners", lambda text: "a")
    monkeypatch.setattr(cleaners, "vietnamese_sgn_cleaners", lambda text: "b")
    monkeypatch.setattr(
        data_module.TextMelDataset, "get_mel", lambda *args: torch.zeros(100, 5)
    )
    monkeypatch.setattr(
        data_module.TextMelDataset, "get_speaker_vector", lambda *args: torch.ones(3)
    )
    monkeypatch.setattr(
        data_module.TextMelDataset, "get_style_vector", lambda *args: torch.ones(2)
    )

    for dataset in (module.trainset, module.validset):
        rows = {row["filepath"]: row for row in dataset}
        assert rows["/audio/SPK00/one.wav"]["x_text"] == "b"
        assert rows["/audio/SPK01/two.wav"]["x_text"] == "a"
        assert dataset.get_text("Xin chào.", add_blank=False)[0].numel() == 1
        assert data_module.TextMelBatchCollate()(list(rows.values()))["x"].shape == (
            2,
            3,
        )

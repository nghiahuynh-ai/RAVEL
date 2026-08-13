import random
from typing import Any, Dict, Optional

import torch
import torchaudio as ta
import torchaudio.transforms as T
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from momovoice.data.text_mel_datamodule import parse_filelist
from momovoice.utils.audio import mel_spectrogram_torchaudio


class MelDataModule(LightningDataModule):
    """Lightning DataModule that yields mel-spectrogram batches only.

    This is used for training the flow-matching decoder without text conditioning.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        name,
        train_filelist_path,
        valid_filelist_path,
        batch_size,
        num_workers,
        pin_memory,
        vocoder,
        n_fft,
        n_feats,
        sample_rate,
        hop_length,
        win_length,
        f_min,
        f_max,
        data_statistics,
        seed,
        peak_normalize=True,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

    def setup(self, stage: Optional[str] = None):  # pylint: disable=unused-argument
        self.trainset = MelDataset(  # pylint: disable=attribute-defined-outside-init
            self.hparams.train_filelist_path,
            self.hparams.vocoder,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.data_statistics,
            self.hparams.seed,
            self.hparams.peak_normalize,
        )
        self.validset = MelDataset(  # pylint: disable=attribute-defined-outside-init
            self.hparams.valid_filelist_path,
            self.hparams.vocoder,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.data_statistics,
            self.hparams.seed,
            self.hparams.peak_normalize,
        )

    def train_dataloader(self):
        return DataLoader(
            dataset=self.trainset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=MelBatchCollate(),
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.validset,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=MelBatchCollate(),
        )

    def teardown(self, stage: Optional[str] = None):  # pylint: disable=unused-argument
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):  # pylint: disable=unused-argument
        pass


class MelDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        filelist_path,
        vocoder="vocos",
        n_fft=1024,
        n_mels=100,
        sample_rate=24000,
        hop_length=256,
        win_length=1024,
        f_min=0.0,
        f_max=12000,
        data_parameters=None,
        seed=None,
        peak_normalize=True,
    ):
        self.filepaths_and_text = parse_filelist(filelist_path)
        self.vocoder = vocoder
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.peak_normalize = peak_normalize

        if vocoder != "vocos":
            raise ValueError("MelDataset supports only the Vocos vocoder.")

        if data_parameters is not None:
            self.data_parameters = data_parameters
        else:
            self.data_parameters = {"mel_mean": 0, "mel_std": 1}
        random.seed(seed)
        random.shuffle(self.filepaths_and_text)

    def get_datapoint(self, filepath_and_text):
        filepath = filepath_and_text[0]
        mel = self.get_mel(filepath)
        return {"y": mel, "filepath": filepath}

    def get_mel(self, filepath):
        audio, sr = ta.load(filepath)
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            audio = resampler(audio)
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        if self.peak_normalize:
            peak = audio.abs().max()
            if peak > 1.0:
                audio = audio / peak

        return mel_spectrogram_torchaudio(
            audio,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.n_mels,
            padding="center",
        ).squeeze(0)

    def __getitem__(self, index):
        datapoint = self.get_datapoint(self.filepaths_and_text[index])
        return datapoint

    def __len__(self):
        return len(self.filepaths_and_text)


class MelBatchCollate:
    def __init__(self):
        pass

    def __call__(self, batch):
        batch_size = len(batch)
        y_max_length = max(item["y"].shape[-1] for item in batch)
        n_feats = batch[0]["y"].shape[-2]

        y = torch.zeros((batch_size, n_feats, y_max_length), dtype=torch.float32)
        y_lengths = []
        filepaths = []

        for i, item in enumerate(batch):
            y_ = item["y"]
            y_lengths.append(y_.shape[-1])
            y[i, :, : y_.shape[-1]] = y_
            filepaths.append(item["filepath"])

        y_lengths = torch.tensor(y_lengths, dtype=torch.long)
        return {
            "y": y,
            "y_lengths": y_lengths,
            "filepaths": filepaths,
        }

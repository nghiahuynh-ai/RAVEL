import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torchaudio as ta
import torchaudio.transforms as T
from lightning import LightningDataModule
from lightning.fabric.utilities.seed import pl_worker_init_function
from torch.utils.data.dataloader import DataLoader

from momovoice.data.filelist import (
    load_speaker_vector,
    load_style_vector,
    parse_filelist,
    stack_quality_scores,
    quality_scores_from_metadata,
    stack_speaker_vectors,
    stack_style_vectors,
)
from momovoice.data.reward_sampler import RewardStratifiedSampler
from momovoice.text import text_to_sequence
from momovoice.text.speaker_cleaners import SpeakerCleanerSelector
from momovoice.utils.audio import mel_spectrogram_torchaudio
from momovoice.utils.utils import intersperse


def _worker_init_fn(worker_id):
    # Workers are forked while Rich's progress-bar thread may hold its console lock, and
    # Lightning routes sys.stderr through that lock; the first warning a worker printed
    # then deadlocked it forever. Write to the real streams instead.
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    # Setting worker_init_fn stops Lightning from injecting its own seeding, so chain it.
    if int(os.environ.get("PL_SEED_WORKERS", 0)):
        pl_worker_init_function(worker_id)


class TextMelDataModule(LightningDataModule):
    def __init__(  # pylint: disable=unused-argument
        self,
        name,
        train_filelist_path,
        valid_filelist_path,
        batch_size,
        num_workers,
        pin_memory,
        cleaners,
        lang,
        add_blank,
        vocoder,
        n_fft,
        n_feats,
        sample_rate,
        hop_length,
        win_length,
        f_min,
        f_max,
        seed,
        load_durations,
        peak_normalize=True,
        persistent_workers=None,
        timeout=0,
        prefetch_factor=None,
        speaker_cleaners=None,
        reward_stratified=False,
        train_drop_last=False,
    ):
        super().__init__()
        if not isinstance(reward_stratified, bool):
            raise TypeError("reward_stratified must be a boolean.")
        if not isinstance(train_drop_last, bool):
            raise TypeError("train_drop_last must be a boolean.")

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

    def _dataloader_kwargs(self, shuffle):
        num_workers = self.hparams.num_workers
        persistent_workers = self.hparams.persistent_workers
        if persistent_workers is None:
            persistent_workers = num_workers > 0

        kwargs = {
            "batch_size": self.hparams.batch_size,
            "num_workers": num_workers,
            "pin_memory": self.hparams.pin_memory,
            "shuffle": shuffle,
            "collate_fn": TextMelBatchCollate(),
            "timeout": self.hparams.timeout,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = persistent_workers
            kwargs["worker_init_fn"] = _worker_init_fn
            if self.hparams.prefetch_factor is not None:
                kwargs["prefetch_factor"] = self.hparams.prefetch_factor
        return kwargs

    def setup(self, stage: Optional[str] = None):  # pylint: disable=unused-argument
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning with both `trainer.fit()` and `trainer.test()`, so be
        careful not to execute things like random split twice!
        """
        # load and split datasets only if not loaded already

        self.trainset = TextMelDataset(  # pylint: disable=attribute-defined-outside-init
            self.hparams.train_filelist_path,
            self.hparams.cleaners,
            self.hparams.lang,
            self.hparams.add_blank,
            self.hparams.vocoder,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.seed,
            self.hparams.load_durations,
            self.hparams.peak_normalize,
            speaker_cleaners=self.hparams.speaker_cleaners,
        )
        self.validset = TextMelDataset(  # pylint: disable=attribute-defined-outside-init
            self.hparams.valid_filelist_path,
            self.hparams.cleaners,
            self.hparams.lang,
            self.hparams.add_blank,
            self.hparams.vocoder,
            self.hparams.n_fft,
            self.hparams.n_feats,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.f_min,
            self.hparams.f_max,
            self.hparams.seed,
            self.hparams.load_durations,
            self.hparams.peak_normalize,
            speaker_cleaners=self.hparams.speaker_cleaners,
        )

    def train_dataloader(self):
        sampler = None
        if self.hparams.reward_stratified:
            sampler = RewardStratifiedSampler(
                self.trainset,
                self.hparams.batch_size,
                self.hparams.seed,
                num_replicas=self.trainer.world_size if self.trainer else 1,
                rank=self.trainer.global_rank if self.trainer else 0,
            )
        return DataLoader(
            dataset=self.trainset,
            sampler=sampler,
            drop_last=self.hparams.train_drop_last,
            **self._dataloader_kwargs(shuffle=sampler is None),
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.validset,
            **self._dataloader_kwargs(shuffle=False),
        )

    def teardown(self, stage: Optional[str] = None):
        """Clean up after fit or test."""
        pass  # pylint: disable=unnecessary-pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """Things to do when loading checkpoint."""
        pass  # pylint: disable=unnecessary-pass


class TextMelDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        filelist_path,
        cleaners,
        lang='en',
        add_blank=True,
        vocoder='vocos',
        n_fft=1024,
        n_mels=80,
        sample_rate=24000,
        hop_length=256,
        win_length=1024,
        f_min=0.0,
        f_max=12000,
        seed=None,
        load_durations=False,
        peak_normalize=True,
        speaker_cleaners=None,
    ):
        self.metadata = parse_filelist(filelist_path)
        self.cleaner_selector = SpeakerCleanerSelector(cleaners, lang, speaker_cleaners)
        self.cleaners = self.cleaner_selector.cleaners
        self.lang = lang
        self.add_blank = add_blank
        self.vocoder = vocoder
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max
        self.load_durations = load_durations
        self.peak_normalize = peak_normalize

        if vocoder != "vocos":
            raise ValueError("TextMelDataset supports only the Vocos vocoder.")

        random.seed(seed)
        random.shuffle(self.metadata)

    def get_datapoint(self, metadata):
        filepath, speaker_vector_path, style_vector_path, text = metadata[:4]
        wer, mos = quality_scores_from_metadata(metadata)
        text, cleaned_text = self.get_text(
            text,
            add_blank=self.add_blank,
            speaker_vector_path=speaker_vector_path,
            audio_path=filepath,
        )
        mel = self.get_mel(filepath)
        speaker_vector = self.get_speaker_vector(speaker_vector_path)
        style_vector = self.get_style_vector(style_vector_path)

        durations = self.get_durations(filepath, text) if self.load_durations else None

        return {
            "x": text,
            "y": mel,
            "speaker_vector": speaker_vector,
            "style_vector": style_vector,
            "filepath": filepath,
            "x_text": cleaned_text,
            "durations": durations,
            "wer": wer,
            "mos": mos,
        }

    @staticmethod
    def get_speaker_vector(speaker_vector_path):
        return load_speaker_vector(speaker_vector_path)

    @staticmethod
    def get_style_vector(style_vector_path):
        return load_style_vector(style_vector_path)

    def get_durations(self, filepath, text):
        filepath = Path(filepath)
        data_dir, name = filepath.parent.parent, filepath.stem

        try:
            dur_loc = data_dir / "durations" / f"{name}.npy"
            durs = torch.from_numpy(np.load(dur_loc).astype(int))

        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Duration loading is enabled but no file was found at {dur_loc}. "
                "Generate durations first or set load_durations to false to use MAS."
            ) from e

        assert len(durs) == len(text), f"Length of durations {len(durs)} and text {len(text)} do not match"

        return durs

    def get_mel(self, filepath):
        audio, sr = ta.load(filepath)
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            audio = resampler(audio)
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        if self.peak_normalize:
            # Peak-normalize if the waveform exceeds [-1, 1] to prevent loud files from blowing up
            peak = audio.abs().max()
            if peak > 1.0:
                audio = audio / peak
        # assert sr == self.sample_rate
        return mel_spectrogram_torchaudio(
            audio,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.n_mels,
            padding="center",
        ).squeeze(0)

    def get_text(self, text, add_blank=True, speaker_vector_path=None, audio_path=None):
        cleaners = self.cleaner_selector(speaker_vector_path, audio_path)
        text_norm, cleaned_text = text_to_sequence(text, self.lang, cleaners)
        if add_blank:
            text_norm = intersperse(text_norm, 0)
        text_norm = torch.IntTensor(text_norm)
        return text_norm, cleaned_text

    def __getitem__(self, index):
        datapoint = self.get_datapoint(self.metadata[index])
        return datapoint

    def __len__(self):
        return len(self.metadata)


class TextMelBatchCollate:
    def __call__(self, batch):
        B = len(batch)
        wer, mos = stack_quality_scores(batch)
        y_max_length = max([item["y"].shape[-1] for item in batch])  # pylint: disable=consider-using-generator
        x_max_length = max([item["x"].shape[-1] for item in batch])  # pylint: disable=consider-using-generator
        n_feats = batch[0]["y"].shape[-2]

        y = torch.zeros((B, n_feats, y_max_length), dtype=torch.float32)
        x = torch.zeros((B, x_max_length), dtype=torch.long)
        durations = torch.zeros((B, x_max_length), dtype=torch.long)

        y_lengths, x_lengths = [], []
        speaker_vectors = []
        style_vectors = []
        filepaths, x_texts = [], []
        for i, item in enumerate(batch):
            y_, x_ = item["y"], item["x"]
            y_lengths.append(y_.shape[-1])
            x_lengths.append(x_.shape[-1])
            y[i, :, : y_.shape[-1]] = y_
            x[i, : x_.shape[-1]] = x_
            speaker_vectors.append(item["speaker_vector"])
            style_vectors.append(item["style_vector"])
            filepaths.append(item["filepath"])
            x_texts.append(item["x_text"])
            if item["durations"] is not None:
                durations[i, : item["durations"].shape[-1]] = item["durations"]

        y_lengths = torch.tensor(y_lengths, dtype=torch.long)
        x_lengths = torch.tensor(x_lengths, dtype=torch.long)
        speaker_vectors = stack_speaker_vectors(speaker_vectors)
        style_vectors = stack_style_vectors(style_vectors)

        return {
            "x": x,
            "x_lengths": x_lengths,
            "y": y,
            "y_lengths": y_lengths,
            "spk_vectors": speaker_vectors,
            "style_vectors": style_vectors,
            "filepaths": filepaths,
            "x_texts": x_texts,
            "durations": durations if not torch.eq(durations, 0).all() else None,
            "wer": wer,
            "mos": mos,
        }

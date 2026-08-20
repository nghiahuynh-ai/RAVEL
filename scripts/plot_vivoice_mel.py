#!/usr/bin/env python3
"""Plot a ViVoice WAV file using MoMoVoice's configured mel settings."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import get_window, resample_poly, stft


SAMPLE_RATE = 24_000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 100


def hertz_to_mel(frequency: np.ndarray) -> np.ndarray:
    """HTK mel conversion, which is torchaudio's default mel scale."""
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def mel_to_hertz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """Create the unnormalised triangular filterbank used by torchaudio."""
    frequencies = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT // 2 + 1)
    mel_points = np.linspace(hertz_to_mel(np.array([0.0]))[0], hertz_to_mel(np.array([SAMPLE_RATE / 2.0]))[0], N_MELS + 2)
    filter_points = mel_to_hertz(mel_points)

    lower = (frequencies[:, None] - filter_points[:-2]) / (filter_points[1:-1] - filter_points[:-2])
    upper = (filter_points[2:] - frequencies[:, None]) / (filter_points[2:] - filter_points[1:-1])
    return np.maximum(0.0, np.minimum(lower, upper))


def load_audio(path: Path) -> np.ndarray:
    sample_rate, audio = wavfile.read(path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)

    if sample_rate != SAMPLE_RATE:
        audio = resample_poly(audio, SAMPLE_RATE, sample_rate)
    return audio


def make_mel(audio: np.ndarray) -> np.ndarray:
    # torchaudio's default center=True uses reflected padding and a periodic Hann window.
    audio = np.pad(audio, N_FFT // 2, mode="reflect")
    _, _, spectrum = stft(
        audio,
        fs=SAMPLE_RATE,
        window=get_window("hann", N_FFT, fftbins=True),
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary=None,
        padded=False,
    )
    magnitude = np.abs(spectrum) * (N_FFT / 2.0)  # undo scipy's window-sum scaling
    mel = mel_filterbank().T @ magnitude
    return np.log(np.clip(mel, 1e-7, None))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Input WAV path")
    parser.add_argument("--output", type=Path, default=Path("vivoice_mel_spectrogram.png"))
    args = parser.parse_args()

    audio = load_audio(args.audio)
    mel = make_mel(audio)
    duration = len(audio) / SAMPLE_RATE

    fig, axis = plt.subplots(figsize=(12, 5), constrained_layout=True)
    image = axis.imshow(
        mel,
        origin="lower",
        aspect="auto",
        extent=(0, duration, 0, SAMPLE_RATE / 2.0),
        cmap="magma",
    )
    axis.set(
        title=f"Mel spectrogram — {args.audio.name}",
        xlabel="Time (s)",
        ylabel="Mel frequency (Hz)",
    )
    colorbar = fig.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Log magnitude")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(f"Saved {args.output} ({mel.shape[0]} mel bands × {mel.shape[1]} frames)")


if __name__ == "__main__":
    main()

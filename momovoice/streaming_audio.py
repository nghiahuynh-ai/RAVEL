"""Bounded vocoding of finalized mels, independent of the acoustic sampler."""

import math

import numpy as np


def context_frames(kernels, n_fft, hop_length):
    """Conservative convolution radius plus inverse-STFT overlap."""
    radius = sum(math.ceil(dilation * (kernel - 1) / 2) for kernel, dilation in kernels)
    return radius + math.ceil(n_fft / (2 * hop_length))


def onnx_vocoder_context(path, n_fft, hop_length):
    """Read convolution geometry from existing exports without re-exporting."""
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    weights = {value.name: value.dims for value in graph.initializer}
    kernels = []
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        attrs = {value.name: onnx.helper.get_attribute_value(value) for value in node.attribute}
        if attrs.get("strides", [1]) != [1]:
            raise ValueError("Streaming Vocos requires stride-one temporal convolutions.")
        shape = attrs.get("kernel_shape") or list(weights[node.input[1]][2:])
        if len(shape) != 1:
            raise ValueError("Streaming Vocos requires one-dimensional temporal convolutions.")
        kernels.append((shape[0], attrs.get("dilations", [1])[0]))
    return context_frames(kernels, n_fft, hop_length)


def clone(value):
    return value.clone() if hasattr(value, "clone") else value.copy()


class StreamingAudioBuffer:
    """Render only intervals with enough finalized future mel for the vocoder.

    ``decode`` receives an unpadded two-dimensional mel and returns a 1-D
    waveform. NumPy and Torch arrays are supported, including CUDA tensors.
    Retained history is at most twice ``context`` frames between calls.
    """

    def __init__(self, context, hop_length, padding):
        if context < 1 or hop_length < 1 or padding not in ("center", "same"):
            raise ValueError("Invalid streaming vocoder context, hop length or padding.")
        self.context, self.hop_length, self.padding = context, hop_length, padding
        self.mel = None
        self.mel_start = 0
        self.received_frames = 0
        self.emitted_samples = 0
        self.finished = False

    def push(self, mel, decode, *, final):
        if self.finished:
            raise ValueError("Cannot append to a completed audio stream.")
        if mel.ndim != 2 or mel.shape[0] == 0:
            raise ValueError("Streaming mel must have shape (channels, frames).")
        if self.mel is None:
            self.mel = clone(mel)
        elif hasattr(mel, "new_empty"):
            import torch

            self.mel = torch.cat((self.mel, mel), dim=-1)
        else:
            self.mel = np.concatenate((self.mel, mel), axis=-1)
        self.received_frames += mel.shape[-1]
        end_frames = self.received_frames - (int(self.padding == "center") if final else self.context)
        stop_samples = max(self.emitted_samples, max(0, end_frames) * self.hop_length)
        if stop_samples == self.emitted_samples:
            audio = mel.new_empty(0) if hasattr(mel, "new_empty") else np.empty(0, dtype=mel.dtype)
        else:
            waveform = decode(self.mel)
            start = self.emitted_samples - self.mel_start * self.hop_length
            stop = stop_samples - self.mel_start * self.hop_length
            if waveform.ndim != 1 or start < 0 or stop > waveform.shape[-1]:
                raise ValueError("Vocoder output does not cover the finalized streaming interval.")
            audio = clone(waveform[start:stop])
        self.emitted_samples = stop_samples
        if final:
            self.mel = None
            self.finished = True
        else:
            keep_start = max(0, stop_samples // self.hop_length - self.context)
            self.mel = clone(self.mel[:, keep_start - self.mel_start :])
            self.mel_start = keep_start
        return audio

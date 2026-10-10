"""Decode bounded mel windows without emitting acoustic context twice."""

import torch
import torch.nn.functional as F

from momovoice.streaming_audio import StreamingAudioBuffer, context_frames


def vocoder_context_frames(vocoder, hop_length):
    validate_streaming_vocoder(vocoder, hop_length)
    kernels = []
    for module in vocoder.backbone.modules():
        if isinstance(module, torch.nn.Conv1d):
            if module.stride != (1,):
                raise ValueError("Streaming Vocos requires stride-one temporal convolutions.")
            kernels.append((module.kernel_size[0], module.dilation[0]))
    return context_frames(kernels, vocoder.head.istft.n_fft, hop_length)


def decode_stream(chunks, vocoder):
    """Independently decode an iterator of acoustic windows into waveform chunks.

    Accepts the dictionaries yielded by ``MoMoVoice.synthesise_stream``. Each
    Only finalized output mels are vocoded. A bounded buffer retains enough past
    and future mel for consistent complex predictions across audio boundaries.
    ``sample_offset`` refers to emitted audio; ``mel_sample_offset`` retains the
    acoustic chunk's position. Finished items have empty audio.
    """
    buffers = None
    for chunk in chunks:
        hop_length = chunk["hop_length"]
        padding = validate_streaming_vocoder(vocoder, hop_length)
        window = chunk["window"]
        if buffers is None:
            context = vocoder_context_frames(vocoder, hop_length)
            buffers = [StreamingAudioBuffer(context, hop_length, padding) for _ in chunk["utterance_lengths"]]
        lengths = chunk["utterance_lengths"].tolist()
        # The longest item defines the shared timeline, even when the first
        # batch item has already finished.
        offset = buffers[max(range(len(lengths)), key=lengths.__getitem__)].emitted_samples
        waveforms = []
        for i, length in enumerate(lengths):
            count = min(window.output_length, max(0, length - window.start))
            if count == 0 or buffers[i].finished:
                waveforms.append(window.mel.new_empty(0))
                continue
            with torch.inference_mode():
                audio = buffers[i].push(
                    window.output[i, :, :count],
                    lambda mel: vocoder.decode(mel[None])[0],
                    final=window.start + count == length,
                )
            waveforms.append(audio)
        yield {
            **{key: value for key, value in chunk.items() if key not in ("window", "utterance_lengths")},
            "mel_sample_offset": chunk["sample_offset"],
            "sample_offset": offset,
            "waveforms": waveforms,
        }


def validate_streaming_vocoder(vocoder, hop_length):
    istft = getattr(getattr(vocoder, "head", None), "istft", None)
    if istft is None or istft.padding not in ("center", "same"):
        raise ValueError("Streaming Vocos requires an ISTFT head with center or same padding.")
    if istft.hop_length != hop_length:
        raise ValueError(f"Vocos hop length {istft.hop_length} does not match model hop length {hop_length}.")
    return istft.padding


@torch.inference_mode()
def decode_window(mel, vocoder, *, prefix_frames, output_frames, final, hop_length):
    """Vocode the whole window, then return only its output interval.

    Centered iSTFT emits (frames - 1) * hop samples for a complete utterance.
    Account for that once, at the end, rather than dropping a hop per chunk.
    With zero lookahead, replicate one boundary frame when needed to cover an
    interior chunk's final hop. This preserves timing but cannot supply missing
    acoustic context. A one-frame, centered final output can legitimately be empty.
    """
    padding = validate_streaming_vocoder(vocoder, hop_length)
    if prefix_frames < 0 or output_frames < 0 or prefix_frames + output_frames > mel.shape[-1]:
        raise ValueError("Output interval must lie inside the mel window.")
    samples = max(0, output_frames - int(final and padding == "center")) * hop_length
    if samples == 0:
        return mel.new_empty(mel.shape[0], 0)
    start = prefix_frames * hop_length
    stop = start + samples
    available = (mel.shape[-1] - int(padding == "center")) * hop_length
    if stop > available:
        mel = F.pad(mel, (0, 1), mode="replicate")
    waveform = vocoder.decode(mel)
    if waveform.ndim != 2 or waveform.shape[-1] < stop:
        raise ValueError("Vocos output does not cover the requested streaming interval.")
    return waveform[:, start:stop].clone()

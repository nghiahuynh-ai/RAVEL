"""Decode bounded mel windows without emitting acoustic context twice."""

import torch
import torch.nn.functional as F


def decode_stream(chunks, vocoder):
    """Independently decode an iterator of acoustic windows into waveform chunks.

    Accepts the dictionaries yielded by ``MoMoVoice.synthesise_stream``. Each
    window is decoded before the iterator advances, preserving generated
    lookahead without retaining acoustic history. Output includes a ``waveforms``
    list with one tensor per batch item; finished items have empty audio.
    """
    for chunk in chunks:
        hop_length = chunk["hop_length"]
        validate_streaming_vocoder(vocoder, hop_length)
        window = chunk["window"]
        waveforms = []
        for i, length in enumerate(chunk["utterance_lengths"].tolist()):
            count = min(window.output_length, max(0, length - window.start))
            if count == 0:
                waveforms.append(window.mel.new_empty(0))
                continue
            left = window.start - window.prefix_length
            # Vocos has no padding mask: never decode the batch's padding.
            mel = window.mel[i : i + 1, :, : length - left]
            waveform = decode_window(
                mel,
                vocoder,
                prefix_frames=window.prefix_length,
                output_frames=count,
                final=window.start + count == length,
                hop_length=hop_length,
            )
            waveforms.append(waveform[0])
        yield {
            **{key: value for key, value in chunk.items() if key not in ("window", "utterance_lengths")},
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

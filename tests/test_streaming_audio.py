"""Finalized-mel buffering preserves the exact continuous waveform timeline."""

import numpy as np
import pytest

from momovoice.streaming_audio import StreamingAudioBuffer, context_frames
from streaming_app.service.onnx_runtime import istft


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("padding", ["center", "same"])
@pytest.mark.parametrize("frames", [1, 2, 7, 37])
@pytest.mark.parametrize("chunk", [1, 4, 12])
def test_finalized_mel_buffer_matches_continuous_decode_and_stays_bounded(backend, padding, frames, chunk):
    torch = pytest.importorskip("torch") if backend == "torch" else None
    rng = np.random.default_rng(12)
    mel = rng.standard_normal((2, frames), dtype=np.float32)

    def decode(value):
        array = value.numpy() if torch is not None else value
        padded = np.pad(array, ((0, 0), (1, 1)))
        # A noncausal spectral predictor with one frame of convolution radius.
        smooth = 0.2 * padded[:, :-2] + 0.6 * padded[:, 1:-1] + 0.2 * padded[:, 2:]
        magnitude = np.exp(smooth[:1] * 0.1) * np.arange(1, 6, dtype=np.float32)[:, None]
        phase = smooth[1:] * np.arange(1, 6, dtype=np.float32)[:, None]
        result = istft(magnitude * np.cos(phase), magnitude * np.sin(phase), 8, 2, padding)
        return torch.from_numpy(result) if torch is not None else result

    source = torch.from_numpy(mel) if torch is not None else mel
    expected = decode(source)
    context = context_frames([(3, 1)], 8, 2)
    buffer = StreamingAudioBuffer(context, 2, padding)
    parts = []
    for start in range(0, frames, chunk):
        final = start + chunk >= frames
        before = buffer.emitted_samples
        part = buffer.push(source[:, start : start + chunk], decode, final=final)
        assert buffer.emitted_samples == before + len(part)
        parts.append(part.numpy() if torch is not None else part)
        if not final:
            assert buffer.mel.shape[-1] <= 2 * context
    actual = np.concatenate(parts)
    expected = expected.numpy() if torch is not None else expected
    assert len(actual) == (frames - int(padding == "center")) * 2
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert buffer.finished and buffer.mel is None
    with pytest.raises(ValueError, match="completed"):
        buffer.push(source[:, :0], decode, final=True)

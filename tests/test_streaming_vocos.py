import sys
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.momovoice import MoMoVoice
from momovoice.vocos.heads import ISTFTHead
from momovoice.vocos.models import VocosBackbone
from momovoice.vocos.pretrained import Vocos
from momovoice.vocos.streaming import (
    decode_stream,
    decode_window,
    vocoder_context_frames,
)


def tiny_vocos(padding="center"):
    return Vocos(
        torch.nn.Identity(),
        VocosBackbone(input_channels=4, dim=8, intermediate_dim=16, num_layers=1),
        ISTFTHead(dim=8, n_fft=8, hop_length=2, padding=padding),
    ).eval()


@pytest.mark.parametrize("padding", ["center", "same"])
@pytest.mark.parametrize("length", [2, 12, 13, 37])
def test_real_vocos_window_crops_match_full_decode_with_sufficient_context(padding, length):
    torch.manual_seed(31)
    vocoder = tiny_vocos(padding)
    mel = torch.randn(1, 4, length)
    expected = vocoder.decode(mel)
    chunks = []
    for start in range(0, length, 12):
        end = min(start + 12, length)
        left, right = max(0, start - 10), min(length, end + 10)
        chunks.append(
            decode_window(
                mel[:, :, left:right],
                vocoder,
                prefix_frames=start - left,
                output_frames=end - start,
                final=end == length,
                hop_length=2,
            )
        )
    actual = torch.cat(chunks, dim=-1)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("padding", ["center", "same"])
def test_zero_lookahead_does_not_drop_one_hop_per_chunk(padding):
    vocoder = tiny_vocos(padding)
    mel = torch.randn(1, 4, 8)
    parts = [
        decode_window(
            mel[:, :, start : start + 2],
            vocoder,
            prefix_frames=0,
            output_frames=2,
            final=start == 6,
            hop_length=2,
        )
        for start in range(0, 8, 2)
    ]
    assert [p.shape[-1] for p in parts] == [4, 4, 4, 2 if padding == "center" else 4]
    assert torch.isfinite(torch.cat(parts, -1)).all()


def test_single_centered_frame_has_no_complete_audio_hop():
    audio = decode_window(torch.ones(1, 4, 1), tiny_vocos(), prefix_frames=0, output_frames=1, final=True, hop_length=2)
    assert audio.shape == (1, 0)


def test_rejects_mismatched_vocoder_hop():
    with pytest.raises(ValueError, match="hop length"):
        decode_window(torch.ones(1, 4, 5), tiny_vocos(), prefix_frames=1, output_frames=2, final=False, hop_length=256)


@pytest.mark.parametrize("padding", ["center", "same"])
@pytest.mark.parametrize("model_context,model_lookahead", [(0.0, 0.0), (0.20, 0.20)])
@pytest.mark.parametrize("lengths", [[37, 13], [13, 37]])
def test_buffered_generated_stream_matches_full_vocos_with_revised_lookahead(
    padding, model_context, model_lookahead, lengths
):
    torch.manual_seed(42)
    model, vocoder = tiny_model(), tiny_vocos(padding)
    # Ten frames cover this real Vocos backbone and its iSTFT overlap.
    model.generator.configure_streaming(
        chunk_duration=0.24, context_duration=model_context, lookahead_duration=model_lookahead
    )
    condition = torch.randn(2, 4, 37)
    lengths = torch.tensor(lengths)
    mask = (torch.arange(37)[None] < lengths[:, None]).float()[:, None]
    windows = list(model.generator.stream_windows(condition, mask, 3))
    mel = torch.cat([window.output for window in windows], dim=-1)
    chunks = [
        {
            "window": window,
            "utterance_lengths": lengths,
            "mel": window.output,
            "mel_lengths": (lengths - window.start).clamp(min=0, max=window.output_length),
            "sample_offset": window.start * 2,
            "sample_rate": 100,
            "hop_length": 2,
        }
        for window in windows
    ]
    decoded = list(decode_stream(chunks, vocoder))
    assert len(decoded) == 4
    for i, length in enumerate(lengths.tolist()):
        streamed = torch.cat([chunk["waveforms"][i] for chunk in decoded])
        continuous = vocoder.decode(mel[i : i + 1, :, :length])[0]
        assert streamed.numel() == (length - int(padding == "center")) * 2
        torch.testing.assert_close(streamed, continuous, atol=1e-6, rtol=1e-5)


def tiny_model():
    return MoMoVoice(
        n_vocab=16,
        spk_emb_dim=0,
        style_emb_dim=0,
        n_feats=4,
        frontend=SimpleNamespace(
            frontend_params=SimpleNamespace(n_feats=4, n_channels=8, prenet=True, prenet_p_dropout=0),
            duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0),
        ),
        generator=dict(
            model_dim=8, num_layers=1, num_heads=2, head_dim=4, ff_mult=1, dropout=0, use_conv_pos_emb=False
        ),
        cfm=SimpleNamespace(
            mode="cfm_forcing",
            solver="euler",
            streaming_chunk_duration=0.08,
            streaming_context_duration=0.04,
            streaming_lookahead_duration=0.04,
        ),
        vocoder="vocos",
        sample_rate=100,
        hop_length=2,
        out_size=None,
    ).eval()


@pytest.mark.parametrize("padding", ["center", "same"])
def test_independent_vocoder_stream_is_lazy_bounded_and_preserves_model_mels(padding):
    torch.manual_seed(9)
    model = tiny_model()
    vocoder = tiny_vocos(padding)
    calls = []
    original_decode = vocoder.decode

    def record(mel):
        calls.append(mel.clone())
        return original_decode(mel)

    vocoder.decode = record
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 0, 0, 0, 0, 0, 0]])
    lengths = torch.tensor([8, 2])
    torch.manual_seed(123)
    mel_stream = model.synthesise_stream(x, lengths, 2)
    assert not calls
    first_mel = next(mel_stream)
    assert not calls  # Acoustic generation never calls the vocoder.
    assert "waveforms" not in first_mel
    stream = decode_stream(chain([first_mel], mel_stream), vocoder)
    first = next(stream)
    assert len(calls) <= 2  # Tiny chunks can await finalized future before any decode.
    assert torch.is_grad_enabled()
    chunks = [first, *stream]
    assert len(chunks) >= 2
    assert all(c["cgl_ms"] >= 0 for c in chunks)
    assert all(mel.shape[-1] <= 2 * vocoder_context_frames(vocoder, 2) + 4 for mel in calls)
    mel_lengths = torch.stack([c["mel_lengths"] for c in chunks]).sum(0)
    waveforms = [torch.cat([c["waveforms"][i] for c in chunks]) for i in range(2)]
    assert [w.numel() for w in waveforms] == [(int(n) - int(padding == "center")) * 2 for n in mel_lengths]
    assert all(torch.isfinite(w).all() for w in waveforms)
    emitted = 0
    for index, chunk in enumerate(chunks):
        assert chunk["sample_offset"] == emitted
        assert chunk["mel_sample_offset"] == index * 8
        emitted += chunk["waveforms"][0].numel()
    # Finished shorter items must not be vocoded as padded full windows.
    assert chunks[-1]["waveforms"][1].numel() == 0

    torch.manual_seed(123)
    decode_calls = len(calls)
    collected = model.synthesise(x, lengths, 2, generation_mode="streaming")
    assert "waveforms" not in collected
    assert len(calls) == decode_calls
    assert len(collected["cgl_ms"]) == len(chunks)
    assert all(value >= 0 for value in collected["cgl_ms"])
    # The first window cannot finish before its own generation time has elapsed.
    assert collected["ttfc_ms"] >= collected["cgl_ms"][0]
    torch.testing.assert_close(collected["mel"], torch.cat([c["mel"] for c in chunks], -1))
    parallel = model.synthesise(x, lengths, 2, generation_mode="parallel")
    assert "cgl_ms" not in parallel
    assert "ttfc_ms" not in parallel

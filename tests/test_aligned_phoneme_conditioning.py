import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.text_frontend import TextFrontend


def _frontend_params():
    return SimpleNamespace(
        n_feats=5,
        n_channels=8,
        prenet=True,
    )


def _duration_params():
    return SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0)


def test_duration_predictor_receives_prenet_features():
    frontend = TextFrontend(
        frontend_params=_frontend_params(),
        duration_predictor_params=_duration_params(),
        n_vocab=16,
    ).eval()
    captured = {}

    def capture_duration_input(_, args):
        captured["input"] = args[0].detach().clone()

    handle = frontend.duration_predictor.register_forward_pre_hook(capture_duration_input)

    try:
        prenet_features, logw, mask = frontend(
            torch.tensor([[1, 2, 3], [4, 5, 0]]),
            torch.tensor([3, 2]),
        )
    finally:
        handle.remove()

    assert torch.allclose(captured["input"], prenet_features)
    assert logw.shape == (2, 1, 3)
    assert frontend.alignment_prior(prenet_features, mask).shape == (2, 5, 3)


def test_alignment_prior_conditions_mas_on_speaker_and_style_vectors():
    frontend = TextFrontend(
        frontend_params=_frontend_params(),
        duration_predictor_params=_duration_params(),
        n_vocab=16,
        spk_emb_dim=3,
        style_emb_dim=2,
    ).eval()
    phoneme_features, _, mask = frontend(
        torch.tensor([[1, 2, 3], [4, 5, 0]]),
        torch.tensor([3, 2]),
    )
    captured = {}

    def capture_prior_input(_, args):
        captured["input"] = args[0].detach().clone()

    handle = frontend.alignment_projection.register_forward_pre_hook(capture_prior_input)
    try:
        prior = frontend.alignment_prior(
            phoneme_features,
            mask,
            torch.randn(2, 3),
            torch.randn(2, 2),
        )
    finally:
        handle.remove()

    assert prior.shape == (2, 5, 3)
    assert captured["input"].shape == (2, 13, 3)
    assert torch.allclose(captured["input"][:, :8], phoneme_features)
    with pytest.raises(ValueError, match="Speaker vectors are required"):
        frontend.alignment_prior(phoneme_features, mask, style_vectors=torch.randn(2, 2))
    with pytest.raises(ValueError, match="Style vectors are required"):
        frontend.alignment_prior(phoneme_features, mask, spk_vectors=torch.randn(2, 3))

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
        prenet_features, logw, _ = frontend(
            torch.tensor([[1, 2, 3], [4, 5, 0]]),
            torch.tensor([3, 2]),
        )
    finally:
        handle.remove()

    assert torch.allclose(captured["input"], prenet_features)
    assert logw.shape == (2, 1, 3)
    assert prenet_features.shape == (2, 5, 3)
    assert torch.all(prenet_features[1, :, 2] == 0)


def test_conditions_are_mixed_into_phonemes_before_the_prenet():
    frontend = TextFrontend(
        frontend_params=_frontend_params(),
        duration_predictor_params=_duration_params(),
        n_vocab=16,
        spk_emb_dim=3,
        style_emb_dim=2,
    ).eval()
    spk_vectors = torch.randn(2, 3)
    style_vectors = torch.randn(2, 2)
    captured = {}

    def capture_prenet_input(_, args):
        captured["prenet_input"] = args[0].detach().clone()

    prenet_handle = frontend.prenet.register_forward_pre_hook(capture_prenet_input)
    try:
        frontend(
            torch.tensor([[1, 2, 3], [4, 5, 0]]),
            torch.tensor([3, 2]),
            spk_vectors,
            style_vectors,
        )
    finally:
        prenet_handle.remove()

    assert captured["prenet_input"].shape == (2, 13, 3)
    assert torch.allclose(captured["prenet_input"][:, 8:11], spk_vectors.unsqueeze(-1).expand(-1, -1, 3))
    assert torch.allclose(captured["prenet_input"][:, 11:], style_vectors.unsqueeze(-1).expand(-1, -1, 3))
    with pytest.raises(ValueError, match="Speaker vectors are required"):
        frontend(torch.tensor([[1, 2, 3]]), torch.tensor([3]), style_vectors=torch.randn(1, 2))
    with pytest.raises(ValueError, match="Style vectors are required"):
        frontend(torch.tensor([[1, 2, 3]]), torch.tensor([3]), spk_vectors=torch.randn(1, 3))


def test_alignment_prior_has_mel_shape_and_masks_padding():
    frontend = TextFrontend(
        frontend_params=_frontend_params(),
        duration_predictor_params=_duration_params(),
        n_vocab=16,
    ).eval()
    phoneme_features, _, x_mask = frontend(
        torch.tensor([[1, 2, 3], [4, 5, 0]]),
        torch.tensor([3, 2]),
    )

    mu_x = frontend.alignment_prior(phoneme_features, x_mask)

    assert mu_x.shape == phoneme_features.shape == (2, 5, 3)
    assert torch.all(mu_x[1, :, 2] == 0)
    assert torch.count_nonzero(mu_x) > 0

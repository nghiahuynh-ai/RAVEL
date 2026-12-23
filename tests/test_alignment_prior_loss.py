import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("x_transformers")

from momovoice.models.momovoice import MoMoVoice


def _model():
    frontend = SimpleNamespace(
        frontend_params=SimpleNamespace(n_feats=3, n_channels=8, prenet=True),
        duration_predictor_params=SimpleNamespace(filter_channels_dp=8, kernel_size=3, p_dropout=0.0),
    )
    generator = {
        "model_dim": 8,
        "num_layers": 1,
        "num_heads": 2,
        "head_dim": 4,
        "ff_mult": 1,
        "dropout": 0.0,
        "use_conv_pos_emb": False,
    }
    return MoMoVoice(
        n_vocab=16,
        spk_emb_dim=0,
        style_emb_dim=0,
        n_feats=3,
        frontend=frontend,
        generator=generator,
        cfm=SimpleNamespace(mode="cfm", solver="euler"),
        vocoder="vocos",
        sample_rate=24000,
        out_size=None,
        align_loss_weight=0.1,
    )


def test_alignment_prior_loss_trains_the_mas_acoustic_projection():
    model = _model()
    dur_loss, align_loss, diff_loss, attn = model(
        x=torch.tensor([[1, 2, 3]]),
        x_lengths=torch.tensor([3]),
        y=torch.randn(1, 3, 5),
        y_lengths=torch.tensor([5]),
    )

    (dur_loss + align_loss + diff_loss).backward()

    assert torch.isfinite(align_loss)
    assert attn.shape == (1, 3, 5)
    assert model.frontend.alignment_projection.weight.grad is not None
    assert torch.count_nonzero(model.frontend.alignment_projection.weight.grad) > 0


def test_alignment_bootstrap_keeps_inserted_blanks_to_one_frame():
    model = _model()
    model.alignment_bootstrap_steps = 1
    x = torch.tensor([[0, 1, 0, 2, 0]])
    x_mask = torch.ones(1, 1, 5)
    y = torch.zeros(1, 3, 11)
    y_lengths = torch.tensor([11])

    attn, _ = model._get_bootstrap_alignment(x, torch.zeros(1, 3, 5), x_mask, y, y_lengths)
    durations = attn[0].sum(dim=-1).long()

    assert torch.equal(durations[x[0].eq(0)], torch.ones(3, dtype=torch.long))
    assert torch.equal(durations[x[0].ne(0)], torch.tensor([4, 4]))


def test_alignment_bootstrap_falls_back_to_mas_for_short_mel_samples(monkeypatch):
    model = _model()
    x = torch.tensor([[0, 1, 0, 2, 0]])
    x_mask = torch.ones(1, 1, 5)
    y = torch.zeros(1, 3, 4)
    y_lengths = torch.tensor([4])
    expected_mas = torch.zeros(1, 5, 4)
    expected_mas[:, 3, :3] = 1
    expected_mas[:, 4, 3] = 1
    called = {}

    def fake_mas(phoneme_features, target, attn_mask):
        called["args"] = (phoneme_features, target, attn_mask)
        return expected_mas

    monkeypatch.setattr(model, "_get_mas_alignment", fake_mas)
    phoneme_features = torch.randn(1, 3, 5)

    attn, _ = model._get_bootstrap_alignment(x, phoneme_features, x_mask, y, y_lengths)

    assert "args" in called
    assert torch.equal(attn, expected_mas)

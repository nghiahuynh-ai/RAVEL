"""Phoneme frontend."""

import math

import torch
import torch.nn as nn

from momovoice.models.components.conditioning import ConditionDropout
from momovoice.utils.model import sequence_mask


class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-4):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.gamma = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        n_dims = len(x.shape)
        mean = torch.mean(x, 1, keepdim=True)
        variance = torch.mean((x - mean) ** 2, 1, keepdim=True)

        x = (x - mean) * torch.rsqrt(variance + self.eps)

        shape = [1, -1] + [1] * (n_dims - 2)
        return x * self.gamma.view(*shape) + self.beta.view(*shape)


class FFTBlock(nn.Module):
    """FastSpeech feed-forward transformer block."""

    def __init__(self, channels, n_heads, filter_channels, kernel_size, p_dropout):
        super().__init__()
        self.self_attn_norm = nn.LayerNorm(channels)
        self.self_attn = nn.MultiheadAttention(channels, n_heads, dropout=p_dropout, batch_first=True)
        self.self_attn_dropout = nn.Dropout(p_dropout)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, filter_channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.Dropout(p_dropout),
            nn.Conv1d(filter_channels, channels, kernel_size, padding=kernel_size // 2),
            nn.Dropout(p_dropout),
        )

    def forward(self, x, padding_mask):
        attn_input = self.self_attn_norm(x)
        attn_output, _ = self.self_attn(
            attn_input,
            attn_input,
            attn_input,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        x = x + self.self_attn_dropout(attn_output)
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        ffn_input = self.ffn_norm(x).transpose(1, 2)
        x = x + self.ffn(ffn_input).transpose(1, 2)
        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class FFTPrenet(nn.Module):
    """A compact FFT encoder that produces contextual phoneme features."""

    def __init__(self, in_channels, channels, n_layers, n_heads, filter_channels, kernel_size, p_dropout):
        super().__init__()
        if channels % n_heads:
            raise ValueError(f"FFT prenet channels ({channels}) must be divisible by n_heads ({n_heads}).")
        if kernel_size % 2 == 0:
            raise ValueError(f"FFT prenet kernel_size must be odd, got {kernel_size}.")

        self.input_projection = nn.Conv1d(in_channels, channels, 1)
        self.blocks = nn.ModuleList(
            [
                FFTBlock(channels, n_heads, filter_channels, kernel_size, p_dropout)
                for _ in range(n_layers)
            ]
        )

    @staticmethod
    def _positional_encoding(length, channels, device, dtype):
        position = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, channels, 2, device=device, dtype=dtype) * (-math.log(10000.0) / channels)
        )
        encoding = torch.zeros(length, channels, device=device, dtype=dtype)
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term[: encoding[:, 1::2].shape[1]])
        return encoding.unsqueeze(0)

    def forward(self, x, x_mask):
        x = self.input_projection(x * x_mask).transpose(1, 2)
        padding_mask = ~x_mask.squeeze(1).bool()
        x = x + self._positional_encoding(x.shape[1], x.shape[2], x.device, x.dtype)
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            x = block(x, padding_mask)
        return x.transpose(1, 2) * x_mask


class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout):
        super().__init__()
        self.drop = torch.nn.Dropout(p_dropout)
        self.conv_1 = torch.nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = torch.nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = torch.nn.Conv1d(filter_channels, 1, 1)

    def forward(self, x, x_mask):
        x = self.conv_1(x * x_mask)
        x = torch.relu(x)
        x = self.norm_1(x)
        x = self.drop(x)
        x = self.conv_2(x * x_mask)
        x = torch.relu(x)
        x = self.norm_2(x)
        x = self.drop(x)
        return self.proj(x * x_mask) * x_mask


class TextFrontend(nn.Module):
    """Build phoneme features and durations."""

    def __init__(
        self,
        frontend_params,
        duration_predictor_params,
        n_vocab,
        spk_emb_dim=0,
        style_emb_dim=0,
        speaker_dropout=False,
        style_dropout=False,
    ):
        super().__init__()
        self.n_feats = frontend_params.n_feats
        self.n_channels = frontend_params.n_channels
        self.spk_emb_dim = spk_emb_dim
        self.style_emb_dim = style_emb_dim
        # The frontend is the first of the two places a condition reaches the model, so
        # a dropped condition has to be absent from the phoneme features as well: they
        # are what the generator receives as its frame-aligned condition, and a speaker
        # the prenet had already mixed in would still be there for the branch that is
        # supposed to be without one.
        self.condition_dropout = ConditionDropout(
            spk_emb_dim if speaker_dropout else 0,
            style_emb_dim if style_dropout else 0,
        )

        self.embedding = torch.nn.Embedding(n_vocab, self.n_channels)
        torch.nn.init.normal_(self.embedding.weight, 0.0, self.n_channels**-0.5)

        prenet_input_channels = self.n_channels + spk_emb_dim + style_emb_dim
        if frontend_params.prenet:
            self.prenet = FFTPrenet(
                prenet_input_channels,
                self.n_feats,
                n_layers=getattr(frontend_params, "prenet_n_layers", 4),
                n_heads=getattr(frontend_params, "prenet_n_heads", 1),
                filter_channels=getattr(frontend_params, "prenet_filter_channels", self.n_feats * 2),
                kernel_size=getattr(frontend_params, "prenet_kernel_size", 9),
                p_dropout=getattr(frontend_params, "prenet_p_dropout", 0.1),
            )
        else:
            self.prenet = nn.Conv1d(prenet_input_channels, self.n_feats, 1)

        self.duration_predictor = DurationPredictor(
            self.n_feats,
            duration_predictor_params.filter_channels_dp,
            duration_predictor_params.kernel_size,
            duration_predictor_params.p_dropout,
        )
        self.output_channels = self.n_feats
        # Keep the generator condition and the MAS acoustic prior separate.  A
        # small, non-degenerate initialization gives MAS mel-scale scores when
        # warm-starting a frontend whose features can have a much larger scale.
        self.alignment_projection = nn.Conv1d(self.output_channels, self.n_feats, 1)
        nn.init.normal_(self.alignment_projection.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.alignment_projection.bias)

    def forward(self, x, x_lengths, spk_vectors=None, style_vectors=None, drop_speaker=None, drop_style=None):
        """Return conditioned prenet phoneme features, predicted log durations, and mask.

        ``drop_speaker`` and ``drop_style`` select the items whose condition is replaced
        by its learned null vector, for classifier-free guidance. The duration predictor
        reads the same features, so a dropped item's durations are predicted without
        that condition too - which is what makes the unconditional field an honest one.
        """
        x = self.embedding(x) * math.sqrt(self.n_channels)
        x = torch.transpose(x, 1, -1)
        x_mask = torch.unsqueeze(sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)
        spk_vectors, style_vectors = self.condition_dropout(spk_vectors, style_vectors, drop_speaker, drop_style)
        phoneme_features = self._mix_condition_vectors(x, spk_vectors, style_vectors)
        phoneme_features = self.prenet(phoneme_features, x_mask) * x_mask
        logw = self.duration_predictor(phoneme_features.detach(), x_mask)
        return phoneme_features, logw, x_mask

    def alignment_prior(self, phoneme_features, x_mask):
        """Project semantic phoneme features into the mel-space MAS prior."""
        return self.alignment_projection(phoneme_features) * x_mask

    def _mix_condition_vectors(self, phoneme_features, spk_vectors, style_vectors):
        """Append utterance-level conditions to every phoneme before the prenet."""
        condition_features = [phoneme_features]
        for vectors, dimension, name in (
            (spk_vectors, self.spk_emb_dim, "speaker"),
            (style_vectors, self.style_emb_dim, "style"),
        ):
            if dimension == 0:
                if vectors is not None:
                    raise ValueError(f"This frontend was configured without {name}-vector conditioning.")
                continue
            if vectors is None:
                raise ValueError(f"{name.capitalize()} vectors are required for the frontend.")
            if vectors.ndim != 2 or vectors.shape != (phoneme_features.shape[0], dimension):
                raise ValueError(
                    f"Expected {name} vectors with shape ({phoneme_features.shape[0]}, {dimension}), "
                    f"got {tuple(vectors.shape)}."
                )
            vectors = vectors.to(device=phoneme_features.device, dtype=phoneme_features.dtype).unsqueeze(-1)
            condition_features.append(vectors.expand(-1, -1, phoneme_features.shape[-1]))
        return torch.cat(condition_features, dim=1)

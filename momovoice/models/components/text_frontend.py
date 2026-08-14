"""Phoneme frontend."""

import math

import torch
import torch.nn as nn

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


class ConvReluNorm(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, kernel_size, n_layers, p_dropout):
        super().__init__()
        self.n_layers = n_layers

        self.conv_layers = torch.nn.ModuleList()
        self.norm_layers = torch.nn.ModuleList()
        self.conv_layers.append(torch.nn.Conv1d(in_channels, hidden_channels, kernel_size, padding=kernel_size // 2))
        self.norm_layers.append(LayerNorm(hidden_channels))
        self.relu_drop = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Dropout(p_dropout))
        for _ in range(n_layers - 1):
            self.conv_layers.append(
                torch.nn.Conv1d(hidden_channels, hidden_channels, kernel_size, padding=kernel_size // 2)
            )
            self.norm_layers.append(LayerNorm(hidden_channels))
        self.proj = torch.nn.Conv1d(hidden_channels, out_channels, 1)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()

    def forward(self, x, x_mask):
        x_org = x
        for i in range(self.n_layers):
            x = self.conv_layers[i](x * x_mask)
            x = self.norm_layers[i](x)
            x = self.relu_drop(x)
        return (x_org + self.proj(x)) * x_mask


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

    def __init__(self, frontend_params, duration_predictor_params, n_vocab, spk_emb_dim=0, style_emb_dim=0):
        super().__init__()
        self.n_feats = frontend_params.n_feats
        self.n_channels = frontend_params.n_channels
        self.spk_emb_dim = spk_emb_dim
        self.style_emb_dim = style_emb_dim

        self.embedding = torch.nn.Embedding(n_vocab, self.n_channels)
        torch.nn.init.normal_(self.embedding.weight, 0.0, self.n_channels**-0.5)

        if frontend_params.prenet:
            self.prenet = ConvReluNorm(
                self.n_channels,
                self.n_channels,
                self.n_channels,
                kernel_size=5,
                n_layers=3,
                p_dropout=0.5,
            )
        else:
            self.prenet = lambda x, x_mask: x

        self.duration_predictor = DurationPredictor(
            self.n_channels,
            duration_predictor_params.filter_channels_dp,
            duration_predictor_params.kernel_size,
            duration_predictor_params.p_dropout,
        )
        prior_channels = self.n_channels + spk_emb_dim + style_emb_dim
        self.alignment_projection = torch.nn.Conv1d(prior_channels, self.n_feats, 1)

    def forward(self, x, x_lengths):
        """Return prenet phoneme features, predicted log durations, and mask."""
        x = self.embedding(x) * math.sqrt(self.n_channels)
        x = torch.transpose(x, 1, -1)
        x_mask = torch.unsqueeze(sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)
        phoneme_features = self.prenet(x, x_mask)
        logw = self.duration_predictor(phoneme_features.detach(), x_mask)
        return phoneme_features, logw, x_mask

    def alignment_prior(self, phoneme_features, x_mask, spk_vectors=None, style_vectors=None):
        """Build the acoustic prior for MAS."""
        prior_features = [phoneme_features]
        for vectors, dimension, name in (
            (spk_vectors, self.spk_emb_dim, "speaker"),
            (style_vectors, self.style_emb_dim, "style"),
        ):
            if dimension == 0:
                if vectors is not None:
                    raise ValueError(f"This frontend was configured without {name}-vector conditioning.")
                continue
            if vectors is None:
                raise ValueError(f"{name.capitalize()} vectors are required for the alignment prior.")
            if vectors.ndim != 2 or vectors.shape != (phoneme_features.shape[0], dimension):
                raise ValueError(
                    f"Expected {name} vectors with shape ({phoneme_features.shape[0]}, {dimension}), "
                    f"got {tuple(vectors.shape)}."
                )
            condition_features = vectors.to(dtype=phoneme_features.dtype).unsqueeze(-1)
            prior_features.append(condition_features.expand(-1, -1, phoneme_features.shape[-1]))
        prior_features = torch.cat(prior_features, dim=1)
        return self.alignment_projection(prior_features) * x_mask

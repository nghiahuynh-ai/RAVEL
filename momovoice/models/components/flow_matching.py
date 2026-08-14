from abc import ABC

import torch
import torch.nn.functional as F

from momovoice.models.components.generator import Generator
from momovoice.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


class BASECFM(torch.nn.Module, ABC):
    def __init__(
        self,
        n_feats,
        cfm_params,
        spk_emb_dim=0,
        style_emb_dim=0,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.spk_emb_dim = spk_emb_dim
        self.style_emb_dim = style_emb_dim
        self.solver = cfm_params.solver

        self.estimator = None

    @torch.inference_mode()
    def forward(self, cond, mask, n_timesteps, temperature=1.0, spk_vectors=None, style_vectors=None):
        """Generate a mel-spectrogram from pure Gaussian noise.

        Args:
            cond (torch.Tensor): frame-aligned phoneme condition.
                shape: (batch_size, condition_channels, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            n_timesteps (int): number of diffusion steps
            temperature (float, optional): temperature for scaling noise. Defaults to 1.0.
            spk_vectors (torch.Tensor, optional): speaker vectors.
                shape: (batch_size, spk_emb_dim)
            style_vectors (torch.Tensor, optional): style vectors.
                shape: (batch_size, style_emb_dim)
        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, cond.shape[0])
        self._validate_style_vectors(style_vectors, cond.shape[0])
        x0 = torch.randn(
            cond.shape[0],
            self.n_feats,
            cond.shape[-1],
            device=cond.device,
            dtype=cond.dtype,
        ) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=cond.device, dtype=cond.dtype)
        return self.solve_euler(
            x0,
            t_span=t_span,
            mask=mask,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
            cond=cond,
        )

    @staticmethod
    def _validate_condition(cond, mask):
        if cond is None:
            raise ValueError("A frame-aligned phoneme condition is required for flow matching.")
        if cond.ndim != 3:
            raise ValueError(f"Expected cond to have shape (batch, channels, frames), got {tuple(cond.shape)}.")
        if cond.shape[0] != mask.shape[0] or cond.shape[-1] != mask.shape[-1]:
            raise ValueError(
                "Condition and mask must have the same batch size and frame length: "
                f"got cond={tuple(cond.shape)} and mask={tuple(mask.shape)}."
            )

    def _validate_speaker_vectors(self, spk_vectors, batch_size):
        self._validate_vectors(spk_vectors, self.spk_emb_dim, batch_size, "speaker")

    def _validate_style_vectors(self, style_vectors, batch_size):
        self._validate_vectors(style_vectors, self.style_emb_dim, batch_size, "style")

    @staticmethod
    def _validate_vectors(vectors, dimension, batch_size, name):
        label = f"{name.capitalize()} vectors"
        if dimension == 0:
            if vectors is not None:
                raise ValueError(f"This generator was configured without {name}-vector conditioning.")
            return
        if vectors is None:
            raise ValueError(f"{label} are required for this generator.")
        if vectors.ndim != 2 or vectors.shape != (batch_size, dimension):
            raise ValueError(
                f"Expected {name} vectors with shape ({batch_size}, {dimension}), got {tuple(vectors.shape)}."
            )
        if not torch.is_floating_point(vectors):
            raise ValueError(f"{label} must use a floating-point dtype.")

    def solve_euler(self, x, t_span, mask, spk_vectors=None, style_vectors=None, cond=None):
        """
        Fixed euler solver for ODEs.
        Args:
            x (torch.Tensor): initial state x0
            t_span (torch.Tensor): n_timesteps interpolated
                shape: (n_timesteps + 1,)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            spk_vectors (torch.Tensor, optional): speaker vectors.
                shape: (batch_size, spk_emb_dim)
            style_vectors (torch.Tensor, optional): style vectors.
                shape: (batch_size, style_emb_dim)
            cond (torch.Tensor): frame-aligned phoneme condition.
                shape: (batch_size, condition_channels, mel_timesteps)
        """
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        for step in range(1, len(t_span)):
            dphi_dt = self.estimator(
                x,
                mask,
                t,
                spk_vectors=spk_vectors,
                style_vectors=style_vectors,
                cond=cond,
            )

            x = x + dt * dphi_dt
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return x

    def compute_loss(self, x1, mask, cond, spk_vectors=None, style_vectors=None):
        """Computes diffusion loss

        Args:
            x1 (torch.Tensor): Target
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): target mask
                shape: (batch_size, 1, mel_timesteps)
            cond (torch.Tensor): frame-aligned phoneme condition.
                shape: (batch_size, condition_channels, mel_timesteps)
            spk_vectors (torch.Tensor, optional): speaker vectors.
                shape: (batch_size, spk_emb_dim)
            style_vectors (torch.Tensor, optional): style vectors.
                shape: (batch_size, style_emb_dim)

        Returns:
            loss: conditional flow matching loss
            xt: conditional flow sample at time t
                shape: (batch_size, n_feats, mel_timesteps)
        """
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, x1.shape[0])
        self._validate_style_vectors(style_vectors, x1.shape[0])
        if x1.shape[0] != cond.shape[0] or x1.shape[-1] != cond.shape[-1]:
            raise ValueError(
                "Target mel and condition must have the same batch size and frame length: "
                f"got mel={tuple(x1.shape)} and cond={tuple(cond.shape)}."
            )

        b = x1.shape[0]

        t = torch.rand([b, 1, 1], device=x1.device, dtype=x1.dtype)
        x0 = torch.randn_like(x1)
        xt = t * x1 + (1 - t) * x0
        u = x1 - x0

        loss = F.mse_loss(
            self.estimator(
                xt,
                mask,
                t.squeeze(),
                spk_vectors=spk_vectors,
                style_vectors=style_vectors,
                cond=cond,
            ),
            u,
            reduction="sum",
        ) / (
            torch.sum(mask) * u.shape[1]
        )
        return loss, xt


class FlowMatchingGenerator(BASECFM):
    def __init__(
        self,
        in_channels,
        out_channel,
        condition_channels,
        cfm_params,
        generator_params,
        spk_emb_dim=0,
        style_emb_dim=0,
    ):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
        )

        estimator_in_channels = in_channels + condition_channels
        self.estimator = Generator(
            in_channels=estimator_in_channels,
            out_channels=out_channel,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            **generator_params,
        )

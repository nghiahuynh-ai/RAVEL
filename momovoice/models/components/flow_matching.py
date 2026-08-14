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
    def forward(
        self,
        cond,
        mask,
        n_timesteps,
        temperature=1.0,
        spk_vectors=None,
        style_vectors=None,
        generation_mode=None,
    ):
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
        if generation_mode not in (None, "parallel"):
            raise ValueError(
                "Causal generation requires cfm.mode=meanflow_forcing and a checkpoint trained with that mode."
            )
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


class MeanFlowForcingGenerator(BASECFM):
    """Schedule-aware MeanFlow model with parallel and causal generation.

    A training sample carries one flow time per mel frame.  Parallel mode uses
    the same interval for every frame; causal mode uses independent intervals
    and a lower-triangular acoustic attention mask.  ``U`` predicts the whole
    displacement from the current schedule time ``t`` to the target ``r`` so a
    schedule row requires exactly one function evaluation at inference.
    """

    _VALID_MODES = {"parallel", "causal"}
    _VALID_TRAIN_SCHEDULES = {"parallel", "causal", "mixed"}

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

        self.inference_mode = getattr(cfm_params, "inference_mode", "parallel")
        self.train_schedule = getattr(cfm_params, "train_schedule", "mixed")
        self.causal_training_probability = float(getattr(cfm_params, "causal_training_probability", 0.5))
        self.causal_chunk_size = int(getattr(cfm_params, "causal_chunk_size", 16))
        self.min_interval = float(getattr(cfm_params, "min_interval", 1e-3))
        self.full_interval_probability = float(getattr(cfm_params, "full_interval_probability", 0.25))

        if self.inference_mode not in self._VALID_MODES:
            raise ValueError(f"Unknown MeanFlow-Forcing inference mode: {self.inference_mode}.")
        if self.train_schedule not in self._VALID_TRAIN_SCHEDULES:
            raise ValueError(f"Unknown MeanFlow-Forcing training schedule: {self.train_schedule}.")
        if not 0.0 <= self.causal_training_probability <= 1.0:
            raise ValueError("causal_training_probability must be in [0, 1].")
        if self.causal_chunk_size <= 0:
            raise ValueError("causal_chunk_size must be positive.")
        if not 0.0 < self.min_interval <= 1.0:
            raise ValueError("min_interval must be in (0, 1].")
        if not 0.0 <= self.full_interval_probability <= 1.0:
            raise ValueError("full_interval_probability must be in [0, 1].")

        generator_kwargs = dict(generator_params)
        generator_kwargs["local_time_conditioning"] = True
        self.estimator = Generator(
            in_channels=in_channels + condition_channels,
            out_channels=out_channel,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            **generator_kwargs,
        )

    def _sample_time_pairs(self, batch_size, length, device, dtype, causal):
        """Sample valid per-frame intervals r <= t for MeanFlow training."""
        shape = (batch_size, length) if causal else (batch_size, 1)
        r = torch.rand(shape, device=device, dtype=dtype) * (1.0 - self.min_interval)
        max_interval = 1.0 - r
        delta = self.min_interval + torch.rand(shape, device=device, dtype=dtype) * (max_interval - self.min_interval)
        t = r + delta

        if causal:
            # Match an actual causal sampling row: completed chunks are clean
            # context, the frontier chunk is traversed, and later chunks stay
            # fully uncertain. The frontier is randomized across the batch.
            n_chunks = (length + self.causal_chunk_size - 1) // self.causal_chunk_size
            frontier = torch.randint(n_chunks, (batch_size, 1), device=device)
            chunk_index = (torch.arange(length, device=device) // self.causal_chunk_size).unsqueeze(0)
            completed = chunk_index < frontier
            future = chunk_index > frontier
            r = torch.where(completed, torch.zeros_like(r), r)
            t = torch.where(completed, torch.zeros_like(t), t)
            r = torch.where(future, torch.ones_like(r), r)
            t = torch.where(future, torch.ones_like(t), t)
            if self.full_interval_probability and torch.rand((), device=device) < self.full_interval_probability:
                active = ~(completed | future)
                r = torch.where(active, torch.zeros_like(r), r)
                t = torch.where(active, torch.ones_like(t), t)
        else:
            # JVP dual tensors require non-overlapping storage; ``expand``
            # alone leaves every frame sharing one scalar time value.
            r = r.expand(batch_size, length).clone()
            t = t.expand(batch_size, length).clone()
            if self.full_interval_probability and torch.rand((), device=device) < self.full_interval_probability:
                r = torch.zeros_like(r)
                t = torch.ones_like(t)
        return r, t

    def _sample_training_schedule(self, batch_size, length, device, dtype):
        if self.train_schedule == "parallel":
            causal = False
        elif self.train_schedule == "causal":
            causal = True
        else:
            causal = bool(torch.rand((), device=device) < self.causal_training_probability)
        r, t = self._sample_time_pairs(batch_size, length, device, dtype, causal=causal)
        return r, t, causal

    def _parallel_schedule(self, batch_size, length, n_timesteps, device, dtype):
        schedule = []
        for step in range(1, n_timesteps + 1):
            target_time = 1.0 - step / n_timesteps
            schedule.append(torch.full((batch_size, length), target_time, device=device, dtype=dtype))
        return schedule

    def _causal_schedule(self, batch_size, length, n_timesteps, device, dtype):
        """Return a strict causal schedule with ``n_timesteps`` updates per chunk."""
        n_chunks = (length + self.causal_chunk_size - 1) // self.causal_chunk_size
        chunk_index = torch.arange(length, device=device) // self.causal_chunk_size
        schedule = []
        for chunk in range(n_chunks):
            completed = chunk_index < chunk
            active = chunk_index == chunk
            for step in range(1, n_timesteps + 1):
                active_time = 1.0 - step / n_timesteps
                target = torch.ones(length, device=device, dtype=dtype)
                target = torch.where(completed, torch.zeros_like(target), target)
                target = torch.where(active, torch.full_like(target, active_time), target)
                schedule.append(target.unsqueeze(0).expand(batch_size, -1))
        return schedule

    def _resolve_generation_mode(self, generation_mode):
        mode = generation_mode or self.inference_mode
        if mode not in self._VALID_MODES:
            raise ValueError(f"generation_mode must be one of {sorted(self._VALID_MODES)}, got {mode!r}.")
        return mode

    @torch.inference_mode()
    def forward(
        self,
        cond,
        mask,
        n_timesteps,
        temperature=1.0,
        spk_vectors=None,
        style_vectors=None,
        generation_mode=None,
    ):
        """Generate a mel spectrogram with a parallel or causal MFF schedule."""
        if n_timesteps <= 0:
            raise ValueError(f"n_timesteps must be positive, got {n_timesteps}.")
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, cond.shape[0])
        self._validate_style_vectors(style_vectors, cond.shape[0])

        mode = self._resolve_generation_mode(generation_mode)
        batch_size, length = cond.shape[0], cond.shape[-1]
        x = torch.randn(
            batch_size,
            self.n_feats,
            length,
            device=cond.device,
            dtype=cond.dtype,
        ) * temperature
        current_time = torch.ones((batch_size, length), device=cond.device, dtype=cond.dtype)
        if mode == "parallel":
            schedule = self._parallel_schedule(batch_size, length, n_timesteps, cond.device, cond.dtype)
        else:
            schedule = self._causal_schedule(batch_size, length, n_timesteps, cond.device, cond.dtype)

        for target_time in schedule:
            displacement = self.estimator(
                x,
                mask,
                current_time,
                spk_vectors=spk_vectors,
                style_vectors=style_vectors,
                cond=cond,
                r=target_time,
                causal=mode == "causal",
            )
            active = (current_time - target_time).unsqueeze(1) > 0
            x = torch.where(active, x - displacement, x)
            current_time = target_time

        return x * mask

    def compute_loss(self, x1, mask, cond, spk_vectors=None, style_vectors=None):
        """MeanFlow identity loss over independently scheduled mel frames."""
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, x1.shape[0])
        self._validate_style_vectors(style_vectors, x1.shape[0])
        if x1.shape[0] != cond.shape[0] or x1.shape[-1] != cond.shape[-1]:
            raise ValueError(
                "Target mel and condition must have the same batch size and frame length: "
                f"got mel={tuple(x1.shape)} and cond={tuple(cond.shape)}."
            )
        if self.estimator.checkpoint_activations:
            raise ValueError("MeanFlow-Forcing requires checkpoint_activations=false because its loss uses torch.func.jvp.")

        batch_size, length = x1.shape[0], x1.shape[-1]
        r, t, causal = self._sample_training_schedule(batch_size, length, x1.device, x1.dtype)
        noise = torch.randn_like(x1)
        z = (1.0 - t.unsqueeze(1)) * x1 + t.unsqueeze(1) * noise
        interval = t - r
        conditional_schedule_velocity = interval.unsqueeze(1) * (noise - x1)

        def meanflow_fn(z_value, r_value, t_value):
            return self.estimator(
                z_value,
                mask,
                t_value,
                spk_vectors=spk_vectors,
                style_vectors=style_vectors,
                cond=cond,
                r=r_value,
                causal=causal,
                jvp_compatible=True,
            )

        displacement, derivative = torch.func.jvp(
            meanflow_fn,
            (z, r, t),
            (conditional_schedule_velocity, torch.zeros_like(r), interval),
        )
        target = (conditional_schedule_velocity - derivative).detach()
        active_mask = (interval > 0).unsqueeze(1).to(dtype=x1.dtype) * mask
        error = (displacement - target).pow(2) * active_mask
        loss = error.sum() / (active_mask.sum() * x1.shape[1]).clamp_min(1.0)
        return loss, z

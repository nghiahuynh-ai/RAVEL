from abc import ABC

import torch
import torch.nn.functional as F

from momovoice.models.components.conditioning import ConditionBranch, ConditionDropout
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
        speaker_dropout=False,
        style_dropout=False,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.spk_emb_dim = spk_emb_dim
        self.style_emb_dim = style_emb_dim
        self.solver = cfm_params.solver
        # The generator is the second place a condition reaches the model, through the
        # flow-time embedding that modulates every DiT block. It keeps its own null
        # vectors rather than sharing the frontend's: the two see the condition at
        # different points and have no reason to represent its absence identically.
        self.condition_dropout = ConditionDropout(
            spk_emb_dim if speaker_dropout else 0,
            style_emb_dim if style_dropout else 0,
        )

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
        guidance=None,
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
            guidance (list[ConditionBranch], optional): classifier-free guidance
                branches. Each step's velocity becomes their coefficient-weighted sum
                instead of a single conditional estimate.
        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        if generation_mode not in (None, "parallel"):
            raise ValueError(
                "Causal generation requires cfm.mode=cfm_forcing and a checkpoint trained with that mode."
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
            branches=self._prepare_branches(cond, spk_vectors, style_vectors, guidance),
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

    def _prepare_branches(self, cond, spk_vectors, style_vectors, guidance):
        """Resolve a guided step's branches into the arguments each estimator call takes.

        Without guidance there is one branch - the conditioning as it was given,
        weighted one - so an unguided sample keeps costing exactly one forward pass per
        step. The null substitution happens here rather than inside the loop because a
        branch's conditioning does not change along the trajectory.
        """
        branches = [ConditionBranch(1.0, cond)] if guidance is None else list(guidance)
        if not branches:
            raise ValueError("Guidance must name at least one branch to evaluate.")

        prepared = []
        for branch in branches:
            if branch.cond.shape != cond.shape:
                raise ValueError(
                    "Every guidance branch must condition on the same frame grid: got "
                    f"{tuple(branch.cond.shape)} against {tuple(cond.shape)}."
                )
            branch_spk, branch_style = self.condition_dropout(
                spk_vectors, style_vectors, branch.drop_speaker, branch.drop_style
            )
            prepared.append((branch.coefficient, branch.cond, branch_spk, branch_style))
        return prepared

    def _guided_velocity(self, x, mask, t, branches, **estimator_kwargs):
        """Velocity at ``x``: every branch's estimate, added with its coefficient.

        The branches are evaluated one after another rather than stacked into one
        batch. The arithmetic is the same either way, and keeping them separate holds
        the peak activation memory of a step at what an unguided step already costs,
        which matters because the callers size their batches against a whole
        utterance's worth of frames.
        """
        velocity = None
        for coefficient, cond, spk_vectors, style_vectors in branches:
            estimate = self.estimator(
                x,
                mask,
                t,
                spk_vectors=spk_vectors,
                style_vectors=style_vectors,
                cond=cond,
                **estimator_kwargs,
            )
            estimate = estimate * coefficient
            velocity = estimate if velocity is None else velocity + estimate
        return velocity

    def solve_euler(self, x, t_span, mask, branches):
        """
        Fixed euler solver for ODEs.
        Args:
            x (torch.Tensor): initial state x0
            t_span (torch.Tensor): n_timesteps interpolated
                shape: (n_timesteps + 1,)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            branches (list): ``(coefficient, cond, spk_vectors, style_vectors)`` per
                guidance branch, as returned by :meth:`_prepare_branches`.
        """
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        for step in range(1, len(t_span)):
            dphi_dt = self._guided_velocity(x, mask, t, branches)

            x = x + dt * dphi_dt
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return x

    def compute_loss(self, x1, mask, cond, spk_vectors=None, style_vectors=None, drop_speaker=None, drop_style=None):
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
            drop_speaker (torch.Tensor, optional): items whose speaker condition is
                replaced by the learned null vector, for classifier-free guidance.
                shape: (batch_size,)
            drop_style (torch.Tensor, optional): the same for the style condition.
                shape: (batch_size,)

        Returns:
            loss: conditional flow matching loss
            xt: conditional flow sample at time t
                shape: (batch_size, n_feats, mel_timesteps)
        """
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, x1.shape[0])
        self._validate_style_vectors(style_vectors, x1.shape[0])
        spk_vectors, style_vectors = self.condition_dropout(spk_vectors, style_vectors, drop_speaker, drop_style)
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
        speaker_dropout=False,
        style_dropout=False,
    ):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            speaker_dropout=speaker_dropout,
            style_dropout=style_dropout,
        )

        estimator_in_channels = in_channels + condition_channels
        self.estimator = Generator(
            in_channels=estimator_in_channels,
            out_channels=out_channel,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            **generator_params,
        )


class CFMForcingGenerator(BASECFM):
    """Schedule-aware CFM model with parallel and causal generation.

    Each mel frame is conditioned on its own flow time.  CFM interpolates from
    Gaussian noise at time zero to the target mel at time one.  In causal mode,
    completed chunks are clean context, the active chunk advances through the
    flow, and future chunks remain noisy.  The lower-triangular acoustic mask
    ensures a frame never reads noisy future frames.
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
        speaker_dropout=False,
        style_dropout=False,
    ):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            speaker_dropout=speaker_dropout,
            style_dropout=style_dropout,
        )

        self.inference_mode = getattr(cfm_params, "inference_mode", "parallel")
        self.train_schedule = getattr(cfm_params, "train_schedule", "mixed")
        self.causal_training_probability = float(getattr(cfm_params, "causal_training_probability", 0.5))
        self.causal_chunk_size = int(getattr(cfm_params, "causal_chunk_size", 16))

        if self.inference_mode not in self._VALID_MODES:
            raise ValueError(f"Unknown CFM-Forcing inference mode: {self.inference_mode}.")
        if self.train_schedule not in self._VALID_TRAIN_SCHEDULES:
            raise ValueError(f"Unknown CFM-Forcing training schedule: {self.train_schedule}.")
        if not 0.0 <= self.causal_training_probability <= 1.0:
            raise ValueError("causal_training_probability must be in [0, 1].")
        if self.causal_chunk_size <= 0:
            raise ValueError("causal_chunk_size must be positive.")

        generator_kwargs = dict(generator_params)
        generator_kwargs["local_time_conditioning"] = True
        self.estimator = Generator(
            in_channels=in_channels + condition_channels,
            out_channels=out_channel,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            **generator_kwargs,
        )

    def _sample_times(self, batch_size, length, device, dtype, causal):
        """Sample local CFM times, matching parallel or causal generation rows."""
        if not causal:
            return torch.rand((batch_size, 1), device=device, dtype=dtype).expand(batch_size, length).clone()

        # Completed chunks are clean CFM context (t=1), the active chunk has
        # independently sampled noise levels, and future chunks remain pure
        # noise (t=0).  This gives causal training the same information shape
        # used during left-to-right sampling.
        times = torch.rand((batch_size, length), device=device, dtype=dtype)
        n_chunks = (length + self.causal_chunk_size - 1) // self.causal_chunk_size
        frontier = torch.randint(n_chunks, (batch_size, 1), device=device)
        chunk_index = (torch.arange(length, device=device) // self.causal_chunk_size).unsqueeze(0)
        completed = chunk_index < frontier
        future = chunk_index > frontier
        times = torch.where(completed, torch.ones_like(times), times)
        return torch.where(future, torch.zeros_like(times), times)

    def _sample_training_schedule(self, batch_size, length, device, dtype):
        if self.train_schedule == "parallel":
            causal = False
        elif self.train_schedule == "causal":
            causal = True
        else:
            causal = bool(torch.rand((), device=device) < self.causal_training_probability)
        times = self._sample_times(batch_size, length, device, dtype, causal=causal)
        return times, causal

    def _parallel_schedule(self, batch_size, length, n_timesteps, device, dtype):
        schedule = []
        for step in range(1, n_timesteps + 1):
            target_time = step / n_timesteps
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
                active_time = step / n_timesteps
                target = torch.zeros(length, device=device, dtype=dtype)
                target = torch.where(completed, torch.ones_like(target), target)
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
        guidance=None,
    ):
        """Generate a mel spectrogram with a parallel or causal CFM schedule."""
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
        current_time = torch.zeros((batch_size, length), device=cond.device, dtype=cond.dtype)
        if mode == "parallel":
            schedule = self._parallel_schedule(batch_size, length, n_timesteps, cond.device, cond.dtype)
        else:
            schedule = self._causal_schedule(batch_size, length, n_timesteps, cond.device, cond.dtype)

        branches = self._prepare_branches(cond, spk_vectors, style_vectors, guidance)
        for target_time in schedule:
            velocity = self._guided_velocity(x, mask, current_time, branches, causal=mode == "causal")
            dt = (target_time - current_time).unsqueeze(1)
            x = x + dt * velocity
            current_time = target_time

        return x * mask

    def compute_loss(self, x1, mask, cond, spk_vectors=None, style_vectors=None, drop_speaker=None, drop_style=None):
        """Conditional flow-matching loss over independently scheduled frames."""
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, x1.shape[0])
        self._validate_style_vectors(style_vectors, x1.shape[0])
        spk_vectors, style_vectors = self.condition_dropout(spk_vectors, style_vectors, drop_speaker, drop_style)
        if x1.shape[0] != cond.shape[0] or x1.shape[-1] != cond.shape[-1]:
            raise ValueError(
                "Target mel and condition must have the same batch size and frame length: "
                f"got mel={tuple(x1.shape)} and cond={tuple(cond.shape)}."
            )
        batch_size, length = x1.shape[0], x1.shape[-1]
        times, causal = self._sample_training_schedule(batch_size, length, x1.device, x1.dtype)
        noise = torch.randn_like(x1)
        xt = times.unsqueeze(1) * x1 + (1.0 - times.unsqueeze(1)) * noise
        velocity = self.estimator(
            xt,
            mask,
            times,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
            cond=cond,
            causal=causal,
        )
        target = noise.neg().add(x1)
        error = (velocity - target).pow(2) * mask
        loss = error.sum() / (mask.sum() * x1.shape[1]).clamp_min(1.0)
        return loss, xt

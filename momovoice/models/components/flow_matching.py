import math
import time
from abc import ABC
from dataclasses import dataclass

import torch

from momovoice.models.components.conditioning import ConditionBranch, ConditionDropout
from momovoice.models.components.generator import Generator, ResidualFields
from momovoice.models.components.reward_conditioning import validate_reward_bins
from momovoice.models.components.reward_experts import RewardExperts
from momovoice.models.components.sampling import TaperedStepSizeScheduler
from momovoice.utils.generation_metrics import synchronize_device
from momovoice.utils.pylogger import get_pylogger

log = get_pylogger(__name__)


@dataclass
class StreamingMelWindow:
    mel: torch.Tensor
    start: int
    prefix_length: int
    output_length: int
    cgl_ms: float = 0.0

    @property
    def output(self):
        return self.mel[:, :, self.prefix_length : self.prefix_length + self.output_length]


class BASECFM(torch.nn.Module, ABC):
    def __init__(
        self,
        n_feats,
        cfm_params,
        spk_emb_dim=0,
        style_emb_dim=0,
        speaker_dropout=False,
        style_dropout=False,
        reward_num_bins=0,
        rw_route=False,
        rw_route_loss_weights=None,
        rw_route_experts=None,
        z_loss_weight=0.1,
    ):
        super().__init__()
        self.n_feats = n_feats
        self.spk_emb_dim = spk_emb_dim
        self.style_emb_dim = style_emb_dim
        self.reward_num_bins = reward_num_bins
        if not isinstance(rw_route, bool):
            raise ValueError("rw_route must be a boolean.")
        self.reward_experts = RewardExperts.from_options(rw_route_experts)
        count = len(self.reward_experts.names)
        if rw_route_loss_weights is None:
            rw_route_loss_weights = (1.0,) * count
        if len(rw_route_loss_weights) != count or not all(
            math.isfinite(value) and value >= 0 for value in rw_route_loss_weights
        ):
            raise ValueError(f"RW-Route loss weights must contain {count} finite non-negative values.")
        self.rw_route = rw_route
        self.rw_route_loss_weights = tuple(rw_route_loss_weights)
        if isinstance(z_loss_weight, bool) or not isinstance(z_loss_weight, (int, float)) or not (
            math.isfinite(z_loss_weight) and z_loss_weight >= 0
        ):
            raise ValueError("rw_route.z_loss_weight must be finite and non-negative.")
        self.z_loss_weight = z_loss_weight
        self.last_route_metrics = {}
        self.guidance_totals = None
        self.solver = cfm_params.solver
        self.configure_sampling(
            scheduler=getattr(cfm_params, "sampling_scheduler", "uniform"),
            power=getattr(cfm_params, "sampling_power", 2.0),
        )
        # The generator is the second place a condition reaches the model, through the
        # flow-time embedding that modulates every DiT block. It keeps its own null
        # vectors rather than sharing the frontend's: the two see the condition at
        # different points and have no reason to represent its absence identically.
        self.condition_dropout = ConditionDropout(
            spk_emb_dim if speaker_dropout else 0,
            style_emb_dim if style_dropout else 0,
        )

        self.estimator = None

    def configure_sampling(self, scheduler=None, power=None):
        """Select uniform or tapered Euler step sizes without changing model weights."""
        scheduler = scheduler if scheduler is not None else getattr(self, "sampling_scheduler", "uniform")
        power = power if power is not None else getattr(self, "sampling_power", 2.0)
        if scheduler not in {"uniform", "tapered"}:
            raise ValueError(f"sampling_scheduler must be 'uniform' or 'tapered', got {scheduler!r}.")
        tapered = TaperedStepSizeScheduler(power)
        self.sampling_scheduler = scheduler
        self.sampling_power = tapered.power
        self.step_size_scheduler = tapered if scheduler == "tapered" else None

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
        reward_bins=None,
        negative_reward_bins=None,
        reward_guidance_scale=0.0,
        rw_route_sampling=None,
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
                "Streaming generation requires cfm.mode=cfm_forcing and a checkpoint trained with that mode."
            )
        if n_timesteps <= 0:
            raise ValueError(f"n_timesteps must be positive, got {n_timesteps}.")
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, cond.shape[0])
        self._validate_style_vectors(style_vectors, cond.shape[0])
        reward_kwargs = self._prepare_inference_kwargs(
            cond, reward_bins, negative_reward_bins, reward_guidance_scale, rw_route_sampling
        )
        x0 = (
            torch.randn(
                cond.shape[0],
                self.n_feats,
                cond.shape[-1],
                device=cond.device,
                dtype=cond.dtype,
            )
            * temperature
        )
        if self.step_size_scheduler is None:
            t_span = torch.linspace(0, 1, n_timesteps + 1, device=cond.device, dtype=cond.dtype)
            step_sizes = None
        else:
            t_span, step_sizes = self.step_size_scheduler(n_timesteps, device=cond.device, dtype=cond.dtype)
        return self.solve_euler(
            x0,
            t_span=t_span,
            mask=mask,
            branches=self._prepare_branches(cond, spk_vectors, style_vectors, guidance),
            step_sizes=step_sizes,
            **reward_kwargs,
        )

    def _prepare_inference_kwargs(self, cond, reward_bins, negative_reward_bins, scale, rw_route_sampling=None):
        """Resolve per-request routing or MIRO reward guidance before sampling.

        Unlike speaker/style CFG, MIRO contrasts two real reward levels, not a
        dropped condition. Its omega convention is (1 + omega) * high - omega * low.
        """
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("reward_guidance_scale must be finite and non-negative.")
        routing = {}
        if rw_route_sampling is not None:
            routing["rw_route_sampling"] = self.estimator.resolve_rw_route_sampling(rw_route_sampling)
        if not self.reward_num_bins:
            if reward_bins is not None or negative_reward_bins is not None or scale != 0.0:
                raise ValueError("Reward guidance requires a MIRO reward-conditioned generator.")
            return routing
        batch, device = cond.shape[0], cond.device
        if reward_bins is None:
            reward_bins = [self.reward_num_bins - 1] * 2
        if negative_reward_bins is None:
            negative_reward_bins = [0, 0]
        return {
            "reward_bins": validate_reward_bins(reward_bins, self.reward_num_bins, batch, device),
            "negative_reward_bins": validate_reward_bins(negative_reward_bins, self.reward_num_bins, batch, device),
            "reward_guidance_scale": scale,
        }

    def _training_reward_kwargs(self, reward_bins, sample_weights, x):
        if self.rw_route:
            if reward_bins is not None:
                raise ValueError("RW-Route and MIRO reward conditioning are mutually exclusive.")
            if self.training:
                count = len(self.reward_experts.names)
                if sample_weights is None or sample_weights.shape != (x.shape[0], count):
                    raise ValueError(f"RW-Route training requires sample_weights with shape (batch, {count}).")
                return {"return_heads": True}
            if sample_weights is not None:
                raise ValueError("RW-Route validation uses unweighted blended predictions; omit sample_weights.")
            return {}
        if self.reward_num_bins:
            if sample_weights is not None:
                raise ValueError("MIRO uses an unweighted FM loss; sample_weights must be omitted.")
            if reward_bins is None:
                raise ValueError("MIRO training and validation require the sample's reward_bins.")
            return {"reward_bins": validate_reward_bins(reward_bins, self.reward_num_bins, x.shape[0], x.device)}
        if reward_bins is not None:
            raise ValueError("reward_bins require a MIRO reward-conditioned generator.")
        return {}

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

    def _guided_velocity(
        self, x, mask, t, branches, reward_bins=None, negative_reward_bins=None,
        reward_guidance_scale=0.0, **estimator_kwargs
    ):
        """Velocity at ``x``: every branch's estimate, added with its coefficient.

        The branches are evaluated one after another rather than stacked into one
        batch. The arithmetic is the same either way, and keeping them separate holds
        the peak activation memory of a step at what an unguided step already costs,
        which matters because the callers size their batches against a whole
        utterance's worth of frames.
        """
        velocity = None
        if reward_bins is not None:
            estimator_kwargs = {**estimator_kwargs, "reward_bins": reward_bins}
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
            if reward_guidance_scale != 0.0:
                low = self.estimator(
                    x, mask, t, spk_vectors=spk_vectors, style_vectors=style_vectors, cond=cond,
                    **{**estimator_kwargs, "reward_bins": negative_reward_bins},
                )
                estimate = (1.0 + reward_guidance_scale) * estimate - reward_guidance_scale * low
            estimate = estimate * coefficient
            velocity = estimate if velocity is None else velocity + estimate
        return velocity

    def solve_euler(self, x, t_span, mask, branches, step_sizes=None, **reward_kwargs):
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
            step_sizes (torch.Tensor, optional): explicit integration increments,
                retained separately from rounded sampling times for tapered steps.
        """
        if step_sizes is not None:
            for t, dt in zip(t_span[:-1], step_sizes):
                x = x + dt * self._guided_velocity(x, mask, t, branches, **reward_kwargs)
            return x

        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        for step in range(1, len(t_span)):
            dphi_dt = self._guided_velocity(x, mask, t, branches, **reward_kwargs)

            x = x + dt * dphi_dt
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t

        return x

    @staticmethod
    def _masked_flow_loss(velocity, target, mask, sample_weights=None):
        error = (velocity.float() - target.float()).square() * mask
        # Keep the unweighted valid-frame denominator, including for EAWM.
        denominator = (mask.sum() * target.shape[1]).clamp_min(1.0)
        if sample_weights is not None:
            if sample_weights.ndim != 1 or sample_weights.shape[0] != target.shape[0]:
                raise ValueError("sample_weights must have shape (batch,).")
            if not torch.isfinite(sample_weights).all() or (sample_weights < 0).any():
                raise ValueError("sample_weights must be finite and non-negative.")
            # Reduce and divide before multiplying large exponential weights.
            # This preserves the exact objective while avoiding an overflowing
            # weighted frame sum when its final mean is representable.
            per_sample_loss = error.sum(dim=(1, 2)) / denominator
            loss = (per_sample_loss * sample_weights).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Quality-weighted FM loss is non-finite. Check model outputs and targets; "
                    "for EAWM, reduce quality_weighting.beta to limit exponential weights."
                )
            return loss
        return error.sum() / denominator

    def _accumulate_guidance(self, signed, flow_time):
        """Accumulate utterance counts and absolute guidance sums by flow-time quarter."""
        bins = (flow_time.reshape(-1, 1) * 4).long().clamp(max=3)
        membership = bins == torch.arange(4, device=bins.device)
        values = torch.cat((torch.ones_like(signed[:, :1]), signed.abs()), dim=1)
        totals = (membership[:, :, None] * values[:, None, :]).sum(dim=0)
        self.guidance_totals = totals if self.guidance_totals is None else self.guidance_totals + totals

    def _residual_loss(self, fields: ResidualFields, target, mask, sample_weights, flow_time):
        """Joint OT-CFM, conditional normalizer regression and signed corrections."""
        weights = sample_weights.detach().float()
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Residual training requires finite, strictly positive reward weights.")
        base_loss = self._masked_flow_loss(fields.base, target, mask)
        z_loss = torch.nn.functional.mse_loss(fields.z.float(), weights)
        # Only the base and Z losses train their respective readouts. All losses
        # still reach the shared DiT through their own predictions.
        error = target.float() - fields.base.detach().float()
        signed = 1.0 - fields.z.detach().float() / weights
        loss = base_loss + self.z_loss_weight * z_loss
        metrics = {"base_loss": base_loss.detach(), "z_loss": z_loss.detach()}
        base_norm = (fields.base.detach().float() * mask).norm().clamp_min(1e-8)
        deltas = []
        for i, name in enumerate(self.reward_experts.metrics):
            delta_target = signed[:, i, None, None] * error
            delta_loss = self._masked_flow_loss(fields.deltas[i], delta_target, mask, weights[:, i])
            loss = loss + self.rw_route_loss_weights[i] * delta_loss
            delta = fields.deltas[i].detach().float() * mask
            deltas.append(delta)
            metrics[f"{name}_loss"] = delta_loss.detach()
            metrics[f"{name}_z"] = fields.z[:, i].detach().mean()
            metrics[f"{name}_abs_guidance"] = signed[:, i].abs().mean()
            metrics[f"{name}_delta_ratio"] = delta.norm() / base_norm
        if len(deltas) == 2:
            metrics["delta_cosine"] = torch.nn.functional.cosine_similarity(
                deltas[0].flatten(1), deltas[1].flatten(1), dim=1
            ).mean()
        if flow_time is not None:
            self._accumulate_guidance(signed, flow_time)
        self.last_route_metrics = metrics
        return loss

    def _flow_matching_loss(self, velocity, target, mask, sample_weights=None, flow_time=None):
        if self.rw_route and self.training:
            if isinstance(velocity, ResidualFields):
                return self._residual_loss(velocity, target, mask, sample_weights, flow_time)
            if not isinstance(velocity, (tuple, list)) or len(velocity) != len(self.reward_experts.names):
                raise ValueError("RW-Route training requires one velocity per enabled reward expert.")
            losses = [
                self._masked_flow_loss(prediction, target, mask, sample_weights[:, index])
                for index, prediction in enumerate(velocity)
            ]
            self.last_route_metrics = {
                f"{name}_loss": loss.detach() for name, loss in zip(self.reward_experts.metrics, losses)
            }
            return sum(coefficient * loss for coefficient, loss in zip(self.rw_route_loss_weights, losses))
        # Validation measures the deployed blend with ordinary, unweighted MSE.
        self.last_route_metrics = {}
        return self._masked_flow_loss(velocity, target, mask, sample_weights)

    def compute_loss(
        self,
        x1,
        mask,
        cond,
        spk_vectors=None,
        style_vectors=None,
        drop_speaker=None,
        drop_style=None,
        sample_weights=None,
        reward_bins=None,
    ):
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
            sample_weights (torch.Tensor, optional): non-negative quality weights.
                shape: (batch_size,)

        Returns:
            loss: conditional flow matching loss
            xt: conditional flow sample at time t
                shape: (batch_size, n_feats, mel_timesteps)
        """
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, x1.shape[0])
        self._validate_style_vectors(style_vectors, x1.shape[0])
        reward_kwargs = self._training_reward_kwargs(reward_bins, sample_weights, x1)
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

        loss = self._flow_matching_loss(
            self.estimator(
                xt,
                mask,
                t.squeeze(),
                spk_vectors=spk_vectors,
                style_vectors=style_vectors,
                cond=cond,
                **reward_kwargs,
            ),
            u,
            mask,
            sample_weights,
            flow_time=t[:, 0, 0],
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
        reward_num_bins=0,
        rw_route=False,
        rw_route_kappa=4.0,
        rw_route_loss_weights=None,
        rw_route_sampling=None,
        rw_route_experts=None,
        residual_beta=None,
        z_loss_weight=0.1,
    ):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            speaker_dropout=speaker_dropout,
            style_dropout=style_dropout,
            reward_num_bins=reward_num_bins,
            rw_route=rw_route,
            rw_route_loss_weights=rw_route_loss_weights,
            rw_route_experts=rw_route_experts,
            z_loss_weight=z_loss_weight,
        )

        estimator_in_channels = in_channels + condition_channels
        self.estimator = Generator(
            in_channels=estimator_in_channels,
            out_channels=out_channel,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            reward_num_bins=reward_num_bins,
            rw_route=rw_route,
            rw_route_kappa=rw_route_kappa,
            rw_route_sampling=rw_route_sampling,
            rw_route_experts=self.reward_experts,
            residual_beta=residual_beta,
            **generator_params,
        )


class CFMForcingGenerator(BASECFM):
    """CFM with full-sequence or bounded-window, prefix-conditioned generation.

    Streaming freezes emitted context at t=1 and denoises the entire current
    chunk and lookahead. Training uses independent, randomly sized chunks with
    bidirectional attention inside each chunk. Lookahead is revised
    in subsequent windows; waveform consumers buffer finalized mel separately. All
    frames within a window can attend to each other; there is no KV cache.
    """

    _VALID_MODES = {"parallel", "streaming"}
    _VALID_TRAIN_SCHEDULES = {"parallel", "streaming", "mixed"}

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
        sample_rate=24000,
        hop_length=256,
        reward_num_bins=0,
        rw_route=False,
        rw_route_kappa=4.0,
        rw_route_loss_weights=None,
        rw_route_sampling=None,
        rw_route_experts=None,
        residual_beta=None,
        z_loss_weight=0.1,
    ):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            speaker_dropout=speaker_dropout,
            style_dropout=style_dropout,
            reward_num_bins=reward_num_bins,
            rw_route=rw_route,
            rw_route_loss_weights=rw_route_loss_weights,
            rw_route_experts=rw_route_experts,
            z_loss_weight=z_loss_weight,
        )
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        if sample_rate <= 0 or hop_length <= 0:
            raise ValueError("sample_rate and hop_length must be positive.")
        self.inference_mode = getattr(cfm_params, "inference_mode", "parallel")
        self.train_schedule = getattr(cfm_params, "train_schedule", "streaming")
        # Migrate serialized checkpoint settings, but expose only the new mode.
        if self.inference_mode == "causal" or self.train_schedule == "causal":
            log.warning("Migrating causal checkpoint settings to streaming; fine-tune with streaming windows.")
        self.inference_mode = "streaming" if self.inference_mode == "causal" else self.inference_mode
        self.train_schedule = "streaming" if self.train_schedule == "causal" else self.train_schedule
        self.streaming_training_probability = float(
            getattr(
                cfm_params, "streaming_training_probability", getattr(cfm_params, "causal_training_probability", 0.5)
            )
        )
        if self.inference_mode not in self._VALID_MODES:
            raise ValueError(f"Unknown CFM-Forcing inference mode: {self.inference_mode}.")
        if self.train_schedule not in self._VALID_TRAIN_SCHEDULES:
            raise ValueError(f"Unknown CFM-Forcing training schedule: {self.train_schedule}.")
        if not 0.0 <= self.streaming_training_probability <= 1.0:
            raise ValueError("streaming_training_probability must be in [0, 1].")
        window_sizes = getattr(cfm_params, "streaming_training_window_sizes", None)
        self.streaming_training_window_sizes = ()
        if window_sizes is not None:
            message = "streaming_training_window_sizes must be a non-empty list of positive integers."
            try:
                self.streaming_training_window_sizes = tuple(window_sizes)
            except TypeError as exc:
                raise ValueError(message) from exc
            if not self.streaming_training_window_sizes or any(
                not isinstance(size, int) or isinstance(size, bool) or size <= 0
                for size in self.streaming_training_window_sizes
            ):
                raise ValueError(message)
        self.configure_streaming(
            chunk_duration=getattr(cfm_params, "streaming_chunk_duration", 0.64),
            context_duration=getattr(cfm_params, "streaming_context_duration", 0.32),
            lookahead_duration=getattr(cfm_params, "streaming_lookahead_duration", 0.32),
        )

        generator_kwargs = dict(generator_params)
        generator_kwargs["local_time_conditioning"] = True
        self.estimator = Generator(
            in_channels=in_channels + condition_channels,
            out_channels=out_channel,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            reward_num_bins=reward_num_bins,
            rw_route=rw_route,
            rw_route_kappa=rw_route_kappa,
            rw_route_sampling=rw_route_sampling,
            rw_route_experts=self.reward_experts,
            residual_beta=residual_beta,
            **generator_kwargs,
        )

    def configure_streaming(self, chunk_duration=None, context_duration=None, lookahead_duration=None):
        """Set window durations in seconds, rounded to the nearest mel frame."""
        durations = {
            "chunk": chunk_duration,
            "context": context_duration,
            "lookahead": lookahead_duration,
        }
        frames = {}
        for name, duration in durations.items():
            if duration is None:
                duration = getattr(self, f"streaming_{name}_duration")
            duration = float(duration)
            if not math.isfinite(duration) or duration < 0 or (name == "chunk" and duration == 0):
                raise ValueError(
                    f"streaming_{name}_duration must be finite and {'positive' if name == 'chunk' else 'non-negative'}."
                )
            durations[name] = duration
            frames[name] = max(1 if duration > 0 else 0, round(duration * self.sample_rate / self.hop_length))
        if durations["context"] > durations["chunk"]:
            raise ValueError("streaming_context_duration must not exceed streaming_chunk_duration.")
        for name in durations:
            setattr(self, f"streaming_{name}_duration", durations[name])
            setattr(self, f"streaming_{name}_size", frames[name])

    def _sample_training_schedule(self, batch_size, length, device, dtype):
        streaming = self.train_schedule == "streaming" or (
            self.train_schedule == "mixed" and bool(torch.rand((), device=device) < self.streaming_training_probability)
        )
        # All frames of an utterance share one flow time.
        times = torch.rand((batch_size, 1), device=device, dtype=dtype).expand(batch_size, length).clone()
        return times, streaming

    def _parallel_schedule(self, batch_size, length, n_timesteps, device, dtype):
        for step in range(1, n_timesteps + 1):
            yield torch.full((batch_size, length), step / n_timesteps, device=device, dtype=dtype)

    def _resolve_generation_mode(self, generation_mode):
        mode = generation_mode or self.inference_mode
        if mode not in self._VALID_MODES:
            raise ValueError(f"generation_mode must be one of {sorted(self._VALID_MODES)}, got {mode!r}.")
        return mode

    def _validate_generation(self, cond, mask, n_timesteps, spk_vectors, style_vectors):
        if n_timesteps <= 0:
            raise ValueError(f"n_timesteps must be positive, got {n_timesteps}.")
        self._validate_condition(cond, mask)
        if cond.shape[-1] == 0:
            raise ValueError("Generation requires at least one condition frame.")
        self._validate_speaker_vectors(spk_vectors, cond.shape[0])
        self._validate_style_vectors(style_vectors, cond.shape[0])

    @torch.inference_mode()
    def _generate_streaming_window(self, prefix, mask, branches, n_timesteps, temperature, **reward_kwargs):
        """Freeze emitted context and denoise the current chunk plus lookahead."""
        batch, _, width = mask.shape
        prefix_length = prefix.shape[-1]
        noise = torch.randn(batch, self.n_feats, width - prefix_length, device=mask.device, dtype=prefix.dtype)
        x = torch.cat((prefix, noise * temperature), dim=-1) * mask
        times = torch.zeros((batch, width), device=x.device, dtype=x.dtype)
        times[:, :prefix_length] = 1
        schedule = (
            self.step_size_scheduler(n_timesteps, device=x.device, dtype=x.dtype)
            if self.step_size_scheduler is not None
            else None
        )
        for step in range(n_timesteps):
            times[:, prefix_length:] = step / n_timesteps if schedule is None else schedule[0][step]
            velocity = self._guided_velocity(x, mask, times, branches, **reward_kwargs)
            # Slice the update instead of multiplying a prefix velocity by zero:
            # Committed frames never change, even if their velocity is nonfinite.
            if schedule is None:
                x[:, :, prefix_length:] += velocity[:, :, prefix_length:] / n_timesteps
            else:
                x[:, :, prefix_length:] += schedule[1][step] * velocity[:, :, prefix_length:]
            x[:, :, prefix_length:] *= mask[:, :, prefix_length:]
        return x

    def stream(
        self, cond, mask, n_timesteps, temperature=1.0, spk_vectors=None, style_vectors=None, guidance=None,
        reward_bins=None, negative_reward_bins=None, reward_guidance_scale=0.0, rw_route_sampling=None,
    ):
        """Yield normalized mel chunks, retaining only emitted acoustic context.

        The first window has no prefix. Lookahead is clipped at the utterance end,
        and the final yielded chunk may be shorter. This does not stream text or
        decode waveform audio; callers must supply frame-aligned conditioning.
        """
        for window in self.stream_windows(
            cond, mask, n_timesteps, temperature, spk_vectors, style_vectors, guidance,
            reward_bins, negative_reward_bins, reward_guidance_scale, rw_route_sampling,
        ):
            # Yield independently owned output rather than a view of the full window.
            yield window.output.clone()

    def stream_windows(
        self, cond, mask, n_timesteps, temperature=1.0, spk_vectors=None, style_vectors=None, guidance=None,
        reward_bins=None, negative_reward_bins=None, reward_guidance_scale=0.0, rw_route_sampling=None,
    ):
        """Yield bounded windows with frozen past and revisable lookahead."""
        self._validate_generation(cond, mask, n_timesteps, spk_vectors, style_vectors)
        with torch.inference_mode():
            branches = self._prepare_branches(cond, spk_vectors, style_vectors, guidance)
            reward_kwargs = self._prepare_inference_kwargs(
                cond, reward_bins, negative_reward_bins, reward_guidance_scale, rw_route_sampling
            )
        prefix = cond.new_empty(cond.shape[0], self.n_feats, 0)
        context_length = 0
        length = cond.shape[-1]
        for start in range(0, length, self.streaming_chunk_size):
            synchronize_device(cond.device)
            started = time.perf_counter()
            end = min(start + self.streaming_chunk_size, length)
            left = start - context_length
            right = min(end + self.streaming_lookahead_size, length)
            window_branches = [(c, b[:, :, left:right], spk, style) for c, b, spk, style in branches]
            mel = self._generate_streaming_window(
                prefix, mask[:, :, left:right], window_branches, n_timesteps, temperature, **reward_kwargs
            )
            window = StreamingMelWindow(mel, start, context_length, end - start)
            next_context_length = min(self.streaming_context_size, end - start)
            # Keep only emitted context. Future predictions must remain revisable.
            prefix = mel[
                :, :, context_length + end - start - next_context_length : context_length + end - start
            ].clone()
            context_length = next_context_length
            synchronize_device(cond.device)
            window.cgl_ms = (time.perf_counter() - started) * 1000
            yield window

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
        chunk_latencies_ms=None,
        window_end_times=None,
        reward_bins=None,
        negative_reward_bins=None,
        reward_guidance_scale=0.0,
        rw_route_sampling=None,
    ):
        """Return the full mel, collecting chunks when streaming is requested.

        ``window_end_times`` receives a ``time.perf_counter()`` stamp as each
        streaming window completes (device-synchronized), for time-to-first-chunk.
        """
        self._validate_generation(cond, mask, n_timesteps, spk_vectors, style_vectors)
        mode = self._resolve_generation_mode(generation_mode)
        reward_kwargs = self._prepare_inference_kwargs(
            cond, reward_bins, negative_reward_bins, reward_guidance_scale, rw_route_sampling
        )
        if mode == "streaming":
            chunks = []
            for window in self.stream_windows(
                cond, mask, n_timesteps, temperature, spk_vectors, style_vectors, guidance, **reward_kwargs
            ):
                chunks.append(window.output.clone())
                if chunk_latencies_ms is not None:
                    chunk_latencies_ms.append(window.cgl_ms)
                if window_end_times is not None:
                    window_end_times.append(time.perf_counter())
            return torch.cat(chunks, dim=-1)

        batch_size, length = cond.shape[0], cond.shape[-1]
        x = torch.randn(batch_size, self.n_feats, length, device=cond.device, dtype=cond.dtype) * temperature
        current_time = torch.zeros((batch_size, length), device=cond.device, dtype=cond.dtype)
        branches = self._prepare_branches(cond, spk_vectors, style_vectors, guidance)
        if self.step_size_scheduler is not None:
            t_span, step_sizes = self.step_size_scheduler(n_timesteps, device=cond.device, dtype=cond.dtype)
            for t, dt in zip(t_span[:-1], step_sizes):
                current_time = t.to(dtype=cond.dtype).expand(batch_size, length)
                velocity = self._guided_velocity(x, mask, current_time, branches, **reward_kwargs)
                x = x + dt * velocity
            return x * mask

        for target_time in self._parallel_schedule(batch_size, length, n_timesteps, cond.device, cond.dtype):
            velocity = self._guided_velocity(x, mask, current_time, branches, **reward_kwargs)
            x = x + (target_time - current_time).unsqueeze(1) * velocity
            current_time = target_time
        return x * mask

    def compute_loss(
        self,
        x1,
        mask,
        cond,
        spk_vectors=None,
        style_vectors=None,
        drop_speaker=None,
        drop_style=None,
        sample_weights=None,
        reward_bins=None,
    ):
        """Train every valid frame, isolating randomly sized chunks in streaming batches."""
        self._validate_condition(cond, mask)
        self._validate_speaker_vectors(spk_vectors, x1.shape[0])
        self._validate_style_vectors(style_vectors, x1.shape[0])
        reward_kwargs = self._training_reward_kwargs(reward_bins, sample_weights, x1)
        spk_vectors, style_vectors = self.condition_dropout(spk_vectors, style_vectors, drop_speaker, drop_style)
        if x1.shape[0] != cond.shape[0] or x1.shape[-1] != cond.shape[-1]:
            raise ValueError(
                "Target mel and condition must have the same batch size and frame length: "
                f"got mel={tuple(x1.shape)} and cond={tuple(cond.shape)}."
            )
        batch_size, length = x1.shape[0], x1.shape[-1]
        times, streaming = self._sample_training_schedule(batch_size, length, x1.device, x1.dtype)
        estimator_kwargs = dict(reward_kwargs)
        if streaming:
            if not self.streaming_training_window_sizes:
                raise ValueError("Streaming training requires model.cfm.streaming_training_window_sizes in the config.")
            index = torch.randint(len(self.streaming_training_window_sizes), (), device=x1.device).item()
            estimator_kwargs["window_size"] = self.streaming_training_window_sizes[index]
        noise = torch.randn_like(x1)
        xt = (times.unsqueeze(1) * x1 + (1.0 - times.unsqueeze(1)) * noise) * mask
        velocity = self.estimator(
            xt,
            mask,
            times,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
            cond=cond,
            **estimator_kwargs,
        )
        target = x1 - noise
        loss = self._flow_matching_loss(velocity, target, mask, sample_weights, flow_time=times[:, 0])
        return loss, xt

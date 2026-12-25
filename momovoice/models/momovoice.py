"""MoMoVoice model."""

import datetime as dt
import math
import random
import time
from pathlib import Path

import torch

import momovoice.utils.monotonic_align as monotonic_align  # pylint: disable=consider-using-from-import
from momovoice import utils
from momovoice.models.baselightningmodule import BaseLightningClass
from momovoice.models.components.conditioning import (
    GUIDANCE_BRANCH_DROPS,
    ConditionBranch,
    guidance_coefficients,
    sample_condition_dropout,
)
from momovoice.models.components.expert_objectives import ExpertObjectives
from momovoice.models.components.flow_matching import CFMForcingGenerator, FlowMatchingGenerator
from momovoice.models.components.quality_weighting import QualityWeighting
from momovoice.models.components.reward_conditioning import RewardConditioning
from momovoice.models.components.reward_experts import RewardExperts
from momovoice.models.components.text_frontend import TextFrontend
from momovoice.utils.generation_metrics import synchronize_device
from momovoice.utils.model import (
    duration_loss,
    generate_path,
    sequence_mask,
)

log = utils.get_pylogger(__name__)


class MoMoVoice(BaseLightningClass):
    def __init__(
        self,
        n_vocab,
        spk_emb_dim,
        style_emb_dim,
        n_feats,
        frontend,
        generator,
        cfm,
        vocoder,
        sample_rate,
        out_size,
        generator_type="dit",
        optimizer=None,
        scheduler=None,
        generator_pretrained_checkpoint=None,
        generator_pretrained_strict=True,
        vocoder_checkpoint=None,
        vocoder_config=None,
        validation_generation_samples=2,
        validation_generation_steps=10,
        dur_loss_weight=1.0,
        align_loss_weight=1.0,
        diff_loss_weight=1.0,
        alignment_bootstrap_steps=0,
        blank_token_id=0,
        spk_drop_prob=0.0,
        style_drop_prob=0.0,
        joint_drop_prob=0.0,
        hop_length=256,
        quality_weighting=None,
        reward_conditioning=None,
        rw_route=None,
        expert_objectives=None,
    ):
        super().__init__()

        self.save_hyperparameters(
            logger=False,
            ignore=["generator_pretrained_checkpoint", "generator_pretrained_strict"],
        )

        self.vocoder = vocoder
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_vocab = n_vocab
        self.spk_emb_dim = spk_emb_dim
        self.style_emb_dim = style_emb_dim
        self.n_feats = n_feats
        self.out_size = out_size
        self.generator_pretrained_checkpoint = generator_pretrained_checkpoint
        self.generator_pretrained_strict = generator_pretrained_strict
        self.vocoder_checkpoint = vocoder_checkpoint
        self.vocoder_config = vocoder_config
        self.validation_generation_samples = validation_generation_samples
        self.validation_generation_steps = validation_generation_steps
        self.dur_loss_weight = dur_loss_weight
        self.align_loss_weight = align_loss_weight
        self.diff_loss_weight = diff_loss_weight
        self.alignment_bootstrap_steps = alignment_bootstrap_steps
        self.blank_token_id = blank_token_id
        self.spk_drop_prob = spk_drop_prob
        self.style_drop_prob = style_drop_prob
        self.joint_drop_prob = joint_drop_prob
        self.quality_weighting = None
        self.reward_conditioning = None
        self.reward_metrics = {}
        for name, options in (
            ("rw_route", rw_route),
            ("quality_weighting", quality_weighting),
            ("reward_conditioning", reward_conditioning),
            ("expert_objectives", expert_objectives),
        ):
            if options is not None and not isinstance(options.get("enabled", False), bool):
                raise ValueError(f"{name}.enabled must be a boolean.")
        route_options = {} if rw_route is None else dict(rw_route)
        unknown_route_options = set(route_options) - {"enabled", "experts", "kappa", "strategy", "head", "gamma", "tau"}
        if unknown_route_options:
            raise ValueError(f"Unknown rw_route options: {', '.join(sorted(unknown_route_options))}.")
        self.rw_route_enabled = route_options.get("enabled", False)
        self.reward_experts = RewardExperts.from_options(route_options.get("experts")) if self.rw_route_enabled else None
        if self.rw_route_enabled and (
            quality_weighting is None
            or not quality_weighting.get("enabled", False)
            or quality_weighting.get("method", "pawm") != "eawm"
        ):
            raise ValueError("RW-Route requires quality_weighting.enabled=true and method=eawm.")
        if reward_conditioning is not None and reward_conditioning.get("enabled", False):
            if quality_weighting is not None and quality_weighting.get("enabled", False):
                raise ValueError("MIRO reward conditioning and quality loss weighting are mutually exclusive.")
            self.reward_conditioning = RewardConditioning(
                num_bins=reward_conditioning.get("num_bins", 64),
                bin_edges=reward_conditioning.get("bin_edges"),
            )
            self.reward_calibration_max_samples = reward_conditioning.get("calibration_max_samples", 100000)
            self.reward_calibration_seed = reward_conditioning.get("calibration_seed", 0)
            self.reward_guidance_scale = reward_conditioning.get("guidance_scale", 1.0)
            if not math.isfinite(self.reward_guidance_scale) or self.reward_guidance_scale < 0:
                raise ValueError("reward_conditioning.guidance_scale must be finite and non-negative.")
            bins = self.reward_conditioning.num_bins
            positive_bins = reward_conditioning.get("positive_bins")
            negative_bins = reward_conditioning.get("negative_bins")
            self.reward_positive_bins = self.reward_conditioning.validate_bins(
                [bins - 1, bins - 1] if positive_bins is None else positive_bins, 1, torch.device("cpu")
            )[0].tolist()
            self.reward_negative_bins = self.reward_conditioning.validate_bins(
                [0, 0] if negative_bins is None else negative_bins, 1, torch.device("cpu")
            )[0].tolist()
        if quality_weighting is not None and quality_weighting.get("enabled", False):
            self.quality_weighting = QualityWeighting(
                **{name: value for name, value in quality_weighting.items() if name != "enabled"},
                separate_rewards=self.rw_route_enabled,
                reward_experts=self.reward_experts,
            )

        if vocoder != "vocos":
            raise ValueError("MoMoVoice supports only the Vocos vocoder.")

        if generator_type != "dit":
            raise ValueError("Only the DiT generator is supported.")

        if self.spk_emb_dim < 0:
            raise ValueError(f"spk_emb_dim must be non-negative, got {self.spk_emb_dim}.")
        if self.style_emb_dim < 0:
            raise ValueError(f"style_emb_dim must be non-negative, got {self.style_emb_dim}.")
        if self.validation_generation_samples < 0:
            raise ValueError(
                "validation_generation_samples must be non-negative, got "
                f"{self.validation_generation_samples}."
            )
        if self.validation_generation_steps <= 0:
            raise ValueError(
                "validation_generation_steps must be positive, got "
                f"{self.validation_generation_steps}."
            )

        if not 0.0 <= self.dur_loss_weight <= 1.0:
            raise ValueError(
                f"dur_loss_weight must be in [0, 1], got {self.dur_loss_weight}."
            )
        if not 0.0 <= self.align_loss_weight <= 1.0:
            raise ValueError(
                f"align_loss_weight must be in [0, 1], got {self.align_loss_weight}."
            )
        if not 0.0 <= self.diff_loss_weight <= 1.0:
            raise ValueError(
                f"diff_loss_weight must be in [0, 1], got {self.diff_loss_weight}."
            )
        if self.alignment_bootstrap_steps < 0:
            raise ValueError(
                "alignment_bootstrap_steps must be non-negative, got "
                f"{self.alignment_bootstrap_steps}."
            )

        for name, probability, dimension in (
            ("spk_drop_prob", self.spk_drop_prob, self.spk_emb_dim),
            ("style_drop_prob", self.style_drop_prob, self.style_emb_dim),
            ("joint_drop_prob", self.joint_drop_prob, self.spk_emb_dim + self.style_emb_dim),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {probability}.")
            if probability > 0.0 and dimension == 0:
                raise ValueError(f"{name} is set, but this model has no condition for it to drop.")

        # Null vectors are only built for a condition this run actually drops, so a
        # model trained without guidance carries no extra weights and its checkpoints
        # keep loading unchanged. Turning guidance on later adds parameters, which is
        # what ``load_pretrained_weights`` warm-starts.
        speaker_dropout = max(self.spk_drop_prob, self.joint_drop_prob) > 0.0 and self.spk_emb_dim > 0
        style_dropout = max(self.style_drop_prob, self.joint_drop_prob) > 0.0 and self.style_emb_dim > 0

        self.frontend = TextFrontend(
            frontend.frontend_params,
            frontend.duration_predictor_params,
            n_vocab,
            spk_emb_dim,
            style_emb_dim,
            speaker_dropout=speaker_dropout,
            style_dropout=style_dropout,
        )

        generator_mode = getattr(cfm, "mode", "cfm")
        generator_class = {
            "cfm": FlowMatchingGenerator,
            "cfm_forcing": CFMForcingGenerator,
        }.get(generator_mode)
        if generator_class is None:
            raise ValueError("cfm.mode must be either 'cfm' or 'cfm_forcing', got " f"{generator_mode!r}.")

        self.generator = generator_class(
            in_channels=frontend.frontend_params.n_feats,
            out_channel=frontend.frontend_params.n_feats,
            condition_channels=self.frontend.output_channels,
            cfm_params=cfm,
            generator_params=generator,
            **({"sample_rate": sample_rate, "hop_length": hop_length} if generator_mode == "cfm_forcing" else {}),
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
            speaker_dropout=speaker_dropout,
            style_dropout=style_dropout,
            reward_num_bins=self.reward_conditioning.num_bins if self.reward_conditioning is not None else 0,
            rw_route=self.rw_route_enabled,
            rw_route_kappa=route_options.get("kappa", 4.0),
            rw_route_sampling={
                key: value for key, value in route_options.items() if key not in ("enabled", "experts", "kappa")
            },
            rw_route_experts=self.reward_experts,
            rw_route_loss_weights=(
                tuple(getattr(self.quality_weighting, f"{name}_weight") for name in self.reward_experts.names)
                if self.rw_route_enabled else (1.0, 1.0)
            ),
        )

        self.expert_objectives = None
        if expert_objectives is not None and expert_objectives.get("enabled", False):
            self.expert_objectives = ExpertObjectives(
                self.reward_experts,
                recognizer_config=dict(
                    n_feats=n_feats, n_vocab=n_vocab, sample_rate=sample_rate,
                    hop_length=hop_length, blank_token_id=blank_token_id,
                ),
                **{key: value for key, value in expert_objectives.items() if key != "enabled"},
            )
            if self.expert_objectives.ctc_weight and out_size is not None:
                raise ValueError("Phoneme CTC requires complete utterances. Set model.out_size=null.")

    def _ensure_reward_calibration(self):
        """Fit fixed empirical reward quantiles from training metadata, never a minibatch.

        Persistent buffers preserve bin semantics on resume and inference.
        Calibration is never estimated from a training or validation minibatch.
        """
        if self.reward_conditioning is None or bool(self.reward_conditioning.calibrated):
            return
        trainer = self._trainer
        datamodule = getattr(trainer, "datamodule", None)
        trainset = getattr(datamodule, "trainset", None)
        metadata = getattr(trainset, "metadata", None)
        if metadata is None:
            raise RuntimeError(
                "MIRO needs fixed reward calibration from training metadata. Attach a TextMelDataModule, "
                "provide reward_conditioning.bin_edges, or call model.reward_conditioning.fit(wer, mos)."
            )
        self.reward_conditioning.fit_metadata(
            metadata, max_samples=self.reward_calibration_max_samples, seed=self.reward_calibration_seed
        )
        log.info(
            "Calibrated %d MIRO quantile bins from training metadata; boundaries will be saved in the checkpoint.",
            self.reward_conditioning.num_bins,
        )

    def on_fit_start(self):
        if self.expert_objectives is not None:
            self.expert_objectives.prepare_recognizer(self.device)
        # FSDP/DeepSpeed may restore module buffers after this hook. Wait until
        # validation/train start in those strategies rather than fitting before
        # the checkpoint's calibrated boundaries have been restored.
        strategy = getattr(self._trainer, "strategy", None)
        if getattr(strategy, "restore_checkpoint_after_setup", False):
            return
        self._ensure_reward_calibration()

    def on_train_start(self):
        super().on_train_start()
        self._ensure_reward_calibration()

    def on_validation_start(self):
        self._ensure_reward_calibration()

    def get_losses(self, batch):
        losses = super().get_losses(batch)
        auxiliary = self.expert_objectives
        if self.training and auxiliary is not None and auxiliary.online_ctc:
            # Keep real-mel CTC independent of sampled flow times and reward weights.
            loss, feasible, _ = auxiliary.recognizer.real_mel_loss(batch)
            losses["recognizer_loss"] = auxiliary.recognizer_weight * loss
            self.generator.last_route_metrics.update(
                real_ctc_loss=loss.detach(), real_ctc_feasible_fraction=feasible,
            )
        return losses

    def validation_step(self, batch, batch_idx):
        total = super().validation_step(batch, batch_idx)
        if self.expert_objectives is not None and self.expert_objectives.online_ctc:
            self.expert_objectives.recognizer.log_validation(batch, self, "val/recognizer")
        return total

    def _prepare_reward_kwargs(self, batch_size, device, reward_bins, negative_reward_bins, reward_guidance_scale):
        if self.reward_conditioning is None:
            if any(value is not None for value in (reward_bins, negative_reward_bins, reward_guidance_scale)):
                raise ValueError("Reward targets and guidance require a MIRO reward-conditioned checkpoint.")
            return {}
        return {
            "reward_bins": self.reward_conditioning.validate_bins(
                self.reward_positive_bins if reward_bins is None else reward_bins, batch_size, device
            ),
            "negative_reward_bins": self.reward_conditioning.validate_bins(
                self.reward_negative_bins if negative_reward_bins is None else negative_reward_bins, batch_size, device
            ),
            "reward_guidance_scale": (
                self.reward_guidance_scale if reward_guidance_scale is None else reward_guidance_scale
            ),
        }

    def load_pretrained_generator(self, checkpoint_path=None, strict=None):
        """Load pretrained generator weights from a MoMoVoice checkpoint."""
        ckpt_path = checkpoint_path or self.generator_pretrained_checkpoint
        if not ckpt_path:
            raise ValueError("No generator checkpoint provided for pretrained generator loading.")

        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Generator checkpoint not found: {ckpt_path}")

        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = state.get("state_dict", state) if isinstance(state, dict) else state

        generator_state = {
            key[len("generator.") :]: value for key, value in state_dict.items() if key.startswith("generator.")
        }
        if not generator_state:
            raise ValueError(
                "No generator.* keys found in checkpoint. "
                "Expected a unified MoMoVoice generator checkpoint."
            )

        load_strict = self.generator_pretrained_strict if strict is None else strict
        self.generator.estimator.prepare_reward_expert_state(generator_state, "estimator.", drop_disabled=True)
        missing, unexpected = self.generator.load_state_dict(generator_state, strict=load_strict)
        if not load_strict:
            if missing:
                log.warning("Missing %d generator keys when loading pretrained weights.", len(missing))
            if unexpected:
                log.warning("Unexpected %d generator keys when loading pretrained weights.", len(unexpected))

        log.info("Loaded pretrained generator weights from %s", ckpt_path)

    def load_pretrained_weights(self, checkpoint_path, strict=False):
        """Warm-start compatible model weights without restoring optimizer state.

        This is intended for architecture migrations that add parameters, such
        as the supervised MAS alignment projection.  Incompatible tensors are
        reported and skipped when ``strict`` is false.
        """
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError(f"Checkpoint {ckpt_path} does not contain a model state dictionary.")

        state_dict = state_dict.copy()
        self.generator.estimator.prepare_reward_expert_state(state_dict, "generator.estimator.", drop_disabled=True)
        target_state = self.state_dict()
        compatible_state = {}
        unexpected_keys = []
        shape_mismatches = []
        for key, value in state_dict.items():
            target_value = target_state.get(key)
            if target_value is None:
                unexpected_keys.append(key)
            elif not torch.is_tensor(value) or value.shape != target_value.shape:
                source_shape = tuple(value.shape) if torch.is_tensor(value) else type(value).__name__
                shape_mismatches.append(f"{key}: checkpoint {source_shape}, model {tuple(target_value.shape)}")
            else:
                compatible_state[key] = value

        # The flag and boundaries form one calibration state. A weights-only
        # warm start with a different bin count must not load calibrated=True
        # while skipping the incompatible boundaries.
        calibration_keys = ("reward_conditioning.bin_edges", "reward_conditioning.calibrated")
        if self.reward_conditioning is not None and not all(key in compatible_state for key in calibration_keys):
            for key in calibration_keys:
                compatible_state.pop(key, None)

        if not compatible_state:
            raise ValueError(f"No compatible model tensors found in pretrained checkpoint: {ckpt_path}")

        missing_keys, ignored_keys = self.load_state_dict(compatible_state, strict=False)
        if strict and (missing_keys or unexpected_keys or shape_mismatches or ignored_keys):
            details = []
            if missing_keys:
                details.append(f"missing={missing_keys}")
            if unexpected_keys:
                details.append(f"unexpected={unexpected_keys}")
            if shape_mismatches:
                details.append(f"shape_mismatches={shape_mismatches}")
            if ignored_keys:
                details.append(f"ignored={ignored_keys}")
            raise RuntimeError("Pretrained checkpoint is not strictly compatible: " + "; ".join(details))

        log.info(
            "Warm-started %d/%d model tensors from %s; missing=%d, unexpected=%d, shape_mismatches=%d.",
            len(compatible_state),
            len(target_state),
            ckpt_path,
            len(missing_keys),
            len(unexpected_keys),
            len(shape_mismatches),
        )

    @staticmethod
    def _expand_phoneme_condition(attn, phoneme_features):
        """Repeat phoneme-level features over their aligned mel frames."""
        if attn.ndim == 4:
            if attn.shape[1] != 1:
                raise ValueError(f"Expected a singleton attention channel, got {tuple(attn.shape)}.")
            attn = attn[:, 0]
        elif attn.ndim != 3:
            raise ValueError(f"Expected attention with 3 or 4 dimensions, got {tuple(attn.shape)}.")
        return torch.matmul(
            attn.transpose(1, 2),
            phoneme_features.transpose(1, 2),
        ).transpose(1, 2)

    @staticmethod
    def _prepare_vectors(vectors, dimension, name, batch_size, device):
        if dimension == 0:
            if vectors is not None:
                raise ValueError(f"This model was configured without {name}-vector conditioning.")
            return None
        if vectors is None:
            raise ValueError(f"{name.capitalize()} vectors are required for this model.")
        if vectors.ndim != 2 or vectors.shape != (batch_size, dimension):
            raise ValueError(
                f"Expected {name} vectors with shape ({batch_size}, {dimension}), got {tuple(vectors.shape)}."
            )
        if not torch.is_floating_point(vectors):
            raise ValueError(f"{name.capitalize()} vectors must use a floating-point dtype.")
        return vectors.to(device=device)

    def _prepare_speaker_vectors(self, spk_vectors, batch_size, device):
        return self._prepare_vectors(spk_vectors, self.spk_emb_dim, "speaker", batch_size, device)

    def _prepare_style_vectors(self, style_vectors, batch_size, device):
        return self._prepare_vectors(style_vectors, self.style_emb_dim, "style", batch_size, device)

    def _get_inference_durations(self, logw, x_mask, length_scale):
        """Return per-phoneme frame counts, the frame mask and the mel lengths."""
        durations = torch.ceil(torch.exp(logw) * x_mask) * length_scale
        mel_lengths = torch.clamp_min(torch.sum(durations, [1, 2]), 1).long()
        mel_max_length = mel_lengths.max()
        mel_mask = sequence_mask(mel_lengths, mel_max_length).unsqueeze(1).to(x_mask.dtype)
        return durations.squeeze(1), mel_mask, mel_lengths

    @staticmethod
    def _alignment_path(durations, x_mask, mel_mask):
        """Materialise the dense monotonic alignment, for callers that plot it."""
        attn_mask = x_mask.unsqueeze(-1) * mel_mask.unsqueeze(2)
        return generate_path(durations, attn_mask.squeeze(1)).unsqueeze(1)

    def _frontend_views(self, x, x_lengths, spk_vectors, style_vectors, drop_speaker, drop_style):
        """Return the phoneme features each half of the training step conditions on.

        Two views are needed once guidance is on, and they differ only for the items
        whose condition was dropped: the alignment, the MAS prior and the duration
        predictor read features built with both conditions, because a guided sample
        never drops those either - it takes its durations and its frame grid from the
        conditional frontend - while the generator reads the dropped ones, which is
        what teaches it the field the guidance extrapolates from.

        They come out of a single call over the batch stacked twice rather than two
        calls. The arithmetic is identical, but the frontend is launch-bound at these
        shapes, so one call of 2N rows costs far less than two of N: on the emilia-20k
        batch of 12 over 220 phonemes, dropping conditions adds 2.5 ms to a 164 ms
        training step this way against 6.0 ms with a second call. Backward retains both
        views either way, so the peak memory is the same.
        """
        if drop_speaker is None:
            phoneme_features, logw, x_mask = self.frontend(x, x_lengths, spk_vectors, style_vectors)
            return phoneme_features, phoneme_features, logw, x_mask

        stack = lambda tensor: None if tensor is None else torch.cat([tensor, tensor])
        kept = torch.zeros_like(drop_speaker)
        features, logw, x_mask = self.frontend(
            stack(x),
            stack(x_lengths),
            stack(spk_vectors),
            stack(style_vectors),
            drop_speaker=torch.cat([kept, drop_speaker]),
            drop_style=torch.cat([kept, drop_style]),
        )
        batch_size = x.shape[0]
        # Both halves share one text, so the mask and the durations of the conditional
        # half describe the whole call.
        return features[:batch_size], features[batch_size:], logw[:batch_size], x_mask[:batch_size]

    @staticmethod
    def _expand_by_durations(durations, phoneme_features, mel_max_length):
        """Repeat each phoneme's features over the frames it was assigned.

        Identical in value to multiplying by the hard monotonic alignment, but
        that dense path allocates text_length x mel_length per item, which for
        long-form input dwarfs the rest of the model and is what makes a single
        long utterance exhaust the GPU.
        """
        expanded = []
        for counts, features in zip(durations.long(), phoneme_features):
            frames = torch.repeat_interleave(features, counts, dim=-1)[..., :mel_max_length]
            padding = mel_max_length - frames.shape[-1]
            if padding > 0:
                frames = torch.nn.functional.pad(frames, (0, padding))
            expanded.append(frames)
        return torch.stack(expanded)

    def _get_mas_alignment(self, phoneme_features, y, attn_mask):
        """Find the monotonic phoneme-to-mel alignment from prenet features."""
        with torch.no_grad():
            const = -0.5 * math.log(2 * math.pi) * self.n_feats
            factor = -0.5 * torch.ones(
                phoneme_features.shape,
                dtype=phoneme_features.dtype,
                device=phoneme_features.device,
            )
            y_square = torch.matmul(factor.transpose(1, 2), y**2)
            y_mu_double = torch.matmul(2.0 * (factor * phoneme_features).transpose(1, 2), y)
            mu_square = torch.sum(factor * (phoneme_features**2), 1).unsqueeze(-1)
            log_prior = y_square - y_mu_double + mu_square + const
            return monotonic_align.maximum_path(log_prior, attn_mask.squeeze(1)).detach()

    def _alignment_bootstrap_active(self):
        if self.alignment_bootstrap_steps == 0:
            return False
        trainer = getattr(self, "_trainer", None)
        global_step = 0 if trainer is None else trainer.global_step
        return global_step < self.alignment_bootstrap_steps

    def _get_bootstrap_alignment(self, x, phoneme_features, x_mask, y, y_lengths):
        """Build a non-degenerate initial path while the acoustic prior learns.

        Every valid token receives one frame. Remaining frames are shared across
        non-blank tokens, preventing inserted blanks from absorbing an utterance
        before MAS has a trained acoustic prior. Samples with fewer mel frames
        than tokens cannot satisfy that constraint and retain their normal MAS
        path instead.
        """
        mel_mask = sequence_mask(y_lengths, y.shape[-1]).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * mel_mask.unsqueeze(2)
        valid_tokens = x_mask.squeeze(1).bool()
        token_counts = valid_tokens.sum(dim=1)
        use_bootstrap = y_lengths >= token_counts

        durations = torch.zeros_like(x, dtype=torch.long)
        durations[use_bootstrap] = valid_tokens[use_bootstrap].long()
        for batch_index in torch.nonzero(use_bootstrap, as_tuple=False).flatten().tolist():
            remaining_frames = (y_lengths[batch_index] - token_counts[batch_index]).item()
            if remaining_frames == 0:
                continue

            nonblank_indices = torch.nonzero(
                valid_tokens[batch_index] & x[batch_index].ne(self.blank_token_id),
                as_tuple=False,
            ).flatten()
            target_indices = nonblank_indices
            if target_indices.numel() == 0:
                target_indices = torch.nonzero(valid_tokens[batch_index], as_tuple=False).flatten()

            base_duration, remainder = divmod(remaining_frames, target_indices.numel())
            durations[batch_index, target_indices] += base_duration
            if remainder:
                durations[batch_index, target_indices[:remainder]] += 1

        bootstrap_attn = generate_path(durations, attn_mask.squeeze(1))
        if torch.all(use_bootstrap):
            return bootstrap_attn, mel_mask

        if not getattr(self, "_bootstrap_short_mel_warning_emitted", False):
            log.warning(
                "Bootstrap alignment falls back to MAS for %d/%d samples with fewer mel frames than tokens.",
                (~use_bootstrap).sum().item(),
                x.shape[0],
            )
            self._bootstrap_short_mel_warning_emitted = True

        mas_attn = self._get_mas_alignment(phoneme_features, y, attn_mask)
        use_bootstrap = use_bootstrap.view(-1, 1, 1)
        return torch.where(use_bootstrap, bootstrap_attn, mas_attn), mel_mask

    def _get_training_alignment(self, x, phoneme_features, x_mask, y, y_lengths, durations):
        """Build the training alignment from precomputed durations or MAS."""
        mel_mask = sequence_mask(y_lengths, y.shape[-1]).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * mel_mask.unsqueeze(2)
        if durations is None:
            if self._alignment_bootstrap_active():
                return self._get_bootstrap_alignment(x, phoneme_features, x_mask, y, y_lengths)
            return self._get_mas_alignment(phoneme_features, y, attn_mask), mel_mask

        if durations.ndim == 3 and durations.shape[1] == 1:
            durations = durations[:, 0]
        if durations.ndim != 2 or durations.shape != (x_mask.shape[0], x_mask.shape[-1]):
            raise ValueError(
                "Expected durations with shape "
                f"({x_mask.shape[0]}, {x_mask.shape[-1]}), got {tuple(durations.shape)}."
            )
        durations = durations.to(device=x_mask.device)
        if torch.any(durations < 0):
            raise ValueError("Precomputed durations must be non-negative.")
        if not torch.equal(durations.sum(dim=1).to(y_lengths), y_lengths):
            raise ValueError("Precomputed durations must sum to each mel-spectrogram length.")

        attn = generate_path(durations.long(), attn_mask.squeeze(1))
        return attn, mel_mask

    def _crop_training_segment(self, y, y_lengths, y_mask, attn, out_size):
        if out_size is None:
            return y, y_mask, attn

        max_offset = (y_lengths - out_size).clamp(0)
        offset_ranges = list(zip([0] * max_offset.shape[0], max_offset.cpu().numpy()))
        out_offset = torch.LongTensor(
            [torch.tensor(random.choice(range(start, end)) if end > start else 0) for start, end in offset_ranges]
        ).to(y_lengths)
        attn_cut = torch.zeros(attn.shape[0], attn.shape[1], out_size, dtype=attn.dtype, device=attn.device)
        y_cut = torch.zeros(y.shape[0], self.n_feats, out_size, dtype=y.dtype, device=y.device)

        y_cut_lengths = []
        for i, (y_, out_offset_) in enumerate(zip(y, out_offset)):
            y_cut_length = out_size + (y_lengths[i] - out_size).clamp(None, 0)
            y_cut_lengths.append(y_cut_length)
            cut_lower, cut_upper = out_offset_, out_offset_ + y_cut_length
            y_cut[i, :, :y_cut_length] = y_[:, cut_lower:cut_upper]
            attn_cut[i, :, :y_cut_length] = attn[i, :, cut_lower:cut_upper]

        y_cut_lengths = torch.LongTensor(y_cut_lengths)
        y_cut_mask = sequence_mask(y_cut_lengths).unsqueeze(1).to(y_mask)
        return y_cut, y_cut_mask, attn_cut

    def _guidance_branches(
        self,
        x,
        x_lengths,
        spk_vectors,
        style_vectors,
        phoneme_features,
        durations,
        mel_max_length,
        spk_guidance_scale,
        style_guidance_scale,
    ):
        """Build the branches a guided step combines, or None when nothing is guided.

        A branch that drops a condition needs its own frame-aligned condition, because
        the frontend mixes both conditions into the phoneme features: reusing the
        conditional ones would leave the speaker in the branch that is supposed to be
        without it, and the guidance would only ever amplify what the generator's own
        conditioning path adds on top. The durations stay the conditional ones, so
        every branch runs on one frame grid - guidance shapes the acoustics, never the
        length, which is decided before the first schedule step.
        """
        coefficients = guidance_coefficients(spk_guidance_scale, style_guidance_scale)
        if coefficients == (0.0, 0.0, 1.0):
            return None
        for name, scale, dimension in (
            ("spk_guidance_scale", spk_guidance_scale, self.spk_emb_dim),
            ("style_guidance_scale", style_guidance_scale, self.style_emb_dim),
        ):
            if scale != 1.0 and dimension == 0:
                raise ValueError(f"{name} is set, but this model has no condition for it to guide.")

        branches = []
        for coefficient, (drop_speaker, drop_style) in zip(coefficients, GUIDANCE_BRANCH_DROPS):
            if coefficient == 0.0:
                continue
            if drop_speaker or drop_style:
                features, _, _ = self.frontend(
                    x,
                    x_lengths,
                    spk_vectors,
                    style_vectors,
                    drop_speaker=drop_speaker,
                    drop_style=drop_style,
                )
            else:
                features = phoneme_features
            branches.append(
                ConditionBranch(
                    coefficient,
                    self._expand_by_durations(durations, features, mel_max_length),
                    drop_speaker,
                    drop_style,
                )
            )
        return branches

    @torch.inference_mode()
    def _prepare_synthesis(
        self, x, x_lengths, spk_vectors, style_vectors, length_scale, spk_guidance_scale, style_guidance_scale
    ):
        spk_vectors = self._prepare_speaker_vectors(spk_vectors, x.shape[0], x.device)
        style_vectors = self._prepare_style_vectors(style_vectors, x.shape[0], x.device)
        features, logw, x_mask = self.frontend(x, x_lengths, spk_vectors, style_vectors)
        durations, mask, lengths = self._get_inference_durations(logw, x_mask, length_scale)
        length = int(lengths.max())
        cond = self._expand_by_durations(durations, features, length)
        guidance = self._guidance_branches(
            x, x_lengths, spk_vectors, style_vectors, features, durations, length,
            spk_guidance_scale, style_guidance_scale,
        )
        return cond, mask, lengths, durations, x_mask, spk_vectors, style_vectors, guidance

    def synthesise_stream(
        self, x, x_lengths, n_timesteps, temperature=1.0, spk_vectors=None,
        length_scale=1.0, style_vectors=None, spk_guidance_scale=1.0, style_guidance_scale=1.0,
        reward_bins=None, negative_reward_bins=None, reward_guidance_scale=None, rw_route_sampling=None,
    ):
        """Yield acoustic windows and emitted mel chunks, without waveform decoding.

        The frontend consumes the complete text before the first chunk. Each item
        includes the full context/output/lookahead window and utterance lengths.
        Lookahead remains provisional; waveform consumers buffer finalized output
        mel independently to keep neighboring vocoder predictions consistent.
        No inference-mode context remains active while control is yielded to callers.
        """
        if not isinstance(self.generator, CFMForcingGenerator):
            raise ValueError("Streaming synthesis requires a CFM-Forcing generator.")
        prepared = self._prepare_synthesis(
            x, x_lengths, spk_vectors, style_vectors, length_scale, spk_guidance_scale, style_guidance_scale
        )
        cond, mask, lengths, _, _, spk_vectors, style_vectors, guidance = prepared
        reward_kwargs = self._prepare_reward_kwargs(
            x.shape[0], x.device, reward_bins, negative_reward_bins, reward_guidance_scale
        )
        if rw_route_sampling is not None:
            reward_kwargs["rw_route_sampling"] = rw_route_sampling
        for window in self.generator.stream_windows(
            cond, mask, n_timesteps, temperature, spk_vectors, style_vectors, guidance, **reward_kwargs
        ):
            yield {
                "window": window,
                "utterance_lengths": lengths,
                "mel": window.output.clone(),
                "mel_lengths": (lengths - window.start).clamp(min=0, max=window.output_length),
                "sample_offset": window.start * self.hop_length,
                "sample_rate": self.sample_rate,
                "hop_length": self.hop_length,
                "cgl_ms": window.cgl_ms,
            }

    @torch.inference_mode()
    def synthesise(
        self, 
        x, 
        x_lengths, 
        n_timesteps, 
        temperature=1.0, 
        spk_vectors=None,
        length_scale=1.0,
        style_vectors=None,
        generation_mode=None,
        return_alignment=True,
        spk_guidance_scale=1.0,
        style_guidance_scale=1.0,
        reward_bins=None,
        negative_reward_bins=None,
        reward_guidance_scale=None,
        rw_route_sampling=None,
    ):
        """
        Generates mel-spectrogram from text. Returns:
            1. frame-aligned prenet phoneme condition
            2. generator outputs
            3. generated alignment

        Args:
            x (torch.Tensor): batch of texts, converted to a tensor with phoneme embedding ids.
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): lengths of texts in batch.
                shape: (batch_size,)
            n_timesteps (int): number of steps to use for reverse diffusion in generator.
            temperature (float, optional): controls variance of terminal distribution.
            spk_vectors (torch.Tensor, optional): speaker vectors.
                shape: (batch_size, spk_emb_dim)
            style_vectors (torch.Tensor, optional): style vectors.
                shape: (batch_size, style_emb_dim)
            length_scale (float, optional): controls speech pace.
                Increase value to slow down generated speech and vice versa.
            generation_mode (str, optional): ``parallel`` uses the full mel
                sequence at each schedule step. ``streaming`` uses sliding windows
                with frozen left context and revisable generated lookahead.
                Requires a model trained with the streaming CFM-Forcing schedule.
            spk_guidance_scale (float, optional): classifier-free guidance scale on the
                speaker condition. 1.0 leaves it unamplified and costs one forward pass
                per step; above 1.0 pushes the sample further towards the prompt's
                voice, at one extra pass per step. Requires a checkpoint trained with
                ``spk_drop_prob`` above zero.
            style_guidance_scale (float, optional): the same for the style condition,
                measured on top of the speaker so that it isolates what the style adds.
                It shares the speaker's passes while the two scales agree.
            reward_bins (sequence or torch.Tensor, optional): MIRO target bins in
                WER/MOS order, either a shared pair or shape (batch_size, 2).
                Defaults to the checkpoint's high-quality targets.
            negative_reward_bins (sequence or torch.Tensor, optional): contrast
                targets in the same order and shape. Defaults to the lowest bins.
            reward_guidance_scale (float, optional): MIRO omega, using
                (1 + omega) * v(positive) - omega * v(negative). Zero samples the
                positive condition alone; None uses the checkpoint default.
            rw_route_sampling (mapping, optional): per-call RW-Route overrides:
                strategy, head (intel/nat), gamma, tau, kappa. Omitted fields use
                checkpoint defaults. The model's defaults are not changed.

        Returns:
            dict: {
                "phoneme_condition": torch.Tensor, shape: (batch_size, n_channels, max_mel_length),
                # Frame-aligned phoneme features
                "generator_outputs": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Mel spectrogram generated by conditional flow matching
                "attn": torch.Tensor, shape: (batch_size, max_text_length, max_mel_length),
                # Alignment map between text and mel spectrogram
                "mel": torch.Tensor, shape: (batch_size, n_feats, max_mel_length),
                # Denormalized mel spectrogram
                "mel_lengths": torch.Tensor, shape: (batch_size,),
                # Lengths of mel spectrograms
                "rtf": float,
                # Real-time factor
                "cgl_ms": list[float],  # Streaming only: latency per batch window, in milliseconds.
                "ttfc_ms": float,  # Streaming only: synthesise() call to first mel window, in milliseconds.
            }
        """
        # For RTF computation
        t = dt.datetime.now()
        mode = generation_mode or getattr(self.generator, "inference_mode", "parallel")
        streaming = isinstance(self.generator, CFMForcingGenerator) and mode == "streaming"
        if streaming:
            # Time-to-first-chunk covers duration prediction plus the first window.
            synchronize_device(x.device)
            started = time.perf_counter()

        prepared = self._prepare_synthesis(
            x, x_lengths, spk_vectors, style_vectors, length_scale, spk_guidance_scale, style_guidance_scale
        )
        frame_condition, y_mask, y_lengths, durations, x_mask, spk_vectors, style_vectors, guidance = prepared
        reward_kwargs = self._prepare_reward_kwargs(
            x.shape[0], x.device, reward_bins, negative_reward_bins, reward_guidance_scale
        )
        y_max_length = int(y_lengths.max())
        if rw_route_sampling is not None:
            reward_kwargs["rw_route_sampling"] = rw_route_sampling
        phoneme_condition = frame_condition
        cgl_ms = [] if streaming else None
        window_end_times = [] if streaming else None
        generator_outputs = self.generator(
            frame_condition, y_mask, n_timesteps, temperature,
            spk_vectors=spk_vectors, style_vectors=style_vectors,
            generation_mode=generation_mode, guidance=guidance,
            **reward_kwargs,
            **({"chunk_latencies_ms": cgl_ms, "window_end_times": window_end_times} if streaming else {}),
        )
        generator_outputs = generator_outputs[:, :, :y_max_length]

        t = (dt.datetime.now() - t).total_seconds()
        rtf = t * self.sample_rate / (generator_outputs.shape[-1] * self.hop_length)

        attn = self._alignment_path(durations, x_mask, y_mask) if return_alignment else None

        return {
            "phoneme_condition": phoneme_condition,
            "generator_outputs": generator_outputs,
            "attn": attn[:, :, :y_max_length] if attn is not None else None,
            "mel": generator_outputs,
            "mel_lengths": y_lengths,
            "rtf": rtf,
            **({"cgl_ms": cgl_ms} if cgl_ms is not None else {}),
            **({"ttfc_ms": (window_end_times[0] - started) * 1000} if window_end_times else {}),
        }

    def forward(
        self,
        x,
        x_lengths,
        y,
        y_lengths,
        spk_vectors=None,
        style_vectors=None,
        out_size=None,
        durations=None,
        wer=None,
        mos=None,
    ):
        """
        Computes 3 losses:
            1. duration loss: loss between predicted token durations and those
               supplied as precomputed durations or extracted with MAS.
            2. alignment loss: loss between mel-spectrogram and the MAS acoustic prior.
            3. flow matching loss: loss between mel-spectrogram and generator outputs.

        Args:
            x (torch.Tensor): batch of texts, converted to a tensor with phoneme embedding ids.
                shape: (batch_size, max_text_length)
            x_lengths (torch.Tensor): lengths of texts in batch.
                shape: (batch_size,)
            y (torch.Tensor): batch of corresponding mel-spectrograms.
                shape: (batch_size, n_feats, max_mel_length)
            y_lengths (torch.Tensor): lengths of mel-spectrograms in batch.
                shape: (batch_size,)
            out_size (int, optional): length (in mel's sampling rate) of a
                segment on which the generator is trained.
                Used to increase batch size.
            spk_vectors (torch.Tensor, optional): speaker vectors.
                shape: (batch_size, spk_emb_dim)
            style_vectors (torch.Tensor, optional): style vectors.
                shape: (batch_size, style_emb_dim)
            durations (torch.Tensor, optional): precomputed phoneme durations.
                shape: (batch_size, max_text_length)
            wer, mos (torch.Tensor, optional): raw metadata quality scores.
                Each has shape (batch_size,); required in MIRO training and
                validation or single-head quality-weighted training. RW-Route
                training requires only the scores of its enabled reward experts.

        Classifier-free guidance, when ``spk_drop_prob``/``style_drop_prob``/
        ``joint_drop_prob`` turn it on, replaces a condition with its learned null
        vector for a random subset of the batch. Only the generator's flow-matching
        loss is trained on those dropped items: the alignment and the duration
        predictor keep both conditions, because a guided sample never drops them
        either - it takes its durations and its frame grid from the conditional
        frontend and guides only the acoustics.
        """
        sample_weights = None
        reward_kwargs = {}
        if self.reward_conditioning is not None:
            if wer is None or mos is None:
                raise ValueError(
                    "MIRO training and validation require WER and MOS for every sample. "
                    "Use filepath|spk.npy|style.npy|text|wer|mos metadata."
                )
            reward_bins = self.reward_conditioning(wer, mos)
            if reward_bins.shape[0] != x.shape[0]:
                raise ValueError("WER and MOS must have one score per sample.")
            reward_kwargs = {"reward_bins": reward_bins.to(device=x.device)}
            self.reward_metrics = {
                "wer_bin_mean": reward_bins[:, 0].float().mean().detach(),
                "mos_bin_mean": reward_bins[:, 1].float().mean().detach(),
            }
        if self.quality_weighting is not None and self.training:
            names = self.reward_experts.names if self.rw_route_enabled else ("wer", "mos")
            if any({"wer": wer, "mos": mos}[name] is None for name in names):
                required = " and ".join(name.upper() for name in names)
                raise ValueError(
                    f"Quality-weighted training requires {required} for every sample. "
                    "Use filepath|spk.npy|style.npy|text|wer|mos metadata; unused score columns may be empty."
                )
            sample_weights = self.quality_weighting(wer, mos)
            if sample_weights.shape[0] != x.shape[0]:
                raise ValueError("Each selected reward must have one score per training sample.")
        spk_vectors = self._prepare_speaker_vectors(spk_vectors, x.shape[0], x.device)
        style_vectors = self._prepare_style_vectors(style_vectors, x.shape[0], x.device)
        drop_speaker, drop_style = sample_condition_dropout(
            x.shape[0], self.spk_drop_prob, self.style_drop_prob, self.joint_drop_prob, x.device
        )
        phoneme_features, generator_features, logw, x_mask = self._frontend_views(
            x, x_lengths, spk_vectors, style_vectors, drop_speaker, drop_style
        )
        mu_x = self.frontend.alignment_prior(phoneme_features, x_mask)
        attn, y_mask = self._get_training_alignment(x, mu_x, x_mask, y, y_lengths, durations)
        logw_ = torch.log(1e-8 + torch.sum(attn.unsqueeze(1), -1)) * x_mask
        dur_loss = duration_loss(logw, logw_, x_lengths)
        dur_loss = dur_loss * self.dur_loss_weight
        
        auxiliary = self.expert_objectives if self.training else None
        if auxiliary is not None:
            if auxiliary.ctc_weight and out_size is not None:
                raise ValueError("Phoneme CTC requires complete utterances. Set model.out_size=null.")
            reward_kwargs["return_flow_state"] = True
        y, y_mask, attn = self._crop_training_segment(y, y_lengths, y_mask, attn, out_size)
        mu_y = self._expand_phoneme_condition(attn, mu_x)
        frame_condition = self._expand_phoneme_condition(attn, generator_features)
        diff_loss, state = self.generator.compute_loss(
            x1=y,
            mask=y_mask,
            cond=frame_condition,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
            drop_speaker=drop_speaker,
            drop_style=drop_style,
            **({"sample_weights": sample_weights} if sample_weights is not None else {}),
            **reward_kwargs,
        )
        discriminator_loss = 0.0
        if auxiliary is not None:
            intel, nat, discriminator_loss, metrics = auxiliary(state, y, y_mask, x, x_lengths, step=self.global_step)
            aux_loss = self.quality_weighting.wer_weight * intel + self.quality_weighting.mos_weight * nat
            diff_loss = diff_loss + aux_loss
            self.generator.last_route_metrics.update(metrics, auxiliary_loss=aux_loss.detach())
        diff_loss = diff_loss * self.diff_loss_weight + discriminator_loss

        # MAS is discrete, so its path is treated as fixed. This loss supplies the
        # missing gradient that makes the alignment projection a valid mel-space prior.
        align_loss = torch.sum(0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask)
        align_loss = align_loss / (torch.sum(y_mask) * self.n_feats)
        align_loss = align_loss * self.align_loss_weight

        return dur_loss, align_loss, diff_loss, attn

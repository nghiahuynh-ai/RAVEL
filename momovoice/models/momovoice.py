"""MoMoVoice model."""

import datetime as dt
import math
import random
from pathlib import Path

import torch

import momovoice.utils.monotonic_align as monotonic_align  # pylint: disable=consider-using-from-import
from momovoice import utils
from momovoice.models.baselightningmodule import BaseLightningClass
from momovoice.models.components.flow_matching import FlowMatchingGenerator, MeanFlowForcingGenerator
from momovoice.models.components.text_frontend import TextFrontend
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
        data_statistics,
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
        diff_loss_weight=1.0,
        prior_loss_weight=1.0,
        prior_loss_weight_min=0.0,
        prior_loss_weight_t_max=None,
        prior_loss=True,
        use_precomputed_durations=False,
    ):
        super().__init__()

        self.save_hyperparameters(
            logger=False,
            ignore=["generator_pretrained_checkpoint", "generator_pretrained_strict"],
        )

        self.vocoder = vocoder
        self.sample_rate = sample_rate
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
        self.diff_loss_weight = diff_loss_weight
        self.prior_loss_weight = prior_loss_weight
        self.prior_loss_weight_min = prior_loss_weight_min
        self.prior_loss_weight_t_max = prior_loss_weight_t_max
        self.prior_loss = prior_loss
        self.use_precomputed_durations = use_precomputed_durations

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

        if not 0.0 <= self.diff_loss_weight <= 1.0:
            raise ValueError(
                f"diff_loss_weight must be in [0, 1], got {self.diff_loss_weight}."
            )
        if not 0.0 <= self.prior_loss_weight <= 1.0:
            raise ValueError(
                f"prior_loss_weight must be in [0, 1], got {self.prior_loss_weight}."
            )
        if not 0.0 <= self.prior_loss_weight_min <= 1.0:
            raise ValueError(
                f"prior_loss_weight_min must be in [0, 1], got {self.prior_loss_weight_min}."
            )
        if self.prior_loss_weight_min > self.prior_loss_weight:
            raise ValueError(
                "prior_loss_weight_min must be <= prior_loss_weight, got "
                f"{self.prior_loss_weight_min} > {self.prior_loss_weight}."
            )
        if self.prior_loss_weight_t_max is not None and self.prior_loss_weight_t_max <= 0:
            raise ValueError(
                f"prior_loss_weight_t_max must be > 0, got {self.prior_loss_weight_t_max}."
            )

        self.frontend = TextFrontend(
            frontend.frontend_params,
            frontend.duration_predictor_params,
            n_vocab,
            spk_emb_dim,
            style_emb_dim,
        )

        generator_mode = getattr(cfm, "mode", "cfm")
        generator_class = {
            "cfm": FlowMatchingGenerator,
            "meanflow_forcing": MeanFlowForcingGenerator,
        }.get(generator_mode)
        if generator_class is None:
            raise ValueError("cfm.mode must be either 'cfm' or 'meanflow_forcing', got " f"{generator_mode!r}.")

        self.generator = generator_class(
            in_channels=frontend.frontend_params.n_feats,
            out_channel=frontend.frontend_params.n_feats,
            condition_channels=frontend.frontend_params.n_channels,
            cfm_params=cfm,
            generator_params=generator,
            spk_emb_dim=spk_emb_dim,
            style_emb_dim=style_emb_dim,
        )

        self.update_data_statistics(data_statistics)

    def on_fit_start(self):
        self._resolve_prior_loss_weight_t_max()
        return super().on_fit_start()

    def _resolve_prior_loss_weight_t_max(self):
        if not self.prior_loss or self.prior_loss_weight == self.prior_loss_weight_min:
            return

        if self.prior_loss_weight_t_max is not None:
            return

        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return

        inferred_t_max = trainer.max_steps if trainer.max_steps is not None and trainer.max_steps > 0 else None
        if inferred_t_max is None:
            estimated_steps = trainer.estimated_stepping_batches
            if estimated_steps is not None and math.isfinite(float(estimated_steps)) and estimated_steps > 0:
                inferred_t_max = int(estimated_steps)

        if inferred_t_max is None:
            if not getattr(self, "_prior_loss_weight_schedule_warned", False):
                log.warning(
                    "Unable to infer prior_loss_weight_t_max from trainer. "
                    "Falling back to constant prior_loss_weight=%.6f. "
                    "Set model.prior_loss_weight_t_max explicitly to enable cosine scheduling.",
                    self.prior_loss_weight,
                )
                self._prior_loss_weight_schedule_warned = True
            return

        self.prior_loss_weight_t_max = int(inferred_t_max)

    def get_prior_loss_weight(self):
        if not self.prior_loss or self.prior_loss_weight == self.prior_loss_weight_min:
            return self.prior_loss_weight

        self._resolve_prior_loss_weight_t_max()
        if self.prior_loss_weight_t_max is None:
            return self.prior_loss_weight

        current_step = min(max(int(self.global_step), 0), self.prior_loss_weight_t_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * current_step / self.prior_loss_weight_t_max))
        return self.prior_loss_weight_min + (self.prior_loss_weight - self.prior_loss_weight_min) * cosine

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
        missing, unexpected = self.generator.load_state_dict(generator_state, strict=load_strict)
        if not load_strict:
            if missing:
                log.warning("Missing %d generator keys when loading pretrained weights.", len(missing))
            if unexpected:
                log.warning("Unexpected %d generator keys when loading pretrained weights.", len(unexpected))

        log.info("Loaded pretrained generator weights from %s", ckpt_path)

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

    def _get_inference_alignment(self, logw, x_mask, length_scale):
        durations = torch.ceil(torch.exp(logw) * x_mask) * length_scale
        mel_lengths = torch.clamp_min(torch.sum(durations, [1, 2]), 1).long()
        mel_max_length = mel_lengths.max()
        mel_mask = sequence_mask(mel_lengths, mel_max_length).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(-1) * mel_mask.unsqueeze(2)
        attn = generate_path(durations.squeeze(1), attn_mask.squeeze(1)).unsqueeze(1)
        return attn, mel_mask, mel_lengths

    def _get_mas_alignment(self, mu_x, y, attn_mask):
        """Find the monotonic phoneme-to-mel alignment."""
        with torch.no_grad():
            const = -0.5 * math.log(2 * math.pi) * self.n_feats
            factor = -0.5 * torch.ones(mu_x.shape, dtype=mu_x.dtype, device=mu_x.device)
            y_square = torch.matmul(factor.transpose(1, 2), y**2)
            y_mu_double = torch.matmul(2.0 * (factor * mu_x).transpose(1, 2), y)
            mu_square = torch.sum(factor * (mu_x**2), 1).unsqueeze(-1)
            log_prior = y_square - y_mu_double + mu_square + const
            return monotonic_align.maximum_path(log_prior, attn_mask.squeeze(1)).detach()

    def _get_training_alignment(self, mu_x, x_mask, y, y_lengths, durations):
        mel_mask = sequence_mask(y_lengths, y.shape[-1]).unsqueeze(1).to(x_mask)
        attn_mask = x_mask.unsqueeze(-1) * mel_mask.unsqueeze(2)
        if self.use_precomputed_durations:
            if durations is None:
                raise ValueError("Precomputed durations are enabled but no durations were provided.")
            attn = generate_path(durations.squeeze(1), attn_mask.squeeze(1))
        else:
            attn = self._get_mas_alignment(mu_x, y, attn_mask)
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
                sequence at each schedule step. ``causal`` uses a left-to-right
                MeanFlow-Forcing schedule and requires an MFF-trained model.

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
            }
        """
        # For RTF computation
        t = dt.datetime.now()

        spk_vectors = self._prepare_speaker_vectors(spk_vectors, x.shape[0], x.device)
        style_vectors = self._prepare_style_vectors(style_vectors, x.shape[0], x.device)
        phoneme_features, logw, x_mask = self.frontend(x, x_lengths)
        attn, y_mask, y_lengths = self._get_inference_alignment(logw, x_mask, length_scale)
        y_max_length = y_lengths.max()
        frame_condition = self._expand_phoneme_condition(attn, phoneme_features)
        phoneme_condition = frame_condition[:, :, :y_max_length]
        generator_outputs = self.generator(
            frame_condition,
            y_mask,
            n_timesteps,
            temperature,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
            generation_mode=generation_mode,
        )
        generator_outputs = generator_outputs[:, :, :y_max_length]

        t = (dt.datetime.now() - t).total_seconds()
        rtf = t * self.sample_rate / (generator_outputs.shape[-1] * 256)

        return {
            "phoneme_condition": phoneme_condition,
            "generator_outputs": generator_outputs,
            "attn": attn[:, :, :y_max_length],
            "mel": generator_outputs,
            "mel_lengths": y_lengths,
            "rtf": rtf,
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
    ):
        """
        Computes 3 losses:
            1. duration loss: loss between predicted token durations and those
               extracted by Monotonic Alignment Search (MAS).
            2. prior loss: loss between mel-spectrogram and the MAS acoustic prior.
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
        """
        spk_vectors = self._prepare_speaker_vectors(spk_vectors, x.shape[0], x.device)
        style_vectors = self._prepare_style_vectors(style_vectors, x.shape[0], x.device)
        phoneme_features, logw, x_mask = self.frontend(x, x_lengths)
        mu_x = self.frontend.alignment_prior(phoneme_features, x_mask, spk_vectors, style_vectors)
        attn, y_mask = self._get_training_alignment(mu_x, x_mask, y, y_lengths, durations)
        logw_ = torch.log(1e-8 + torch.sum(attn.unsqueeze(1), -1)) * x_mask
        dur_loss = duration_loss(logw, logw_, x_lengths)
        
        y, y_mask, attn = self._crop_training_segment(y, y_lengths, y_mask, attn, out_size)
        mu_y = self._expand_phoneme_condition(attn, mu_x)
        frame_condition = self._expand_phoneme_condition(attn, phoneme_features)
        diff_loss, _ = self.generator.compute_loss(
            x1=y,
            mask=y_mask,
            cond=frame_condition,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
        )
        diff_loss = diff_loss * self.diff_loss_weight

        if self.prior_loss:
            prior_loss = torch.sum(0.5 * ((y - mu_y) ** 2 + math.log(2 * math.pi)) * y_mask)
            prior_loss = prior_loss / (torch.sum(y_mask) * self.n_feats)
            prior_loss = prior_loss * self.get_prior_loss_weight()
        else:
            prior_loss = 0

        return dur_loss, prior_loss, diff_loss, attn

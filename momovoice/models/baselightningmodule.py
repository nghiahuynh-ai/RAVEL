"""
This is a base lightning module that can be used to train a model.
The benefit of this abstraction is that all the logic outside of model definition can be reused for different models.
"""
import inspect
import math
from abc import ABC
from pathlib import Path
from typing import Any, Dict

import torch
from lightning import LightningModule
from lightning.pytorch.utilities import grad_norm
from torch.optim.lr_scheduler import LambdaLR

from momovoice import utils
from momovoice.utils.lr_scheduler import fast_forward
from momovoice.utils.utils import plot_tensor

log = utils.get_pylogger(__name__)


class BaseLightningClass(LightningModule, ABC):
    def configure_optimizers(self) -> Any:
        optimizer = self.hparams.optimizer(params=self.parameters())
        if self.hparams.scheduler not in (None, {}):
            scheduler_factory = self.hparams.scheduler.scheduler
            interval = self.hparams.scheduler.lightning_args.interval
            scheduler_args = {"optimizer": optimizer}
            # Schedules that decay to a horizon take it from the trainer unless set.
            if "total_steps" in inspect.signature(scheduler_factory).parameters and scheduler_factory.keywords.get(
                "total_steps"
            ) is None:
                total_steps = self.trainer.estimated_stepping_batches
                if math.isinf(total_steps):
                    raise ValueError(
                        "The lr scheduler decays to zero at the end of training, but training has no end: "
                        "set trainer.max_steps (or trainer.max_epochs), or model.scheduler.scheduler.total_steps."
                    )
                scheduler_args["total_steps"] = int(total_steps)
            scheduler = scheduler_factory(**scheduler_args)
            # Manage last epoch for per-epoch schedulers (e.g. exponential)
            if interval == "epoch" and "last_epoch" in inspect.signature(scheduler_factory).parameters:
                scheduler.last_epoch = getattr(self, "ckpt_loaded_epoch", 0) - 1
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": interval,
                    "frequency": self.hparams.scheduler.lightning_args.frequency,
                    "name": "learning_rate",
                },
            }

        return {"optimizer": optimizer}

    def get_losses(self, batch):
        x, x_lengths = batch["x"], batch["x_lengths"]
        y, y_lengths = batch["y"], batch["y_lengths"]
        spk_vectors = batch["spk_vectors"]
        style_vectors = batch["style_vectors"]

        dur_loss, align_loss, diff_loss, *_ = self(
            x=x,
            x_lengths=x_lengths,
            y=y,
            y_lengths=y_lengths,
            spk_vectors=spk_vectors,
            style_vectors=style_vectors,
            out_size=self.out_size,
            durations=batch["durations"],
            wer=batch.get("wer"),
            mos=batch.get("mos"),
        )
        return {
            "dur_loss": dur_loss,
            "align_loss": align_loss,
            "diff_loss": diff_loss,
        }

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        self.ckpt_loaded_epoch = checkpoint["epoch"]  # pylint: disable=attribute-defined-outside-init
        # Checkpoints from before the lr scheduler was added carry no scheduler state.
        self.ckpt_missing_scheduler_state = not checkpoint.get("lr_schedulers")  # pylint: disable=attribute-defined-outside-init

    def on_train_start(self) -> None:
        # Lightning restores nothing into a scheduler the checkpoint lacks, so a
        # step schedule would restart warmup at step 0; move it to the resumed step.
        if not getattr(self, "ckpt_missing_scheduler_state", False) or self.global_step == 0:
            return
        for config in self.trainer.lr_scheduler_configs:
            if config.interval == "step" and isinstance(config.scheduler, LambdaLR):
                fast_forward(config.scheduler, self.global_step)
                log.warning(
                    "Checkpoint has no lr scheduler state; fast-forwarded the schedule to step %d (lr %.3g).",
                    self.global_step,
                    config.scheduler.get_last_lr()[0],
                )

    def training_step(self, batch: Any, batch_idx: int):
        loss_dict = self.get_losses(batch)
        quality_weighting = getattr(self, "quality_weighting", None)
        if quality_weighting is not None:
            self.log_dict(
                {f"quality/{name}": value for name, value in quality_weighting.last_metrics.items()},
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                batch_size=batch["x"].shape[0],
            )
        if getattr(self, "reward_metrics", None):
            self.log_dict(
                {f"miro/{name}": value for name, value in self.reward_metrics.items()},
                on_step=True, on_epoch=True, sync_dist=True, batch_size=batch["x"].shape[0],
            )
        route_metrics = getattr(getattr(self, "generator", None), "last_route_metrics", {})
        if route_metrics:
            self.log_dict(
                {f"rw_route/{name}": value for name, value in route_metrics.items()},
                on_step=True, on_epoch=True, sync_dist=True, batch_size=batch["x"].shape[0],
            )
        self.log(
            "step",
            float(self.global_step),
            on_step=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "sub_loss/train_dur_loss",
            loss_dict["dur_loss"],
            on_step=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "sub_loss/train_align_loss",
            loss_dict["align_loss"],
            on_step=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "sub_loss/train_diff_loss",
            loss_dict["diff_loss"],
            on_step=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )

        total_loss = sum(loss_dict.values())
        self.log(
            "loss/train",
            total_loss,
            on_step=True,
            on_epoch=True,
            logger=True,
            prog_bar=True,
            sync_dist=True,
        )

        return {"loss": total_loss, "log": loss_dict}

    def validation_step(self, batch: Any, batch_idx: int):
        if batch_idx == 0:
            # Keep one batch for ``on_validation_end`` sample generation. Building a fresh
            # iterator over ``trainer.val_dataloaders`` there would fork another set of
            # DataLoader workers, on rank zero only, every single validation.
            object.__setattr__(self, "_validation_sample_batch", batch)

        loss_dict = self.get_losses(batch)
        self.log(
            "sub_loss/val_dur_loss",
            loss_dict["dur_loss"],
            on_step=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "sub_loss/val_align_loss",
            loss_dict["align_loss"],
            on_step=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            "sub_loss/val_diff_loss",
            loss_dict["diff_loss"],
            on_step=True,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )

        total_loss = sum(loss_dict.values())
        self.log(
            "loss/val",
            total_loss,
            on_step=True,
            on_epoch=True,
            logger=True,
            prog_bar=True,
            sync_dist=True,
        )

        return total_loss

    def _log_image(self, tag: str, image: Any) -> None:
        loggers = getattr(self.trainer, "loggers", None) or [self.logger]

        for logger in loggers:
            if logger is None:
                continue

            if hasattr(logger, "log_image"):
                logger.log_image(key=tag, images=[image], step=self.global_step)
                continue

            experiment = getattr(logger, "experiment", None)
            if hasattr(experiment, "add_image"):
                experiment.add_image(tag, image, self.global_step, dataformats="HWC")

    def _log_audio(self, tag: str, waveform: torch.Tensor) -> None:
        """Log one generated waveform with every logger that supports audio."""
        loggers = getattr(self.trainer, "loggers", None) or [self.logger]
        waveform = waveform.detach().float().cpu()
        if waveform.ndim == 2 and waveform.shape[0] == 1:
            waveform = waveform[0]
        if waveform.ndim != 1:
            raise ValueError(f"Expected a mono waveform, got shape {tuple(waveform.shape)}.")

        for logger in loggers:
            if logger is None:
                continue

            if hasattr(logger, "log_audio"):
                logger.log_audio(
                    key=tag,
                    audios=[waveform.numpy()],
                    sample_rate=[self.sample_rate],
                    step=self.global_step,
                )
                continue

            experiment = getattr(logger, "experiment", None)
            if hasattr(experiment, "add_audio"):
                experiment.add_audio(tag, waveform, self.global_step, sample_rate=self.sample_rate)

    def _get_validation_vocoder(self):
        """Load Vocos once for validation-sample audio logging, when local weights exist."""
        if getattr(self, "_validation_vocoder_initialized", False):
            return getattr(self, "_validation_vocoder", None)

        object.__setattr__(self, "_validation_vocoder_initialized", True)
        from momovoice.vocos import DEFAULT_VOCOS_CHECKPOINT, DEFAULT_VOCOS_CONFIG, load_vocos

        checkpoint_path = Path(getattr(self, "vocoder_checkpoint", None) or DEFAULT_VOCOS_CHECKPOINT)
        config_path = Path(getattr(self, "vocoder_config", None) or DEFAULT_VOCOS_CONFIG)
        if not checkpoint_path.is_file():
            log.warning(
                "Skipping validation audio logging because Vocos weights were not found at %s. "
                "Set model.vocoder_checkpoint to a local pytorch_model.bin file.",
                checkpoint_path,
            )
            object.__setattr__(self, "_validation_vocoder", None)
            return None

        try:
            vocoder = load_vocos(checkpoint_path, config_path, self.device)
        except (OSError, RuntimeError, ValueError) as exc:
            log.warning("Skipping validation audio logging because Vocos could not be loaded: %s", exc)
            object.__setattr__(self, "_validation_vocoder", None)
            return None

        object.__setattr__(self, "_validation_vocoder", vocoder)
        return vocoder

    def _validation_generation_modes(self):
        """Return every supported evaluation generation schedule."""
        modes = ("parallel", "streaming")
        supported_modes = getattr(self.generator, "_VALID_MODES", ())
        if "streaming" in supported_modes:
            return modes

        if not getattr(self, "_streaming_validation_generation_warning_logged", False):
            log.warning(
                "Skipping streaming validation generation: it requires "
                "model.cfm.mode=cfm_forcing and a CFM-Forcing-trained checkpoint."
            )
            object.__setattr__(self, "_streaming_validation_generation_warning_logged", True)
        return ("parallel",)

    def _log_validation_generation(self, mode: str, sample_index: int, output: Dict[str, Any], vocoder) -> None:
        """Log a generated mel image and, when Vocos is available, its waveform."""
        mel = output["mel"]
        tag_prefix = f"generation/{mode}/{sample_index}"
        self._log_image(f"{tag_prefix}/mel", plot_tensor(mel.squeeze(0).cpu()))
        self._log_image(f"{tag_prefix}/phoneme_condition", plot_tensor(output["phoneme_condition"].squeeze(0).cpu()))
        # ``synthesise`` returns alignments as (batch, channel, text, mel).
        # Validation generates one sample at a time, so select its sole batch and
        # channel dimensions before sending the 2-D alignment map to Matplotlib.
        self._log_image(f"{tag_prefix}/alignment", plot_tensor(output["attn"][0, 0].cpu()))

        if vocoder is not None:
            waveform = vocoder.decode(mel)
            self._log_audio(f"{tag_prefix}/audio", waveform)

    def on_validation_end(self) -> None:
        # Released on every rank, so the cached batch never outlives the validation run.
        one_batch = getattr(self, "_validation_sample_batch", None)
        object.__setattr__(self, "_validation_sample_batch", None)

        if one_batch is None or not self.trainer.is_global_zero:
            return

        sample_count = min(getattr(self, "validation_generation_samples", 2), one_batch["x"].shape[0])
        if self.current_epoch == 0:
            log.debug("Plotting original samples")
            for i in range(sample_count):
                y = one_batch["y"][i].unsqueeze(0).to(self.device)
                self._log_image(f"original/{i}", plot_tensor(y.squeeze().cpu()))

        if sample_count == 0:
            return

        log.debug("Synthesising validation samples in every supported generation mode...")
        vocoder = self._get_validation_vocoder()
        for mode in self._validation_generation_modes():
            for i in range(sample_count):
                x = one_batch["x"][i].unsqueeze(0).to(self.device)
                x_lengths = one_batch["x_lengths"][i].unsqueeze(0).to(self.device)
                spk_vectors = one_batch["spk_vectors"][i].unsqueeze(0).to(self.device)
                style_vectors = one_batch["style_vectors"][i].unsqueeze(0).to(self.device)
                output = self.synthesise(
                    x[:, : x_lengths.item()],
                    x_lengths,
                    n_timesteps=getattr(self, "validation_generation_steps", 10),
                    spk_vectors=spk_vectors,
                    style_vectors=style_vectors,
                    generation_mode=mode,
                )
                self._log_validation_generation(mode, i, output, vocoder)

    def on_before_optimizer_step(self, optimizer):
        self.log_dict({f"grad_norm/{k}": v for k, v in grad_norm(self, norm_type=2).items()})

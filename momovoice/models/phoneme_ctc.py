"""Mel-to-phoneme recognition for online or pretrained Intel supervision."""

from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn


class PhonemeCTC(L.LightningModule):
    """A frame-rate acoustic recognizer using the exact TTS mel and token conventions."""

    def __init__(self, n_feats, n_vocab, sample_rate, hop_length, blank_token_id=0, channels=256, layers=8, lr=0.0003):
        super().__init__()
        self.save_hyperparameters(logger=False)
        if not 0 <= blank_token_id < n_vocab:
            raise ValueError("CTC blank must be a valid vocabulary ID.")
        self.input_proj = nn.Conv1d(n_feats, channels, 1)
        self.blocks = nn.ModuleList()
        for i in range(layers):
            dilation = 2 ** (i % 4)
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(channels, channels, 5, dilation=dilation, padding=2 * dilation),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Conv1d(channels, channels, 1),
                )
            )
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for _ in self.blocks)
        self.output_proj = nn.Linear(channels, n_vocab)

    def forward(self, mel, lengths):
        mask = torch.arange(mel.size(-1), device=mel.device)[None, :] < lengths[:, None]
        hidden = self.input_proj(mel)
        for block, norm in zip(self.blocks, self.norms):
            features = norm(hidden.transpose(1, 2)).transpose(1, 2)
            hidden = hidden + block(features.masked_fill(~mask[:, None, :], 0))
        return self.output_proj(hidden.transpose(1, 2))

    def score_prediction(self, mel, lengths):
        """Differentiate the Intel estimate through fixed weights with dropout disabled."""
        training = self.training
        params = {name: p.detach() for name, p in self.named_parameters()}
        self.eval()
        try:
            return torch.func.functional_call(self, params, (mel, lengths))
        finally:
            self.train(training)

    def loss(self, logits, lengths, tokens, token_lengths):
        """Mean per-token CTC over feasible utterances, ignoring TTS blanks and padding."""
        blank = self.hparams.blank_token_id
        valid = torch.arange(tokens.size(1), device=tokens.device)[None, :] < token_lengths[:, None]
        keep = valid & tokens.ne(blank)
        target_lengths = keep.sum(1)
        # Pack each row in order so repeats separated by an inserted blank still
        # count as repeated labels requiring an additional CTC frame.
        targets = torch.full_like(tokens, blank)
        rows, cols = keep.nonzero(as_tuple=True)
        targets[rows, keep.long().cumsum(1)[rows, cols] - 1] = tokens[rows, cols]
        repeats = ((targets[:, 1:] == targets[:, :-1]) & targets[:, 1:].ne(blank)).sum(1)
        feasible = (target_lengths > 0) & (target_lengths + repeats <= lengths)
        if not feasible.any():
            return logits.float().sum() * 0, feasible.float().mean()
        log_probs = logits[feasible].float().log_softmax(-1).transpose(0, 1).contiguous()
        loss = F.ctc_loss(
            log_probs, targets[feasible], lengths[feasible], target_lengths[feasible], blank=blank, reduction="mean"
        )
        return loss, feasible.float().mean()

    def _token_errors(self, logits, lengths, tokens, token_lengths):
        """Greedy CTC edit distance catches a recognizer that predicts only blanks."""
        from torchaudio.functional import edit_distance

        blank = self.hparams.blank_token_id
        errors = total = 0
        for path, length, ids, size in zip(
            logits.argmax(-1).tolist(), lengths.tolist(), tokens.tolist(), token_lengths.tolist()
        ):
            hypothesis = [v for i, v in enumerate(path[:length]) if v != blank and (i == 0 or v != path[i - 1])]
            reference = [v for v in ids[:size] if v != blank]
            errors += edit_distance(hypothesis, reference)
            total += len(reference)
        return errors, total

    def real_mel_loss(self, batch):
        logits = self(batch["y"].detach(), batch["y_lengths"])
        args = (logits, batch["y_lengths"], batch["x"], batch["x_lengths"])
        loss, fraction = self.loss(*args)
        return loss, fraction, logits

    def training_step(self, batch, batch_idx):
        loss, fraction, _ = self.real_mel_loss(batch)
        self.log_dict(
            {"train/ctc": loss, "train/feasible_fraction": fraction},
            batch_size=batch["y"].size(0),
            sync_dist=True,
            on_step=True,
            on_epoch=True,
        )
        return loss

    def log_validation(self, batch, module, prefix):
        loss, fraction, logits = self.real_mel_loss(batch)
        errors, total = self._token_errors(logits, batch["y_lengths"], batch["x"], batch["x_lengths"])
        module.log(f"{prefix}/token_error_rate", errors / max(total, 1), batch_size=max(total, 1), sync_dist=True)
        module.log_dict(
            {f"{prefix}/ctc": loss, f"{prefix}/feasible_fraction": fraction},
            batch_size=batch["y"].size(0),
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        return self.log_validation(batch, self, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

    @classmethod
    def frozen(cls, checkpoint, **expected):
        """Load a trusted local recognizer checkpoint without changing training RNG state."""
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing phoneme CTC checkpoint {path}. Train experiment=emilia-20k-phoneme-ctc first."
            )
        state = torch.load(path, map_location="cpu", weights_only=False)
        params = state.get("hyper_parameters", {})
        for key, value in expected.items():
            if params.get(key) != value:
                raise ValueError(f"CTC checkpoint needs {key}={value}, got {params.get(key)}.")
        with torch.random.fork_rng(devices=[]):
            recognizer = cls(**params)
        recognizer.load_state_dict(state["state_dict"])
        return recognizer.requires_grad_(False).eval()

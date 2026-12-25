"""Training-only objectives for the two RW-Route velocity predictions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from momovoice.models.phoneme_ctc import PhonemeCTC


def _masked_mean(values, mask):
    return (values * mask).sum() / mask.expand_as(values).sum().clamp_min(1)


def mel_gradient_loss(prediction, reference, mask, scales=(1, 2, 4)):
    """Compare temporal and frequency differences at progressively coarser resolutions."""
    # Differencing is linear, so we can pool and difference the residual once.
    residual = (prediction.float() - reference.float()).unsqueeze(1)
    valid = mask.bool().unsqueeze(1)
    residual = residual.masked_fill(~valid, 0)
    losses = []
    for scale in scales:
        # Only complete blocks are eligible. A final partial frame group must
        # not let the length of a different item in the batch affect this one.
        if min(residual.shape[-2:]) < scale:
            continue
        pooled = F.avg_pool2d(residual, scale)
        frames = valid[..., scale - 1 :: scale]
        temporal = _masked_mean(pooled.diff(dim=-1).abs(), frames[..., 1:] & frames[..., :-1])
        spectral = _masked_mean(pooled.diff(dim=-2).abs(), frames)
        losses.append(temporal + spectral)
    return torch.stack(losses).mean()


class MelDiscriminator(nn.Module):
    """Patch scores and features at two time-frequency resolutions."""

    def __init__(self):
        super().__init__()
        channels = (1, 16, 32, 64, 128)
        self.layers = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(channels, channels[1:]))
        self.scores = nn.ModuleList([nn.Conv2d(32, 1, 1), nn.Conv2d(128, 1, 1)])

    def forward(self, mel, mask):
        valid = mask.bool().unsqueeze(1)
        hidden = mel.unsqueeze(1).masked_fill(~valid, 0)
        outputs = []
        for index, layer in enumerate(self.layers):
            valid = valid[..., ::2]
            hidden = F.leaky_relu(layer(hidden), 0.2).masked_fill(~valid, 0)
            if index % 2:
                score = self.scores[index // 2](hidden)
                outputs.append((score.float(), hidden.float(), valid))
        return outputs

    def losses(self, fake, real, mask):
        # Simultaneous Adam updates. D sees detached samples, while G sees a
        # differentiable function of the mel with constant discriminator weights.
        detached = {name: p.detach() for name, p in self.named_parameters()}
        generated = torch.func.functional_call(self, detached, (fake, mask))
        examples = self(torch.cat([real.detach(), fake.detach()]), torch.cat([mask, mask]))
        adversarial, matching, discriminator = [], [], []
        for (score, features, valid), (scores, both_features, _) in zip(generated, examples):
            positive, negative = scores.chunk(2)
            reference = both_features.chunk(2)[0].detach()
            adversarial.append(_masked_mean((score - 1).square(), valid))
            matching.append(_masked_mean((features - reference).abs(), valid))
            discriminator.append(_masked_mean((positive - 1).square() + negative.square(), valid))
        return tuple(torch.stack(terms).mean() for terms in (adversarial, matching, discriminator))


class ExpertObjectives(nn.Module):
    def __init__(
        self,
        experts,
        recognizer_config,
        ctc_weight=0.0,
        ctc_checkpoint=None,
        nat_objective="none",
        mel_gradient_weight=0.1,
        adversarial_weight=0.05,
        feature_matching_weight=0.5,
        time_min=0.3,
        time_max=0.8,
        ctc_mode="frozen",
        ctc_all_times=False,
        ctc_warmup_steps=0,
        ctc_ramp_steps=0,
        recognizer_weight=1.0,
        recognizer_channels=256,
        recognizer_layers=8,
    ):
        super().__init__()
        if experts is None:
            raise ValueError("Expert objectives require rw_route.enabled=true.")
        if nat_objective not in ("none", "mel_gradient", "gan"):
            raise ValueError("nat_objective must be none, mel_gradient or gan.")
        if not 0 <= time_min < time_max <= 1:
            raise ValueError("Expert objectives require 0 <= time_min < time_max <= 1.")
        weights = (ctc_weight, mel_gradient_weight, adversarial_weight, feature_matching_weight)
        if not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("Expert objective weights must be finite and non-negative.")
        if ctc_weight and not experts.wer:
            raise ValueError("CTC requires the Intel (WER) expert.")
        if ctc_mode not in ("frozen", "online"):
            raise ValueError("ctc_mode must be frozen or online.")
        if not isinstance(ctc_all_times, bool):
            raise ValueError("ctc_all_times must be a boolean.")
        if any(type(n) is not int or n < 0 for n in (ctc_warmup_steps, ctc_ramp_steps)):
            raise ValueError("ctc_warmup_steps and ctc_ramp_steps must be non-negative integers.")
        if ctc_weight and ctc_mode == "frozen" and not ctc_checkpoint:
            raise ValueError("Set model.expert_objectives.ctc_checkpoint to a trained phoneme CTC checkpoint.")
        if ctc_mode == "online":
            if ctc_checkpoint:
                raise ValueError("Online CTC trains on real mels. Omit ctc_checkpoint or use ctc_mode=frozen.")
            if not math.isfinite(recognizer_weight) or recognizer_weight <= 0:
                raise ValueError("Online CTC requires a positive finite recognizer_weight.")
            if any(type(n) is not int or n <= 0 for n in (recognizer_channels, recognizer_layers)):
                raise ValueError("recognizer_channels and recognizer_layers must be positive integers.")
        if nat_objective != "none" and not experts.mos:
            raise ValueError("Naturalness objectives require the Nat (MOS) expert.")
        if not ctc_weight and nat_objective == "none":
            raise ValueError("Enable CTC or a Nat objective, or disable expert_objectives.")
        self.heads = experts.heads
        self.recognizer_config = recognizer_config
        self.ctc_checkpoint = ctc_checkpoint
        self.ctc_weight = ctc_weight
        self.ctc_all_times = ctc_all_times
        self.ctc_warmup_steps = ctc_warmup_steps
        self.ctc_ramp_steps = ctc_ramp_steps
        self.online_ctc = ctc_mode == "online" and ctc_weight > 0
        self.recognizer_weight = recognizer_weight
        self.nat_objective = nat_objective
        self.mel_gradient_weight = mel_gradient_weight
        self.adversarial_weight = adversarial_weight
        self.feature_matching_weight = feature_matching_weight
        self.time_min = time_min
        self.time_max = time_max
        self.discriminator = MelDiscriminator() if nat_objective == "gan" else None
        self.recognizer = None
        if self.online_ctc:
            # Registered so the TTS optimizer, DDP and checkpoints all include it.
            self.recognizer = PhonemeCTC(**recognizer_config, channels=recognizer_channels, layers=recognizer_layers)

    def intel_ctc_weight(self, step):
        """Count optimizer updates from one, including the first update after warmup."""
        if step < self.ctc_warmup_steps:
            return 0.0
        if not self.ctc_ramp_steps:
            return self.ctc_weight
        return self.ctc_weight * min(1.0, (step - self.ctc_warmup_steps + 1) / self.ctc_ramp_steps)

    def prepare_recognizer(self, device):
        if self.ctc_weight and self.recognizer is None:
            # Keep the external teacher out of model.train(), the optimizer and
            # synthesis checkpoints. Its input must still receive gradients.
            teacher = PhonemeCTC.frozen(self.ctc_checkpoint, **self.recognizer_config)
            object.__setattr__(self, "recognizer", teacher)
        if self.recognizer is not None and self.recognizer.device != device:
            self.recognizer.to(device)

    def forward(self, state, reference, mask, tokens, token_lengths, *, step=0):
        # Both CFM training schedules sample one physical time per utterance.
        times = state.times.reshape(reference.size(0), -1)[:, 0].float()
        active = (times >= self.time_min) & (times <= self.time_max)
        velocity = dict(zip(self.heads, state.velocity))
        valid = mask[active].bool()
        zero = reference.new_zeros((), dtype=torch.float32)
        intel = nat = disc = zero
        metrics = {"aux_fraction": active.float().mean()}
        any_active = bool(active.any())

        def clean_mel(head, selection):
            t = times[selection, None, None]
            return state.xt[selection].float() + (1 - t) * velocity[head][selection].float()

        if self.ctc_weight:
            weight = self.intel_ctc_weight(step)
            ctc = feasible = zero
            if weight and (self.ctc_all_times or any_active):
                self.prepare_recognizer(reference.device)
                selection = slice(None) if self.ctc_all_times else active
                lengths = mask[selection].squeeze(1).bool().sum(-1)
                estimated = clean_mel("intel", selection)
                if self.online_ctc:
                    logits = self.recognizer.score_prediction(estimated, lengths)
                else:
                    logits = self.recognizer(estimated, lengths)
                ctc, feasible = self.recognizer.loss(logits, lengths, tokens[selection], token_lengths[selection])
            intel = weight * ctc
            metrics.update(ctc_loss=ctc.detach(), ctc_weight=zero.new_tensor(weight), ctc_feasible_fraction=feasible)
        if self.nat_objective == "mel_gradient":
            detail = mel_gradient_loss(clean_mel("nat", active), reference[active], valid) if any_active else zero
            nat = self.mel_gradient_weight * detail
            metrics["mel_gradient_loss"] = detail.detach()
        elif self.nat_objective == "gan":
            adversarial = matching = zero
            if any_active:
                adversarial, matching, disc = self.discriminator.losses(
                    clean_mel("nat", active), reference[active], valid
                )
            else:
                # Every DDP rank must participate even if no local time is eligible.
                disc = sum(p.flatten()[0] * 0 for p in self.discriminator.parameters())
            nat = self.adversarial_weight * adversarial + self.feature_matching_weight * matching
            metrics.update(
                adversarial_loss=adversarial.detach(),
                feature_matching_loss=matching.detach(),
                discriminator_loss=disc.detach(),
            )
        return intel, nat, disc, metrics

# MIRO reward-conditioned speech pretraining

This branch adapts [MIRO, Sections 2.1–2.3 and Appendix B](https://arxiv.org/html/2510.25897v2#S2)
to MoMoVoice. The generator learns speech conditioned on text, speaker, style,
and two separate quality targets. WER and MOS do not become a scalar mixture
or a multiplier on the training loss.

## Training and calibration

Provide six columns in both the training and validation filelists:

```text
/path/audio.wav|/path/speaker.npy|/path/style.npy|transcript|0.12|4.3
```

WER is a ratio (`0.12` means 12%); MOS is the raw score. Scores must be finite.
Calibration orders quality by `-WER` and `MOS`, so a higher bin means lower WER
or higher MOS. WER above one remains distinguishable: scores are not clipped
before quantile calibration.

To select MIRO on this branch, enable reward conditioning and disable quality
loss weighting. The MIRO configuration is:

```yaml
reward_conditioning:
  enabled: true
  num_bins: 64
  bin_edges: null
  calibration_max_samples: 100000
  calibration_seed: 0
  positive_bins: null
  negative_bins: null
  guidance_scale: 1.0
quality_weighting:
  enabled: false
```

Before the first sanity validation, calibration reads only training metadata
and estimates empirical quantile boundaries for each metric. Validation does
not supply calibration scores. Tied scores can produce repeated boundaries
and empty bins; equal bin populations are not guaranteed when scores tie.
Each metric retains its own bin index and its own sinusoidal embedding,
projection, and identity embedding. The resulting tokens join the generator's
attention sequence. No reward dropout is introduced.

Boundaries and calibration state are checkpoint buffers. Resuming a calibrated
run restores them; inference does not need the training filelist. Advanced
configurations may supply `bin_edges` directly as two ordered arrays, each
containing `num_bins - 1` boundaries in `(-WER, MOS)` order.

Training keeps the existing noise-to-data path and velocity target:

\[
x_t=(1-t)\epsilon+t x,\qquad
\mathcal L_{\mathrm{FM}}=
\frac{\sum_{i,c,t}m_{i,t}
\left(v_\theta(x_t,c_i,\hat{\mathbf s}_i)-(x_i-\epsilon_i)\right)^2}
{C\sum_{i,t}m_{i,t}}.
\]

This is the repository's time convention; the paper writes the reversed path.
Padding remains masked. Duration and alignment retain their existing losses.
Reward conditioning and the legacy reward-weighted loss are mutually exclusive.

```bash
python momovoice/train.py experiment=emilia-20k \
  data.train_filelist_path=/path/train_scored.txt \
  data.valid_filelist_path=/path/valid_scored.txt \
  model.rw_route.enabled=false \
  model.reward_conditioning.enabled=true \
  model.quality_weighting.enabled=false
```

Older checkpoints do not contain trained quality tokens. Use the existing
`pretrained_ckpt=/path/old.ckpt` weights-only warm start to train the added
parameters, or resume a MIRO run using `ckpt_path=/path/miro.ckpt`.

## Generation

The argument order is always WER bin, then MOS bin. For 64 bins the valid range
is `0`–`63`; these are quality ranks, not raw WER/MOS values. By default the
positive target is `[63, 63]`, the negative target is `[0, 0]`, and the guidance
scale is the checkpoint's configured value.

```bash
python generate_by_metadata.py \
  --momovoice-checkpoint /path/miro.ckpt \
  --text-file /path/prompts.txt --output-dir outputs \
  --reward-bins 63 63 --negative-reward-bins 0 0 \
  --reward-guidance-scale 1
```

The same options work with `generate.py` and `generate_long_by_metadata.py`,
including streaming generation and batch recovery. Scored metadata describes
the reference utterance; its scores are not automatically reused as generation
targets. Omitting the options preserves model defaults.

The implementation uses [MIRO Equation 3](https://arxiv.org/html/2510.25897v2#S2.SS3):

\[
v_{\mathrm{guided}}=(1+\omega)v_\theta(x_t,c,\hat{\mathbf s}^{+})
-\omega v_\theta(x_t,c,\hat{\mathbf s}^{-}).
\]

Both branches share the same text, speaker, and style; only quality targets
change. `--reward-guidance-scale 0` uses the positive target alone, while `1`
computes twice the positive velocity minus the negative velocity. Speaker and
style guidance remain separate controls.

The streaming ONNX bundle keeps its existing six velocity inputs. Its exported
velocity graph includes the checkpoint's positive/negative targets and reward
guidance scale, recorded under `reward_conditioning` in `manifest.json`.
These controls are fixed at export; changing them in the service requires a
new export. The Python generation APIs expose targets and guidance at runtime.

## Adaptation and evaluation

MIRO was evaluated on images, not speech. This implementation uses two speech
metrics instead of seven image metrics and injects their tokens into the
existing DiT rather than replacing its backbone. Independent CFM-Forcing
windows receive separate copies of the quality tokens, preserving their
attention boundaries. The TTS default `omega=1` is an implementation choice;
the paper's image experiments favor larger values, which should not be assumed
to transfer to speech.

Requested bins express conditioning targets rather than guaranteed output
scores. Check held-out WER, MOS, and listening samples against an unconditioned
baseline, and test reward targets and guidance scales separately.

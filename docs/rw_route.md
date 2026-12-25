# RW-Route

RW-Route shares a DiT backbone and adaptive LayerNorm across reward experts.
Each enabled head can run its own DiT blocks before its linear projection.
The intelligibility head uses WER-derived weights and the naturalness head
uses MOS-derived weights. Both predict the complete mel velocity
at every sampled flow time, using the same noise, conditioning, and target.

RW-Route is the branch default. Launch training with scored metadata:

```bash
python momovoice/train.py experiment=emilia-20k \
  data.train_filelist_path=/path/train_scored.txt \
  data.valid_filelist_path=/path/valid.txt
```

The default configuration sets `model.rw_route.enabled=true`,
`model.quality_weighting.enabled=true`, and `method=eawm`. Set
`model.rw_route.enabled=false`, `model.quality_weighting.wer_weight=0.4`, and
`model.quality_weighting.mos_weight=0.6` for the original single-head EAWM baseline.
RW-Route requires enabled EAWM; disable RW-Route before selecting PAWM,
unweighted training, or MIRO reward conditioning.
Training needs scores only for enabled experts, using fixed WER/MOS columns as
described below. Validation and
inference do not require scores.

`quality_weighting` is the shared weight calculator. With RW-Route enabled,
it returns one independent weight per enabled reward expert; enabling it
does not add a single-head loss or apply mixed-reward weighting on top.
With RW-Route disabled, it instead supplies one mixed-reward weight per sample
to the single-head baseline. `w_min` only affects PAWM and has no effect here.

The `enabled` flags and `sync_distributed` must be YAML booleans (`true`/`false`,
without quotes). Unknown RW-Route options are rejected to catch misspellings.

## Choose reward experts

Both experts are enabled by default. Select them with independent booleans:

```yaml
rw_route:
  enabled: true
  experts:
    wer: true
    mos: false
```

This WER-only configuration creates only the intelligibility branch and
trains it with WER-derived EAWM weights. There is no MOS branch, MOS loss,
MOS statistic, or MOS-score requirement. Swap the booleans for MOS-only training.
At least one expert must be enabled while `rw_route.enabled=true`.

```bash
# WER-only (the default WER switch stays true)
python momovoice/train.py experiment=emilia-20k model.rw_route.experts.mos=false

# MOS-only (the default MOS switch stays true)
python momovoice/train.py experiment=emilia-20k model.rw_route.experts.wer=false
```

Keep the six-column order `audio|speaker.npy|style.npy|text|wer|mos`. An unused
score column may be blank; full score pairs are also accepted and the disabled
expert's score is ignored by reward weighting. For example:

```text
# WER-only row (trailing delimiter preserves the empty MOS column)
/path/audio.wav|/path/speaker.npy|/path/style.npy|transcript|0.12|
# MOS-only row
/path/audio.wav|/path/speaker.npy|/path/style.npy|transcript||4.3
```

The comment lines above are explanatory and must not be put in the filelist.
Within a batch, each score column must be present for every sample or absent
for every sample. Missing an enabled expert's score raises a training error.
Validation accepts four-column metadata with no scores.

At inference, a single expert supplies the full velocity automatically, even
with the default exponential strategy in the training YAML. WER-only uses
`intel`; MOS-only uses `nat`. Explicit requests for a disabled head or a
two-head blending/switching strategy raise an error. Constant-blending endpoints
that select only the enabled head are also accepted. This applies to full
sequence generation, streaming, and classifier-free guidance.

## Configure DiT depth

Set the three counts in [the generator config](../configs/model/generator/default.yaml)
or override them at training time. For 16 shared blocks and 2 blocks per head, run

```bash
python momovoice/train.py experiment=emilia-20k \
  model.generator.num_layers=16 \
  model.generator.num_intel_layers=2 \
  model.generator.num_nat_layers=2
```

The shared stack runs once. Each head then applies its own two blocks and
one linear projection, so each prediction passes through 18 DiT blocks.
The two heads can have different depths. All counts must be non-negative
integers. A head depth of zero sends the shared features straight to its
projection. The defaults are 20 shared blocks and zero blocks in each head.
Disabled experts allocate no blocks. With RW-Route disabled, only
`num_layers` controls the DiT depth.

## Training

The two rewards are `r_I = clip(1 - WER, 0, 1)` and
`r_Q = clip((MOS - 1) / 4, 0, 1)`. Their advantages are standardized independently
over the distributed minibatch. The default weights are
`w_I = r_I * exp(beta * A_I)` and `w_Q = r_Q * exp(beta * A_Q)`.

The existing `beta`, `exponential_input`, `use_reward_factor`, `eps`, and
`sync_distributed` options apply to each reward separately. No weight clipping,
floor, or normalization is added. Distributed unequal batch sizes are supported;
only enabled reward columns are gathered together.

With `m` the valid-frame mask and `C` the number of mel channels:

\[
\mathcal L_{\text{RW-Route}} =
\lambda_I
\frac{\sum_i w_{I,i}\sum_{c,n}m_{i,n}(v_{I,i,c,n}-u_{i,c,n})^2}
{C\sum_{i,n}m_{i,n}}
+\lambda_Q
\frac{\sum_i w_{Q,i}\sum_{c,n}m_{i,n}(v_{Q,i,c,n}-u_{i,c,n})^2}
{C\sum_{i,n}m_{i,n}}.
\]

The expression above shows the default two-expert case. With only WER enabled,
the objective contains only its first term; with only MOS enabled, only its
second term. The unweighted valid-frame denominator is unchanged.

`quality_weighting.wer_weight` and `mos_weight` become the head-loss
coefficients `lambda_I` and `lambda_Q`, both defaulting to 1.0. They must be
finite and non-negative, with no sum-to-one constraint or normalization.
The default loss is the sum of the two reward-weighted head losses. These
coefficients do not mix reward scores or enter the inference gate. Duration
and alignment losses retain their configured coefficients.
Keep both coefficients positive for ordinary two-head training: setting one to
zero removes that head's direct loss supervision while the inference gate still
uses its predictions.
Use `rw_route.experts` to remove an expert from the architecture entirely.

Each head ends in a `Conv1d(model_dim, n_feats, kernel_size=1)` with independent
weights and biases and no output activation. At the default 512/100 dimensions,
each projection adds 51,300 parameters. The fixed gate adds no trainable
parameters and does not enter this loss.

The logger reports per-reward statistics under `quality/intelligibility/*`
and `quality/quality/*`, plus the separately reward-weighted head losses under
`rw_route/intelligibility_loss` and `rw_route/quality_loss` before their lambdas.
Only enabled experts produce these metrics.

## Optional CTC and naturalness objectives

These experiments give each expert a different training signal. Both retain
the original reward-weighted velocity loss. The base `emilia-20k` experiment
keeps `model.expert_objectives.enabled=false`.

Run from the repository root on the training machine. These commands use
two GPUs. Omit `trainer=ddp` for a single GPU. Check the filelist paths in
[`configs/data/emilia-20k.yaml`](../configs/data/emilia-20k.yaml) first.

### Online CTC in one training run

Choose one of these presets. Both train the recognizer from scratch alongside
MoMoVoice, with 16 shared DiT blocks and 4 private blocks per head. Both use
1M optimizer updates and validate every 25k updates.

```bash
# Nat uses multi-scale mel gradients
python -m momovoice.train experiment=emilia-20k-online-ctc-mel trainer=ddp

# Nat uses adversarial loss and feature matching
python -m momovoice.train experiment=emilia-20k-online-ctc-gan trainer=ddp
```

Every training step uses two CTC evaluations with the same phoneme targets.

1. The recognizer learns from the full batch of real mels. It receives
   `recognizer_weight * CTC(A(x_1), tokens)` regardless of flow time or reward.
2. Intel estimates `x_tilde_1 = x_t + (1 - t) * v_intel` using the existing
   forward pass. CTC on this estimate uses the recognizer with detached
   parameters and dropout disabled. Gradients flow through its input to
   Intel and the shared model. This adds no ODE sampling steps.

The two losses share an optimizer step. The online recognizer has its own
parameters, saved with the TTS checkpoint. Resume with `ckpt_path` to restore
its weights, optimizer state and step count. Leave `ctc_checkpoint` unset.
Recognition is bypassed during synthesis.

The following settings live under `model.expert_objectives`.

| Option | Online preset | Meaning |
|---|---:|---|
| `ctc_mode` | `online` | Train the recognizer on ground truth |
| `recognizer_weight` | 1.0 | Scale the separate real-mel loss |
| `ctc_weight` | 0.05 | Target coefficient for Intel CTC |
| `ctc_warmup_steps` | 0 | Updates before applying Intel CTC |
| `ctc_ramp_steps` | 50000 | Linear increase from the first eligible update |
| `ctc_all_times` | true | Evaluate Intel at every sampled flow time |

These presets apply Intel CTC starting at update 1 with coefficient 0.000001,
reaching 0.05 at update 50000. Set `ctc_ramp_steps=0` for full weight from
the start. To delay supervision until the recognizer has trained for 50k
updates, set `ctc_warmup_steps=50000`. Nat uses the 0.3 to 0.8 time window.
Set `ctc_all_times=false` to apply that window to Intel too.

Track `rw_route/real_ctc_loss` for recognizer training, `rw_route/ctc_loss`
for estimated mels and `rw_route/ctc_weight` for the active coefficient.
Use `val/recognizer/token_error_rate` to check for blank predictions on held-out
real speech. The online recognizer contributes a separate training loss.
Its validation metrics do not enter the TTS validation loss.

### Alternative with a pretrained recognizer

First train the recognizer once.

```bash
CTC_RUN="$PWD/logs/phoneme-ctc/$(date +%Y%m%d-%H%M%S)"
python -m momovoice.train experiment=emilia-20k-phoneme-ctc trainer=ddp \
  hydra.run.dir="$CTC_RUN"
CTC_CKPT="$CTC_RUN/checkpoints/phoneme-ctc-best.ckpt"
```

The recognizer learns from real mels and the same cleaned symbol sequences
as the TTS model. CTC removes padding and interspersed blanks and skips
empty or impossible alignments. The preset trains for 100k steps and
selects the lowest `val/ctc` every 5k steps. Check `val/feasible_fraction`
and `val/token_error_rate`. A recognizer predicting only blanks has a token
error rate of 1 on nonempty targets. Verify that it learns to decode before
using it for supervision. The metric includes all nonblank text symbols.

Use a trusted local checkpoint with matching mel settings and token IDs.
All workers need access to it during TTS training and resume. Inference
works without the recognizer file. CTC requires `model.out_size=null` so
the targets describe the complete utterance.

Then choose a TTS experiment. The two frozen presets both train for 1M steps
with 18 shared blocks, two private blocks per expert and validation every
25k steps. Override `trainer.max_steps=100000` for a shorter pilot.

```bash
python -m momovoice.train experiment=emilia-20k-ctc-mel trainer=ddp \
  model.expert_objectives.ctc_checkpoint="$CTC_CKPT"
```

For the adversarial comparison, use the same recognizer, seed and starting
TTS weights. Keep the two runs in separate output directories.

```bash
python -m momovoice.train experiment=emilia-20k-ctc-gan trainer=ddp \
  model.expert_objectives.ctc_checkpoint="$CTC_CKPT"
```

For a matched baseline, append `model.expert_objectives.enabled=false`
and `run_name=emilia-20k-private-fm` to the mel command. For Intel-only
auxiliary supervision set `model.expert_objectives.nat_objective=none`.
For Nat-only supervision set `model.expert_objectives.ctc_weight=0`
and omit the checkpoint. Both heads still receive their usual FM losses.

### Objectives and diagnostics

For each head, the estimate of clean speech is
`x_hat = x_t + (1 - t) * velocity`. Both parallel and streaming training
reuse the current flow sample. Nat and time-filtered CTC use utterances
with `time_min <= t <= time_max`, initially 0.3 to 0.8. FM still covers all
times. These are single-step estimates, so validate on fully sampled speech.

| Head | Objective | Initial weights under `model.expert_objectives` |
|---|---|---|
| Intel | Mel-to-phoneme CTC with gradients through the predicted mel | `ctc_weight=0.05` |
| Nat, `mel_gradient` | L1 error in temporal and frequency differences at pooling scales 1, 2 and 4 | `mel_gradient_weight=0.1` |
| Nat, `gan` | Least-squares adversarial loss and L1 feature matching at two resolutions | `adversarial_weight=0.05`, `feature_matching_weight=0.5` |

Treat these coefficients as starting values. The head coefficients
`wer_weight` and `mos_weight` scale the corresponding FM and auxiliary terms.
Per-example reward weights apply only to FM. The GAN uses one simultaneous
optimizer step with separate gradients. Its discriminator learns from real
and detached generated mels. Generator losses use detached discriminator
parameters. Discriminator weights are saved for resume and bypassed at inference.

Monitor `rw_route/aux_fraction`, `ctc_feasible_fraction`, `ctc_loss` and
`auxiliary_loss` under the same prefix. Nat logs `mel_gradient_loss` or
`adversarial_loss`, `feature_matching_loss` and `discriminator_loss`.
Empty local windows contribute zero to time-filtered losses. The training `diff_loss` includes
the weighted FM and auxiliary terms scaled by `diff_loss_weight`, plus the
discriminator loss for GAN runs. Validation keeps the ordinary blended FM
loss. Compare the isolated heads on identical prompts and seeds using
`--rw-route-strategy non-blending` with `--rw-route-head intel` or
`--rw-route-head nat`. Check both WER and listening quality alongside UTMOS.

## Inference and validation

Flow time runs from `t=0` (noise) to `t=1` (clean speech). `intel` selects the
WER/intelligibility head; `nat` selects the MOS/naturalness head, stored under
the existing `proj_out_quality` checkpoint name. Sampling uses

\[
v_{\mathrm{route}}=g(t)v_I+[1-g(t)]v_Q.
\]

Five strategies are available via `model.rw_route.strategy`:

| Strategy | Intel weight `g(t)` | Controls |
|---|---|---|
| `non-blending` | 1 for `intel`, 0 for `nat` | `head: intel` or `head: nat` |
| `constant-blending` | `gamma` | `gamma` in [0, 1] |
| `hard-switching` | 1 if `t <= tau`, 0 otherwise | `tau` in [0, 1] |
| `linear-blend` | Two linear segments through (0, 1), (tau, 0.5), (1, 0) | `tau` strictly between 0 and 1 |
| `exp-blend` (default) | `sigmoid(2*kappa*(tau-t))` | `tau` in [0, 1], `kappa >= 0` |

For `linear-blend`, explicitly:

\[
g(t)=\begin{cases}
1-\dfrac{t}{2\tau}, & t\le\tau,\\
\dfrac{1-t}{2(1-\tau)}, & t>\tau.
\end{cases}
\]

At `tau=0.5`, the linear schedule is `g(t)=1-t`. For either smooth schedule,
`tau` is the equal-contribution crossover: intel dominates before it and nat
after it (provided `kappa > 0` for exponential blending). It is independent of
the training loss coefficients and EAWM weights. All numeric controls must be
finite. The defaults are `tau=0.5`, `kappa=4.0`, `gamma=0.5`, and `head=intel`.
The default exponential strategy exactly preserves the previous
`sigmoid(kappa*(1-2*t))` rule. `kappa=0` gives constant 50/50 mixing.

`non-blending` and constant ratios of 0 or 1 skip the unused head's blocks
and projection. Other strategies evaluate both heads from the same shared
features. Training always evaluates all enabled heads.
The solver updates `x_next = x + dt * v_route`.
Routing uses actual flow times, including nonuniform tapered schedules.
Hard switching uses the velocity at the start of each Euler step; a step that
straddles `tau` is not split into extra steps. At exact equality, intel is used.
CFM-Forcing uses each frame's local time, preserving frozen streaming context.
Every classifier-free guidance branch uses the same routing rule.

These options are available in `generate.py`, `generate_by_metadata.py`,
`generate_long_by_metadata.py`, and the package CLI. Append the appropriate
flags to an existing generation command:

```bash
--rw-route-strategy non-blending --rw-route-head intel
--rw-route-strategy non-blending --rw-route-head nat
--rw-route-strategy constant-blending --rw-route-gamma 0.7
--rw-route-strategy hard-switching --rw-route-tau 0.3
--rw-route-strategy linear-blend --rw-route-tau 0.3
--rw-route-strategy exp-blend --rw-route-tau 0.3 --rw-route-kappa 4
```

Omitted flags retain checkpoint settings. Use separate output directories for
strategy comparisons, especially with `--skip-existing`. The Streamlit
playground exposes the same choices under **Reward head sampling**.

Python callers can override settings for a single request, including streaming:

```python
output = model.synthesise(
    x, x_lengths, n_timesteps=32,
    spk_vectors=speaker, style_vectors=style,
    rw_route_sampling={"strategy": "linear-blend", "tau": 0.3},
)
# The same rw_route_sampling argument is supported by model.synthesise_stream().
```

Per-call overrides leave the cached model defaults unchanged. Explicit routing
overrides require an RW-Route checkpoint; legacy single-head checkpoints reject them.
For a single-expert RW-Route checkpoint, overrides must select its available head.
No WER/MOS metadata or retraining is needed to change inference strategy.
These schedules remain hypotheses to compare through speech evaluation.

Validation measures ordinary unweighted masked MSE of the configured velocity.
It accepts four-column metadata. Both training modes (`cfm` and `cfm_forcing`,
including streaming-window training) support RW-Route.

## Checkpoints

The projection keys remain `generator.estimator.proj_out` (intel) and
`generator.estimator.proj_out_quality` (nat). The optional blocks live under
`generator.estimator.head_blocks.intel` and `generator.estimator.head_blocks.nat`.
Disabled experts have no parameters or state-dictionary entries.
Checkpoints without head depths load with zero blocks per head.

For a single-head warm start, use the existing `pretrained_ckpt` option:

```bash
python momovoice/train.py experiment=emilia-20k \
  pretrained_ckpt=/path/single_head.ckpt
```

Weights-only warm starts retain matching experts and drop disabled branches.
For an entirely absent head, they copy the other head's complete projection
and any matching DiT blocks. Partially saved heads remain errors in strict mode.
When changing depths, use a weights-only warm start with
`pretrained_ckpt_strict=false` (or `model.generator_pretrained_strict=false`
for a generator-only warm start). Unmatched blocks keep their fresh initialization.
Changing the shared depth does not move shared weights into the heads.

RW-Route checkpoints save the configured sampling defaults in model hyperparameters
along with expert selection, and preserve all enabled heads. Normal checkpoint loading restores the correct
architecture and blend automatically; existing inference entry points need
no new reward inputs or gate-fitting step.
Earlier RW-Route checkpoints without the new strategy fields default to
`exp-blend` with `tau=0.5` and their saved `kappa`.
Earlier RW-Route checkpoints without expert switches keep both experts enabled.
Older checkpoints without an RW-Route configuration still load as single-head
models; the new branch default applies to newly configured training runs.

## Verification

`tests/test_rw_route.py` and `tests/test_rw_route_sampling.py` cover independent reward statistics, distributed
weighting, distinct head gradients, shared-backbone gradients, padding,
unweighted validation, global and per-frame gates, uniform and tapered
sampling, classifier-free guidance, streaming, and checkpoint migration and
restoration, all five routing strategies, crossover boundaries, single-head
projection selection, and independent per-request overrides. These checks validate behavior; they do not establish a speech
quality improvement without training and evaluating a model.
`tests/test_reward_experts.py` additionally checks physical head removal,
single-reward training and gradients, distributed statistics, inference,
checkpoint restoration, and warm starts between expert selections.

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

## Residual pretraining

The [Emilia residual experiment](../configs/experiment/emilia-20k-residual.yaml)
trains all components from scratch in one run using existing WER and UTMOS
labels. Set the two paths below or use the configured Emilia filelists.

```bash
python momovoice/train.py experiment=emilia-20k-residual \
  data.train_filelist_path=/path/train-reward.txt \
  data.valid_filelist_path=/path/valid.txt
```

Training rows use `audio|speaker.npy|style.npy|text|wer|mos` with WER as a
fraction and UTMOS on the 1–5 scale. Validation can use four columns.
The preset stops at the scheduler's 1,200,000-step horizon. For a shorter
run, set both `trainer.max_steps` and `model.scheduler.scheduler.total_steps`
to the same value and keep `model.scheduler.scheduler.warmup_steps` below it.

### Joint loss

With `model.rw_route.residual=true`, a 1×1 projection immediately after
the 16 shared blocks predicts the OT-CFM base velocity. Each expert has
four private blocks and a zero-initialized projection for its correction.
An MLP on the masked mean of the shared features predicts one normalizer
per enabled expert per utterance. All parameters train together.

This is a centered adaptation of [guidance matching](https://arxiv.org/html/2502.02150v3#A7).
For each reward use the clipped score defined above with
`exponential_input=reward`, `use_reward_factor=false` and shared `beta=1`.
The batch statistics are diagnostics only. With noise \(x_0\), data \(x_1\),
and \(u=x_1-x_0\), the targets are

\[
w_k=e^{\beta r_k},\qquad
\hat Z_k=1+(e^\beta-1)\sigma(\mathrm{MLP}(\mathrm{pool}(h))_k),\qquad
d_k=\left(1-\frac{\mathrm{sg}(\hat Z_k)}{w_k}\right)(u-\mathrm{sg}(v_b)).
\]

The base uses unweighted masked MSE. Each correction uses the existing
valid-frame denominator with weights \(w_k\). The normalizer loss is the
mean of \((\hat Z_k-w_k)^2\) over utterances and enabled experts. The
default flow loss is

\[
L_{\rm flow}=L_{\rm base}+0.5L_{\rm intel}+0.5L_{\rm nat}+0.1L_Z .
\]

Set the last three coefficients with `model.quality_weighting.wer_weight`,
`model.quality_weighting.mos_weight` and `model.rw_route.z_loss_weight`.
Stop-gradient applies to the target only. The shared stack receives gradients
through each prediction. Duration and alignment training stay unchanged.

### Compare the fields

Validation and generation default to the base plus half of each correction.
The existing routes select or mix the corrected velocities. To specify
independent scales, append one of these flag sets to the same generation
command with matching prompts, speaker, style, noise seed and solver settings.

```bash
# Base alone
--rw-route-strategy residual --rw-route-intel-scale 0 --rw-route-nat-scale 0
# Base + Intel
--rw-route-strategy residual --rw-route-intel-scale 1 --rw-route-nat-scale 0
# Base + Nat
--rw-route-strategy residual --rw-route-intel-scale 0 --rw-route-nat-scale 1
# Base + both full corrections
--rw-route-strategy residual --rw-route-intel-scale 1 --rw-route-nat-scale 1
```

The Python equivalent for the last case is
`rw_route_sampling={"strategy": "residual", "intel_scale": 1, "nat_scale": 1}`.
Scales must be finite and non-negative. A zero scale skips that branch.
The normalizer MLP runs only for training. Neither scores nor a reward
model are needed for inference.

Inspect `rw_route/base_loss`, `z_loss`, `delta_cosine` and each expert's
`*_delta_ratio` (correction norm divided by base norm), `*_z` and
`*_abs_guidance` under the same prefix. Epoch metrics ending in
`_t0_25`, `_t25_50`, `_t50_75` and `_t75_100` show mean
\(|1-\hat Z_k/w_k|\) per flow-time quarter, omitting empty quarters.
Check held-out WER, UTMOS and speaker similarity for each route. A difference
between velocity fields alone does not establish useful specialization.
The base also uses reward-trained features. To isolate the effect of the
labels on pretraining, compare with a separate matched shuffled-label run.

## Inference and validation

Flow time runs from `t=0` (noise) to `t=1` (clean speech). `intel` selects the
WER/intelligibility head; `nat` selects the MOS/naturalness head, stored under
the existing `proj_out_quality` checkpoint name. Sampling uses

\[
v_{\mathrm{route}}=g(t)v_I+[1-g(t)]v_Q.
\]

Five standard strategies are available via `model.rw_route.strategy`:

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

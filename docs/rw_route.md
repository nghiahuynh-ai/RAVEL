# RW-Route

RW-Route shares a DiT backbone and adaptive LayerNorm across reward experts.
Each enabled head can run its own DiT blocks before its linear projection.
The intelligibility head uses WER-derived weights and the naturalness head
uses MOS-derived weights. By default both predict the complete mel velocity
for each utterance, using the same noise, conditioning, and target.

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

### RAVEL with a random batch split

```bash
python momovoice/train.py experiment=emilia-20k-ravel-random-batch-split
```

With `model.rw_route.split_batch=true`, the shared DiT and final AdaLN process
the full batch once. Each training forward randomly assigns half the utterances
on each device to Intel and the remainder to Nat, independently of the scores.
At the preset batch size of 12, each head runs its private blocks and projection
on six utterances. Every utterance goes to exactly one head per forward.

EAWM computes both reward columns with the usual full-batch statistics before
the split. Intel uses the WER weights for its rows and Nat uses the MOS weights
for its rows. Each head divides its weighted error by the number of valid mel
elements in its own half. The sum of the two losses trains the shared backbone.

Use an even per-device batch size of at least two. The preset drops incomplete
training batches, keeps all validation samples and leaves inference unchanged.
It uses standard shuffling and independent EAWM weights. NCL must stay off
because it compares both heads on the same utterance.

### RAVEL with negative correlation learning (NCL)

```bash
python momovoice/train.py experiment=emilia-20k-ravel-ncl
```

This preset uses the original independent EAWM weights, shuffled training
data and both heads for one million optimizer updates. It sets
`model.rw_route.ncl_lambda=0.5` from the first step. The default is 0 (off)
for existing experiments and checkpoints. Values must be in [0, 1).

For each utterance let `a = wer_weight * w_I` and `b = mos_weight * w_Q`.
The training loss subtracts the following amount from the two-head FM loss,
using the same valid-frame mask and denominator as above.

\[
\lambda_{\mathrm{NCL}}
\frac{\sum_i \frac{a_i b_i}{a_i+b_i}
  \sum_{c,n}m_{i,n}(v_{I,i,c,n}-v_{Q,i,c,n})^2}
{C\sum_{i,n}m_{i,n}}.
\]

An utterance contributes zero to this term if either weight is zero or
the two predictions coincide. At 0.5, NCL halves the implicit penalty for
head disagreement. TensorBoard logs the subtracted amount as
`rw_route/ncl_discount` before `diff_loss_weight`. NCL uses the weights
supplied to the loss and works independently of competitive weighting.
Validation and inference use the existing routing settings.

### Emilia-20k competitive weighting with shuffled or stratified sampling

```bash
python momovoice/train.py experiment=emilia-20k-competitive-weighting-shuffled
python momovoice/train.py experiment=emilia-20k-competitive-weighting-stratified
```

Both presets train for one million optimizer updates.
Each utterance keeps its total EAWM weight and splits it
between the two heads in proportion to `w_I ** gamma` and `w_N ** gamma`.
Two zero weights stay zero. The training exponent `quality/competition_gamma`
ramps linearly from 1 to 3 over the first 100,000 optimizer updates, independently
of the inference blend.

The shuffled preset uses the standard training loader.
The stratified preset assigns high and low labels using the top
and bottom quartiles of each training reward, keeping tied scores together.
The target global batch mix is 40% high on both, 25% high on intelligibility
and low on naturalness, 25% the reverse, and 10% remaining. At batch size 12
on one GPU this gives 5, 3, 3 and 1. Small pools are reshuffled and reused
across batches. If a pool cannot fill its quota within one batch, its spare
slots go to the other pools. The sampler logs pool sizes and batch counts
at startup. Validation and inference are unchanged.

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
features. Training evaluates all enabled heads, each on its assigned rows
when random batch splitting is enabled.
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

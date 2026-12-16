# RW-Route

RW-Route trains the enabled linear reward-expert heads on a shared DiT backbone and final
adaptive LayerNorm. The intelligibility head uses WER-derived weights; the
quality head uses MOS-derived weights. Both predict the complete mel velocity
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

This WER-only configuration creates only the intelligibility projection and
trains it with WER-derived EAWM weights. There is no MOS projection, MOS loss,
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

Both heads are `Conv1d(model_dim, n_feats, kernel_size=1)` with independent
weights and biases, shared input features, and no output activation. At the
default 512/100 dimensions, the second head adds 51,300 parameters. Training
uses one shared backbone pass and two projections. The fixed gate adds no
trainable parameters and does not enter this loss.
Single-expert training uses one projection on the same shared backbone.

The logger reports per-reward statistics under `quality/intelligibility/*`
and `quality/quality/*`, plus the separately reward-weighted head losses under
`rw_route/intelligibility_loss` and `rw_route/quality_loss` before their lambdas.
Only enabled experts produce these metrics.

## Reward-aware ranking

Use the ranked Emilia preset to add the bounded ranking loss to two-expert
training. The existing `emilia-20k` preset leaves ranking disabled.

```bash
python momovoice/train.py experiment=emilia-20k-rank \
  data.train_filelist_path=/path/train_scored.txt \
  data.valid_filelist_path=/path/valid.txt
```

For another experiment, set `model.rw_route.ranking.enabled=true` with both
experts enabled and positive head-loss coefficients. The model computes both
errors on the same noisy input in one DiT pass. Ranking applies to regular CFM
and both parallel and streaming CFM-Forcing training. Validation, generation,
duration prediction and alignment keep their existing behavior.

### Preference labels

Before training, the model reads WER and MOS from the full training filelist.
It converts them to the same clipped rewards as EAWM and ranks each column
independently. A percentile is the fraction of training scores less than or
equal to the item's reward. Ties receive the same percentile, including zero
WER. The actual group sizes can therefore differ from the requested quantiles.

| Label | Intelligibility percentile | Naturalness percentile | Preferred head |
|---|---|---|---|
| +1 (HL) | ≥ 0.75 | ≤ 0.25 | Intel |
| −1 (LH) | ≤ 0.25 | ≥ 0.75 | Nat |
| 0 | All remaining combinations | | Neither |

The cutoffs come from `low_quantile` and `high_quantile`. The model saves four
reward cutoffs in the checkpoint. A full resume with `ckpt_path` restores them
and the optimizer step. Use `pretrained_ckpt` for a new training corpus or
changed quantiles so calibration runs again. Custom training loops can call
`model.reward_ranking.fit(wer, mos)` with corpus scores before the first batch.

### Bounded margin

Let \(e_p,e_o\) be the preferred and other head's masked squared errors for
one utterance, each divided by the same batch-wide valid mel count used by
the original loss. Let \(w_o\) include the other head's raw EAWM weight and
its configured loss coefficient. The additional term is

\[
\lambda(s)\sum_{i:y_i\ne0} w_{o,i}
\left[(1+m)e_{p,i}-(1-m)e_{o,i}\right]_+ .
\]

The hinge turns off once the preferred head leads by at least
`margin` times the sum of the two errors. With `margin=0.001`, the required
gap is 0.2% of their mean. When the hinge is active, the other head's effective
weight is \(w_o[1-\lambda(s)(1-m)]\), which stays nonnegative. A zero competing
weight gives no ranking gradient. This constraint alone does not guarantee
better generated speech.

The default `lambda_rank=0.5` is the maximum strength. It stays at zero for
`warmup_steps=10000` optimizer updates, then ramps linearly over
`ramp_steps=20000` updates. For a short pilot, set both to zero to apply
the full strength immediately. All options live under `model.rw_route.ranking`.

The `rw_route/` logs include `rank_loss` before scaling, `rank_lambda`,
`rank_weighted_loss` added to the FM objective, and the fractions of the whole
batch in HL, LH, margin violations and conflicts with zero competing weight
(`rank_hl_fraction`, `rank_lh_fraction`, `rank_violation_fraction`,
`rank_zero_weight_fraction`). A nonzero raw penalty during warmup is expected.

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

`non-blending` evaluates only the selected projection; all enabled heads are
trained whenever RW-Route training runs. With both experts enabled, other strategies evaluate the two
projections on one shared hidden representation (constant ratios 0 and 1 also
skip the unused projection). The solver updates `x_next = x + dt * v_route`.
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

The original `generator.estimator.proj_out` becomes the intelligibility head;
`generator.estimator.proj_out_quality` is the quality head. Disabled experts
have no parameters or state-dictionary entries. Legacy single-head models
retain their original state-dictionary structure.

For a single-head warm start, use the existing `pretrained_ckpt` option:

```bash
python momovoice/train.py experiment=emilia-20k \
  pretrained_ckpt=/path/single_head.ckpt
```

Weights-only warm starts retain any matching enabled expert. If an enabled
head is entirely absent, they clone the available complete projection into it;
partially saved heads remain errors in strict mode. Disabled head tensors are
dropped. Both full-model and generator-only warm starts support legacy,
WER-only, MOS-only, and two-expert sources. A legacy warm start therefore
initializes all enabled experts to the original velocity.
Use a weights-only warm start when changing expert selection; do not resume
optimizer state from a different architecture.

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
`tests/test_reward_ranking.py` covers corpus percentiles, ties, the masked
ranking objective, its gradients, the step schedule and checkpoint behavior.

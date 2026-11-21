# RW-Route

RW-Route trains two linear velocity heads on a shared DiT backbone and final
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
Training needs the same six-column WER/MOS metadata as EAWM. Validation and
inference do not require scores.

`quality_weighting` is the shared weight calculator. With RW-Route enabled,
it returns separate WER and MOS weights for the two head losses; enabling it
does not add a single-head loss or apply mixed-reward weighting on top.
With RW-Route disabled, it instead supplies one mixed-reward weight per sample
to the single-head baseline. `w_min` only affects PAWM and has no effect here.

The `enabled` flags and `sync_distributed` must be YAML booleans (`true`/`false`,
without quotes). Unknown RW-Route options are rejected to catch misspellings.

## Training

The two rewards are `r_I = clip(1 - WER, 0, 1)` and
`r_Q = clip((MOS - 1) / 4, 0, 1)`. Their advantages are standardized independently
over the distributed minibatch. The default weights are
`w_I = r_I * exp(beta * A_I)` and `w_Q = r_Q * exp(beta * A_Q)`.

The existing `beta`, `exponential_input`, `use_reward_factor`, `eps`, and
`sync_distributed` options apply to each reward separately. No weight clipping,
floor, or normalization is added. Distributed unequal batch sizes are supported;
both reward columns are gathered together.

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

`quality_weighting.wer_weight` and `mos_weight` become the head-loss
coefficients `lambda_I` and `lambda_Q`, both defaulting to 1.0. They must be
finite and non-negative, with no sum-to-one constraint or normalization.
The default loss is the sum of the two reward-weighted head losses. These
coefficients do not mix reward scores or enter the inference gate. Duration
and alignment losses retain their configured coefficients.
Keep both coefficients positive for ordinary two-head training: setting one to
zero removes that head's direct loss supervision while the inference gate still
uses its predictions.

Both heads are `Conv1d(model_dim, n_feats, kernel_size=1)` with independent
weights and biases, shared input features, and no output activation. At the
default 512/100 dimensions, the second head adds 51,300 parameters. Training
uses one shared backbone pass and two projections. The fixed gate adds no
trainable parameters and does not enter this loss.

The logger reports per-reward statistics under `quality/intelligibility/*`
and `quality/quality/*`, plus the separately reward-weighted head losses under
`rw_route/intelligibility_loss` and `rw_route/quality_loss` before their lambdas.

## Inference and validation

For flow time `t=0` at noise and `t=1` at clean speech:

\[
g(t)=\sigma\bigl(\kappa(1-2t)\bigr),\qquad
v_{\mathrm{route}}=g(t)v_I+[1-g(t)]v_Q.
\]

`model.rw_route.kappa` defaults to 4.0. It is a fixed non-negative finite
hyperparameter, independent of EAWM's `beta`. Zero gives constant 50/50 mixing.
The default gate assigns intelligibility approximately 98.2%, 50%, and 1.8%
at times 0, 0.5, and 1. This is a scheduling hypothesis, not a demonstrated
speech-quality guarantee.

The estimator evaluates both projections on the same hidden representation
and blends their outputs. It uses actual flow times rather than solver indices,
including nonuniform tapered schedules. CFM-Forcing uses the gate at each
frame's local time, retaining existing streaming prefix behavior. Every
classifier-free guidance branch uses the same time-based routing rule.

Validation measures ordinary unweighted masked MSE of the blended velocity.
It accepts four-column metadata. Both training modes (`cfm` and `cfm_forcing`,
including streaming-window training) support RW-Route.

## Checkpoints

The original `generator.estimator.proj_out` becomes the intelligibility head;
`generator.estimator.proj_out_quality` is the new quality head. Existing
single-head models retain their original state-dictionary structure.

For a single-head warm start, use the existing `pretrained_ckpt` option:

```bash
python momovoice/train.py experiment=emilia-20k \
  pretrained_ckpt=/path/single_head.ckpt
```

Loading single-head weights copies the original projection into both
independent heads. Initially, the blend reproduces the original velocity.
Use a weights-only warm start when changing architecture; do not resume the
single-head optimizer state. The generator-only warm-start helper also copies
both projections.

RW-Route checkpoints save the routing configuration in model hyperparameters
and preserve both heads. Normal checkpoint loading restores the correct
architecture and blend automatically; existing inference entry points need
no new reward inputs or gate-fitting step.
Older checkpoints without an RW-Route configuration still load as single-head
models; the new branch default applies to newly configured training runs.

## Verification

`tests/test_rw_route.py` covers independent reward statistics, distributed
weighting, distinct head gradients, shared-backbone gradients, padding,
unweighted validation, global and per-frame gates, uniform and tapered
sampling, classifier-free guidance, streaming, and checkpoint migration and
restoration. These checks validate behavior; they do not establish a speech
quality improvement without training and evaluating a model.

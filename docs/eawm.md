# Exponential advantage weighting (EAWM)

This page describes the single-head EAWM baseline. The branch defaults to
[RW-Route](rw_route.md), which applies EAWM separately to two reward-specific
heads. Set `model.rw_route.enabled=false` and restore the normalized reward
mixture (`wer_weight=0.4`, `mos_weight=0.6`) to use the baseline below.

EAWM weights supervised flow matching on heterogeneous training data using
an exponential multiplier. By default it uses advantages and `f(r) = r`.
The exponent can instead use the reward directly, and the reward factor can
independently be disabled to use `f(r) = 1`:

\[
r_i=0.4\operatorname{clip}(1-\mathrm{WER}_i,0,1)
 +0.6\operatorname{clip}((\mathrm{MOS}_i-1)/4,0,1),
\]

\[
\mu_B=\frac1B\sum_i r_i,\qquad
\sigma_B^2=\frac1B\sum_i(r_i-\mu_B)^2,\qquad
A_i=\frac{r_i-\mu_B}{\sqrt{\sigma_B^2+\varepsilon^2}},\qquad
\boxed{w_i=f(r_i)\exp(\beta x_i)},\quad
x_i\in\{A_i,r_i\},\quad\beta>0.
\]

This implements the plain EAWM formula selected from the
[shared discussion](https://chatgpt.com/share/6af57527-049c-83ec-8ed2-accc28a5e955).
The later bounded, normalized multiplier with a bisection constraint is a
different proposal and is not used here.

## Configuration and launch

Use the existing EAWM settings with RW-Route explicitly disabled:

```yaml
rw_route:
  enabled: false
reward_conditioning:
  enabled: false
quality_weighting:
  enabled: true
  method: eawm
  use_reward_factor: true
  exponential_input: advantage
  beta: 1.0
  wer_weight: 0.4
  mos_weight: 0.6
  eps: 1.0e-6
  sync_distributed: true
  w_min: 0.2 # Used only by method=pawm.
```

The WER/MOS coefficients are configurable, finite, non-negative, and must sum
to one. WER is a ratio (`0.12` means 12%); MOS uses its raw 1–5 scale. Supply
finite scores for every training row:

```text
/path/audio.wav|/path/speaker.npy|/path/style.npy|transcript|0.12|4.3
```

```bash
python momovoice/train.py experiment=emilia-20k \
  data.train_filelist_path=/path/train_scored.txt \
  data.valid_filelist_path=/path/valid.txt \
  model.rw_route.enabled=false \
  model.reward_conditioning.enabled=false \
  model.quality_weighting.enabled=true \
  model.quality_weighting.method=eawm \
  model.quality_weighting.wer_weight=0.4 \
  model.quality_weighting.mos_weight=0.6
```

To disable the direct reward factor, add
`model.quality_weighting.use_reward_factor=false`. This sets `f(r) = 1`, giving
`w = exp(beta * A)` with the default exponential input.

Set `model.quality_weighting.exponential_input=reward` to use the normalized,
clipped mixed reward `r` directly in the exponent, without centering or
standardizing that input. These two controls are independent:

| `exponential_input` | `use_reward_factor` | Weight |
|---|---|---|
| `advantage` (default) | `true` (default) | `r * exp(beta * A)` |
| `advantage` | `false` | `exp(beta * A)` |
| `reward` | `true` | `r * exp(beta * r)` |
| `reward` | `false` | `exp(beta * r)` |

WER and MOS remain required for training in every setting. PAWM ignores both
controls. Reward-mode weights depend only on each recording's reward; batch
statistics are still computed for diagnostics but do not affect these weights.

With `sync_distributed=true`, the advantage group combines the current
minibatches from all training ranks, including unequal local batch sizes. Set
it to `false` to use each rank's local minibatch. Gradient accumulation does
not combine successive microbatches into one advantage group. Statistics and
weights use FP32 even during mixed-precision training.

## Loss and edge cases

Only the training flow loss receives quality weights:

\[
\mathcal L_{\mathrm{FM}}=
\frac{\sum_i w_i\sum_{c,t}m_{i,t}(v_{\theta,i,c,t}-u_{i,c,t})^2}
{C\sum_{i,t}m_{i,t}}.
\]

The denominator counts unweighted valid frames. Padding is excluded, and
longer utterances retain their existing frame-count contribution. Duration and
alignment keep their configured coefficients. Validation uses the unweighted
objective and accepts legacy four-column metadata.

- There is no EAWM floor or sigmoid. In advantage mode, negative advantages
  reduce the base weight `f(r)` and positive advantages increase it. Reward mode
  uses `r` in `[0, 1]`, so its exponential multiplier is always at least one.
- With `use_reward_factor=true`, zero rewards have zero weight in either mode.
- In advantage mode, singleton or tied-reward groups have `A = 0`, recovering
  `w = r` with the factor enabled or `w = 1` with it disabled.
- In reward mode, tied rewards and singletons still use `exp(beta * r)`;
  their multiplier is one only when `r = 0`.
- Weights are not clipped or divided by their sum or mean. The implementation
  does not subtract a maximum exponent to rescale each batch's loss.
- A non-finite EAWM weight raises a numerical error instead of silently changing
  the objective. Log-space evaluation avoids intermediate exponent overflow
  when the final weight is representable. Reduce `beta` if weights overflow.
- The weighted loss divides each sample's error sum by the unweighted frame
  denominator before applying its weight, avoiding an unnecessary overflowing
  intermediate sum. An unrepresentable weighted loss also raises an error.

Use, for example, `model.quality_weighting.beta=3.0` for a stronger-contrast
ablation. Raising `beta` also changes the raw flow-loss magnitude and its
balance with duration/alignment losses. Compare loss scales and held-out WER,
MOS, and listening samples; stronger weighting is not an empirical quality
guarantee.

## Other strategies and checkpoints

The strategies below also require `model.rw_route.enabled=false`.
To select PAWM, add `model.quality_weighting.method=pawm`; its positive sigmoid
floor still uses `w_min`. For an unweighted baseline, set both
`model.quality_weighting.enabled=false` and
`model.reward_conditioning.enabled=false`. For MIRO, disable quality weighting
and enable `model.reward_conditioning.enabled=true`; its training and
validation metadata must both contain scores. See [MIRO](miro.md).

EAWM and MIRO are mutually exclusive. EAWM adds no learnable parameters or
model-state keys. New checkpoints retain the selected method in model
hyperparameters; loading older quality-weighting configurations without a
`method` field keeps PAWM behavior. Older EAWM configurations without
`use_reward_factor` retain the original `f(r) = r` behavior. Configurations
without `exponential_input` continue to use advantages in the exponent.
The coefficient is now named `beta` for both PAWM and EAWM. Older checkpoints
and Python configurations using `alpha` remain supported as a legacy alias.
If both names are supplied, their values must agree. Use
`model.quality_weighting.beta=3.0` for new Hydra command-line overrides.

EAWM inference uses the normal generator and the existing text, speaker, and
style inputs. It requires no reward scores, quality tokens, or MIRO reward-bin
flags.

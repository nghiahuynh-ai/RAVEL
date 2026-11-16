# Exponential advantage weighting (EAWM)

EAWM weights supervised flow matching on heterogeneous training data using
an exponential advantage multiplier. By default `f(r) = r`; the reward factor
can also be disabled to use `f(r) = 1`:

\[
r_i=0.4\operatorname{clip}(1-\mathrm{WER}_i,0,1)
 +0.6\operatorname{clip}((\mathrm{MOS}_i-1)/4,0,1),
\]

\[
\mu_B=\frac1B\sum_i r_i,\qquad
\sigma_B^2=\frac1B\sum_i(r_i-\mu_B)^2,\qquad
A_i=\frac{r_i-\mu_B}{\sqrt{\sigma_B^2+\varepsilon^2}},\qquad
\boxed{w_i=f(r_i)\exp(\alpha A_i)},\quad\alpha>0.
\]

This implements the plain EAWM formula selected from the
[shared discussion](https://chatgpt.com/share/6af57527-049c-83ec-8ed2-accc28a5e955).
The later bounded, normalized multiplier with a bisection constraint is a
different proposal and is not used here.

## Configuration and launch

Defaults in `configs/model/momovoice.yaml` are:

```yaml
reward_conditioning:
  enabled: false
quality_weighting:
  enabled: true
  method: eawm
  use_reward_factor: true
  alpha: 1.0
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
  model.reward_conditioning.enabled=false \
  model.quality_weighting.enabled=true \
  model.quality_weighting.method=eawm
```

To disable the direct reward factor, add
`model.quality_weighting.use_reward_factor=false`. This sets `f(r) = 1`, giving
`w = exp(alpha * A)`. WER and MOS are still required to compute the rewards and
advantages; this switch does not replace the scores used for normalization.
It affects EAWM only; PAWM ignores the switch.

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

- There is no EAWM floor or sigmoid. Negative advantages reduce the selected
  base weight `f(r)`; positive advantages increase it. Weights can exceed one.
- With `use_reward_factor=true`, zero rewards have zero weight, and singleton
  or tied-reward groups recover `w = r` because `A = 0`.
- With `use_reward_factor=false`, zero rewards can still receive positive
  weights. Every singleton or tied-reward group has `w = 1`, including a group
  where all rewards are zero.
- Weights are not clipped or divided by their sum or mean. The implementation
  does not subtract a maximum exponent to rescale each batch's loss.
- A non-finite EAWM weight raises a numerical error instead of silently changing
  the objective. Log-space evaluation avoids intermediate exponent overflow
  when the final weight is representable. Reduce `alpha` if weights overflow.
- The weighted loss divides each sample's error sum by the unweighted frame
  denominator before applying its weight, avoiding an unnecessary overflowing
  intermediate sum. An unrepresentable weighted loss also raises an error.

Use, for example, `model.quality_weighting.alpha=3.0` for a stronger-contrast
ablation. Raising `alpha` also changes the raw flow-loss magnitude and its
balance with duration/alignment losses. Compare loss scales and held-out WER,
MOS, and listening samples; stronger weighting is not an empirical quality
guarantee.

## Other strategies and checkpoints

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
`use_reward_factor` retain the original `f(r) = r` behavior.

EAWM inference uses the normal generator and the existing text, speaker, and
style inputs. It requires no reward scores, quality tokens, or MIRO reward-bin
flags.

"""Condition dropout and classifier-free guidance over the speaker and style vectors.

MoMoVoice takes two utterance-level conditions, and both reach the model twice: the
frontend concatenates them to every phoneme before the prenet, and the generator adds
them to the flow-time embedding that modulates each DiT block. Classifier-free guidance
needs the model to also know what it predicts *without* a condition, so training
replaces a condition with a learned null vector at both of its injection points at
once, and sampling evaluates the velocity field under several such combinations and
extrapolates away from the ones that are missing a condition.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn


# Where to turn condition dropout on, named in the error a guided sample raises when
# the checkpoint was never trained for it.
DROP_PROB_OPTIONS = {"speaker": "spk_drop_prob", "style": "style_drop_prob"}


@dataclass(frozen=True)
class ConditionBranch:
    """One conditioning of the velocity field, and its weight in the guided sum.

    ``cond`` is the frame-aligned phoneme condition built under this branch's
    conditioning, which is not the same tensor for every branch: the frontend mixes
    the speaker and style vectors into the phoneme features, so dropping a condition
    changes what the prenet produces. Every branch is expanded over the durations the
    *conditional* frontend predicted, so they share one frame grid and one mel length.
    """

    coefficient: float
    cond: torch.Tensor
    drop_speaker: bool = False
    drop_style: bool = False


# The conditioning each guided branch is evaluated under, ordered to match
# :func:`guidance_coefficients`.
GUIDANCE_BRANCH_DROPS = ((True, True), (False, True), (False, False))


def guidance_coefficients(spk_guidance_scale, style_guidance_scale):
    """Return the weight of each branch in a guided step, in ``GUIDANCE_BRANCH_DROPS`` order.

    Guidance adds one condition at a time. Starting from the field that has neither,
    the speaker term is scaled by ``spk_guidance_scale`` and the style term - measured
    on top of the speaker, so that it isolates what the style adds - by
    ``style_guidance_scale``::

        v = v(0,0) + w_spk [v(spk,0) - v(0,0)] + w_style [v(spk,style) - v(spk,0)]

    Regrouping gives the three coefficients below. They sum to one, so the guided
    velocity stays an affine combination of the branches and a scale of 1.0 leaves that
    condition unamplified rather than removing it.

    Equal scales collapse the middle term, and two scales of 1.0 collapse everything
    but the conditional branch, so the common cases cost fewer forward passes: one at
    ``(1, 1)``, two when the scales agree, three only when they differ.
    """
    for name, scale in (("spk_guidance_scale", spk_guidance_scale), ("style_guidance_scale", style_guidance_scale)):
        if scale < 0.0:
            raise ValueError(f"{name} must be non-negative, got {scale}.")
    return (
        1.0 - spk_guidance_scale,
        spk_guidance_scale - style_guidance_scale,
        style_guidance_scale,
    )


def sample_condition_dropout(batch_size, spk_drop_prob, style_drop_prob, joint_drop_prob, device):
    """Draw which conditions each item of a training batch is trained without.

    ``joint_drop_prob`` drops both conditions together and is worth having on its own:
    the branch a guided sample extrapolates from has *neither* condition, and
    independent draws would produce that combination only
    ``spk_drop_prob * style_drop_prob`` of the time - one item in a hundred at the
    usual 0.1, far too few to learn the field the guidance is measured against.

    Returns a pair of ``(batch_size,)`` boolean masks, or ``(None, None)`` when no
    condition is ever dropped, which leaves the caller's forward pass exactly as it was
    before CFG - including the random number stream, so an existing run resumes
    unchanged.
    """
    for name, probability in (
        ("spk_drop_prob", spk_drop_prob),
        ("style_drop_prob", style_drop_prob),
        ("joint_drop_prob", joint_drop_prob),
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {probability}.")
    if max(spk_drop_prob, style_drop_prob, joint_drop_prob) == 0.0:
        return None, None

    joint = torch.rand(batch_size, device=device) < joint_drop_prob
    drop_speaker = joint | (torch.rand(batch_size, device=device) < spk_drop_prob)
    drop_style = joint | (torch.rand(batch_size, device=device) < style_drop_prob)
    return drop_speaker, drop_style


class ConditionDropout(nn.Module):
    """Learned stand-ins for a speaker or style condition that was dropped.

    Guidance measures what a condition contributes by comparing the model's output
    with and without it, so the model has to have been trained on inputs where the
    condition is absent. Absence needs a representation of its own: an all-zero vector
    is a real point in both conditioning spaces and could be a plausible embedding, so
    each dropped condition is replaced by a vector the model learns for the purpose.

    A parameter exists only for a condition the run actually drops. A model trained
    without CFG therefore carries no extra weights at all, and its checkpoints keep
    loading into this class unchanged; turning CFG on later is an architecture
    migration, which :meth:`MoMoVoice.load_pretrained_weights` warm-starts.
    """

    def __init__(self, spk_emb_dim=0, style_emb_dim=0):
        super().__init__()
        self.null_speaker = nn.Parameter(torch.zeros(spk_emb_dim)) if spk_emb_dim else None
        self.null_style = nn.Parameter(torch.zeros(style_emb_dim)) if style_emb_dim else None

    @property
    def enabled(self):
        """Whether this module can represent either condition being absent."""
        return self.null_speaker is not None or self.null_style is not None

    def forward(self, spk_vectors, style_vectors, drop_speaker=None, drop_style=None):
        """Replace the dropped rows of each condition with its learned null vector.

        ``drop_speaker`` and ``drop_style`` are either a ``(batch,)`` boolean mask, for
        training, where each item is drawn on its own, or a plain bool, for a guided
        sampling branch, where the whole batch is evaluated under one conditioning.
        ``None`` and ``False`` both leave that condition untouched.
        """
        return (
            self._replace(spk_vectors, self.null_speaker, drop_speaker, "speaker"),
            self._replace(style_vectors, self.null_style, drop_style, "style"),
        )

    @staticmethod
    def _replace(vectors, null_vector, drop, name):
        if vectors is None or drop is None or drop is False:
            return vectors
        if null_vector is None:
            raise ValueError(
                f"This model has no null {name} vector, so the {name} condition cannot be dropped. "
                f"Train or fine-tune with model.{DROP_PROB_OPTIONS[name]} above zero to learn one."
            )
        null_rows = null_vector.to(device=vectors.device, dtype=vectors.dtype).expand_as(vectors)
        if drop is True:
            return null_rows
        if drop.shape != (vectors.shape[0],) or drop.dtype != torch.bool:
            raise ValueError(
                f"Expected a boolean {name}-dropout mask with shape ({vectors.shape[0]},), "
                f"got {tuple(drop.shape)} of dtype {drop.dtype}."
            )
        return torch.where(drop.unsqueeze(-1), null_rows, vectors)

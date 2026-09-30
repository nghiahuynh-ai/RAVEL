"""Learning-rate schedules stepped once per optimizer update."""
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

# F5-TTS ramps LinearLR from and to 1e-8 rather than 0, so the first and last
# updates still move the weights.
MIN_FACTOR = 1e-8


def linear_warmup_decay(optimizer: Optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    """F5-TTS schedule: linear warmup to the optimizer lr, then linear decay to ~0 at total_steps.

    Matches F5-TTS's SequentialLR of two LinearLRs, written as one LambdaLR so the
    factor is a pure function of the step and no sub-scheduler state has to survive
    a checkpoint. The lambda is a closure, so LambdaLR.state_dict() does not store
    warmup_steps/total_steps: on resume the step count comes from the checkpoint
    and the horizon from the current config.
    """
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}.")
    if total_steps <= warmup_steps:
        raise ValueError(f"total_steps ({total_steps}) must exceed warmup_steps ({warmup_steps}).")
    decay_steps = total_steps - warmup_steps

    def factor(step: int) -> float:
        if step < warmup_steps:
            return MIN_FACTOR + (1.0 - MIN_FACTOR) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / decay_steps)
        return 1.0 + (MIN_FACTOR - 1.0) * progress

    return LambdaLR(optimizer, factor)


def fast_forward(scheduler: LambdaLR, step: int) -> None:
    """Place a LambdaLR at `step` and apply its lr to the optimizer.

    Used when resuming from a checkpoint saved before the scheduler existed:
    Lightning then has no scheduler state to restore, and the schedule would
    otherwise restart warmup at step 0.
    """
    lrs = [base_lr * lmbda(step) for base_lr, lmbda in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
    for group, lr in zip(scheduler.optimizer.param_groups, lrs):
        group["lr"] = lr
    scheduler.last_epoch = step
    scheduler._last_lr = lrs

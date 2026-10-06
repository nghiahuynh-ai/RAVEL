"""Step-size schedules for ODE sampling."""

import math
from numbers import Integral

import torch


class TaperedStepSizeScheduler:
    """Shrink Euler step sizes using ``t_k = 1 - (1 - k / N)**power``.

    ``power=1`` gives uniform steps; larger powers concentrate steps near t=1.
    The schedule always spans [0, 1] with exactly N integration updates.
    """

    def __init__(self, power=2.0):
        self.power = float(power)
        if not math.isfinite(self.power) or self.power < 1.0:
            raise ValueError("sampling_power must be finite and at least 1.")

    def __call__(self, n_timesteps, device=None, dtype=torch.float32):
        """Return N+1 sampling times and N step sizes on the requested device."""
        if isinstance(n_timesteps, bool) or not isinstance(n_timesteps, Integral) or n_timesteps <= 0:
            raise ValueError(f"n_timesteps must be a positive integer, got {n_timesteps!r}.")

        # Keep schedule arithmetic in at least float32, even for half-precision
        # samples. Subtract remaining distances to retain tiny final step sizes
        # that would disappear when subtracting two rounded times near t=1.
        schedule_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        remaining = torch.linspace(1, 0, n_timesteps + 1, device=device, dtype=schedule_dtype).pow(self.power)
        step_sizes = remaining[:-1] - remaining[1:]
        if not bool(torch.all(step_sizes > 0)):
            raise ValueError("sampling_power and n_timesteps must produce positive, representable step sizes.")
        return 1 - remaining, step_sizes

"""Step-size schedules and RW-Route velocity selection for ODE sampling."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from numbers import Integral, Real

import torch


RW_ROUTE_STRATEGIES = ("non-blending", "constant-blending", "hard-switching", "linear-blend", "exp-blend", "oscillation")


@dataclass(frozen=True)
class RWRouteSampling:
    """Inference-only routing; tau is the intel-to-nat crossover in flow time."""

    strategy: str = "exp-blend"
    head: str = "intel"
    gamma: float = 0.5
    tau: float = 0.5
    kappa: float = 4.0
    cycles: int = 3

    def __post_init__(self):
        if self.strategy not in RW_ROUTE_STRATEGIES:
            raise ValueError(f"rw_route.strategy must be one of {RW_ROUTE_STRATEGIES}.")
        if self.head not in ("intel", "nat"):
            raise ValueError("rw_route.head must be 'intel' or 'nat'.")
        for name in ("gamma", "tau", "kappa"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"rw_route.{name} must be a finite number.")
        if not 0 <= self.gamma <= 1:
            raise ValueError("rw_route.gamma must be in [0, 1].")
        if not 0 <= self.tau <= 1:
            raise ValueError("rw_route.tau must be in [0, 1].")
        if self.strategy == "linear-blend" and not 0 < self.tau < 1:
            raise ValueError("rw_route.tau must be strictly between 0 and 1 for linear-blend.")
        if self.kappa < 0:
            raise ValueError("rw_route.kappa must be finite and non-negative.")
        if isinstance(self.cycles, bool) or not isinstance(self.cycles, Integral) or self.cycles < 0:
            raise ValueError("rw_route.cycles must be a non-negative integer (N complete cycles plus a final half-cycle).")

    def with_overrides(self, options):
        """Resolve an immutable per-call override without changing the model."""
        if options is None:
            return self
        if isinstance(options, RWRouteSampling):
            return options
        if not isinstance(options, Mapping):
            raise ValueError("rw_route_sampling must be a mapping or RWRouteSampling.")
        unknown = set(options) - {field.name for field in fields(self)}
        if unknown:
            raise ValueError(f"Unknown RW-Route sampling options: {', '.join(sorted(unknown))}.")
        return replace(self, **options)

    @property
    def single_head(self):
        if self.strategy == "non-blending":
            return self.head
        if self.strategy == "constant-blending" and self.gamma in (0, 1):
            return "intel" if self.gamma == 1 else "nat"
        return None

    def intel_weight(self, time):
        """Return the intel coefficient; oscillation's nat coefficient is not 1-g(t)."""
        if self.strategy == "oscillation":
            return self.head_weights(time)[0]
        time = time.float()
        if self.single_head is not None:
            return torch.full_like(time, float(self.single_head == "intel"))
        if self.strategy == "constant-blending":
            return torch.full_like(time, self.gamma)
        if self.strategy == "hard-switching":
            return (time <= self.tau).to(time.dtype)
        if self.strategy == "linear-blend":
            # Two linear segments preserve endpoints and cross at (tau, 0.5).
            return torch.where(
                time <= self.tau,
                1.0 - 0.5 * time / self.tau,
                0.5 * (1.0 - time) / (1.0 - self.tau),
            ).clamp(0.0, 1.0)
        # At tau=0.5 this is exactly the original sigmoid(kappa * (1 - 2*t)).
        return torch.sigmoid(self.kappa * (2.0 * self.tau - 2.0 * time))

    def head_weights(self, time):
        """Return (intel, nat) coefficients for global [B] or local [B, T] times.

        Oscillation has N + 0.5 cycles per head, with decreasing intel peaks
        and increasing nat peaks. Neither its coefficients nor their sum are
        normalized. Other strategies retain complementary coefficients.
        """
        if self.strategy != "oscillation":
            intel = self.intel_weight(time)
            return intel, 1.0 - intel

        # Work in float32 and a local half-cycle phase rather than evaluating
        # large trigonometric arguments. Clamp roundoff at the flow endpoints.
        position = time.float().clamp(0.0, 1.0) * (2 * self.cycles + 1)
        interval = position.floor().clamp(max=2 * self.cycles)
        phase = position - interval
        rising = torch.sin((math.pi / 2) * phase).square()
        # sin(pi/2 * (1-phase)) == cos(pi/2 * phase), with an exact zero at 1.
        falling = torch.sin((math.pi / 2) * (1.0 - phase)).square()
        even = interval.remainder(2) == 0
        intel_peak = (self.cycles + 1 - ((interval + 1) / 2).floor()) / (self.cycles + 1)
        nat_peak = ((interval / 2).floor() + 1) / (self.cycles + 1)
        return (
            intel_peak * torch.where(even, falling, rising),
            nat_peak * torch.where(even, rising, falling),
        )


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

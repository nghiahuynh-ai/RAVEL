import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.models.components.sampling import TaperedStepSizeScheduler


@pytest.mark.parametrize(
    "power,numerators,denominator",
    [
        (2, [0, 15, 28, 39, 48, 55, 60, 63, 64], 64),
        (4, [0, 1695, 2800, 3471, 3840, 4015, 4080, 4095, 4096], 4096),
        (2, [0, 31, 60, 87, 112, 135, 156, 175, 192, 207, 220, 231, 240, 247, 252, 255, 256], 256),
    ],
)
def test_tapered_schedule_matches_known_time_grids(power, numerators, denominator):
    expected = torch.tensor(numerators, dtype=torch.float32) / denominator
    times, step_sizes = TaperedStepSizeScheduler(power)(len(numerators) - 1)

    torch.testing.assert_close(times, expected, rtol=0, atol=0)
    torch.testing.assert_close(step_sizes, expected.diff(), rtol=0, atol=0)
    assert torch.all(step_sizes[1:] < step_sizes[:-1])
    assert step_sizes.sum().item() == 1.0


def test_power_one_gives_uniform_steps():
    times, step_sizes = TaperedStepSizeScheduler(1)(8)
    torch.testing.assert_close(times, torch.linspace(0, 1, 9))
    torch.testing.assert_close(step_sizes, torch.full((8,), 1 / 8))


def test_single_step_spans_the_whole_interval():
    times, step_sizes = TaperedStepSizeScheduler(4)(1)
    torch.testing.assert_close(times, torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(step_sizes, torch.tensor([1.0]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_small_final_step_sizes_survive_time_rounding(dtype):
    times, step_sizes = TaperedStepSizeScheduler(4)(128, dtype=dtype)

    assert step_sizes.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert step_sizes[-1].item() == pytest.approx(1 / 128**4)
    assert torch.all(step_sizes > 0)
    assert times[0].item() == 0.0
    assert times[-1].item() == 1.0
    if dtype != torch.float64:
        assert times[-2] == times[-1]  # The explicit final increment must still survive.


@pytest.mark.parametrize("power", [0, -2, 0.5, float("nan"), float("inf")])
def test_invalid_tapered_powers_are_rejected(power):
    with pytest.raises(ValueError, match="sampling_power"):
        TaperedStepSizeScheduler(power)


@pytest.mark.parametrize("n_timesteps", [0, -1, 1.5, True])
def test_invalid_step_counts_are_rejected(n_timesteps):
    with pytest.raises(ValueError, match="positive integer"):
        TaperedStepSizeScheduler()(n_timesteps)


def test_underflowed_step_sizes_are_rejected():
    with pytest.raises(ValueError, match="representable step sizes"):
        TaperedStepSizeScheduler(1000)(8)

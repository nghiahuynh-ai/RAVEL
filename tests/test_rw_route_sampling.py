import argparse
import math
import sys
from pathlib import Path

import lightning
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.cli import add_sampling_arguments, configure_sampling  # noqa: E402
from momovoice.models.components.conditioning import ConditionBranch  # noqa: E402
from momovoice.models.components.sampling import RWRouteSampling  # noqa: E402
from momovoice.models.momovoice import MoMoVoice  # noqa: E402
from test_eawm_pretraining import build_eawm_model  # noqa: E402
from test_rw_route import constant_heads, estimator, route_model  # noqa: E402


ROUTES = [
    {"strategy": "non-blending", "head": "intel"},
    {"strategy": "non-blending", "head": "nat"},
    {"strategy": "constant-blending", "gamma": 0.3},
    {"strategy": "constant-blending", "gamma": 0.0},
    {"strategy": "constant-blending", "gamma": 1.0},
    {"strategy": "hard-switching", "tau": 0.5},
    {"strategy": "linear-blend", "tau": 0.25},
    {"strategy": "exp-blend", "tau": 0.25, "kappa": 3.0},
    {"strategy": "oscillation", "cycles": 0},
    {"strategy": "oscillation", "cycles": 3},
]


def reference_gate(time, options):
    strategy = options["strategy"]
    if strategy == "non-blending":
        return float(options["head"] == "intel")
    if strategy == "constant-blending":
        return options["gamma"]
    tau = options["tau"]
    if strategy == "hard-switching":
        return float(time <= tau)
    if strategy == "linear-blend":
        if time <= tau:
            return 1 - time / (2 * tau)
        return (1 - time) / (2 * (1 - tau))
    return 1 / (1 + math.exp(2 * options["kappa"] * (time - tau)))


def reference_weights(time, options):
    if options["strategy"] != "oscillation":
        intel = reference_gate(time, options)
        return intel, 1 - intel
    # Independently interpolate the plotted peak table with a half-cosine.
    cycles = options["cycles"]
    intel = [1 - j / (2 * (cycles + 1)) if j % 2 == 0 else 0 for j in range(2 * cycles + 2)]
    nat = list(reversed(intel))
    position = time * (2 * cycles + 1)
    j = min(math.floor(position), 2 * cycles)
    fraction = (1 - math.cos(math.pi * (position - j))) / 2
    return tuple(values[j] * (1 - fraction) + values[j + 1] * fraction for values in (intel, nat))


def reference_velocity(time, options):
    intel, nat = reference_weights(time, options)
    return 2 * intel - nat


@pytest.mark.parametrize("cycles", [0, 1, 2, 3, 8])
def test_oscillation_preserves_peak_sequence_endpoints_and_raw_sum(cycles):
    routing = RWRouteSampling(strategy="oscillation", cycles=cycles)
    times = torch.arange(2 * cycles + 2) / (2 * cycles + 1)
    intel, nat = routing.head_weights(times)
    expected_intel, expected_nat = torch.zeros_like(times), torch.zeros_like(times)
    expected_intel[::2] = torch.arange(cycles + 1, 0, -1) / (cycles + 1)
    expected_nat[1::2] = torch.arange(1, cycles + 2) / (cycles + 1)
    torch.testing.assert_close(intel, expected_intel)
    torch.testing.assert_close(nat, expected_nat)
    assert intel[0] == 1 and nat[0] == 0 and intel[-1] == 0 and nat[-1] == 1
    torch.testing.assert_close(intel[1] + nat[1], torch.tensor(1 / (cycles + 1)))
    if cycles:
        assert intel[1] + nat[1] < 1

    times = torch.linspace(0, 1, 501)
    intel, nat = routing.head_weights(times)
    assert torch.all((intel >= 0) & (intel <= 1) & (nat >= 0) & (nat <= 1))
    torch.testing.assert_close(intel, routing.head_weights(1 - times)[1], atol=3e-6, rtol=1e-5)
    # Cycle count changes amplitudes as well as frequency. The exact integral
    # of the sum is (N+1)/(2N+1), not one for N>0.
    torch.testing.assert_close(
        torch.trapezoid(intel + nat, times), torch.tensor((cycles + 1) / (2 * cycles + 1)), atol=1e-5, rtol=0
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(), (1,), (2, 3)])
def test_oscillation_weights_support_scalar_global_local_and_mixed_precision_times(dtype, shape):
    routing = RWRouteSampling(strategy="oscillation", cycles=3)
    times = torch.full(shape, 0.5, dtype=dtype)
    intel, nat = routing.head_weights(times)
    assert intel.shape == nat.shape == times.shape
    assert intel.dtype == nat.dtype == torch.float32
    torch.testing.assert_close(intel, torch.full(shape, 0.25))
    torch.testing.assert_close(nat, torch.full(shape, 0.25))
    torch.testing.assert_close(routing.intel_weight(times), intel)


@pytest.mark.parametrize("options", ROUTES)
def test_head_weight_api_matches_independent_reference(options):
    times = torch.tensor([0, 0.031, 0.13, 0.3, 0.5, 0.79, 0.99, 1])
    actual = RWRouteSampling(**options).head_weights(times)
    expected = torch.tensor([reference_weights(float(time), options) for time in times])
    torch.testing.assert_close(actual[0], expected[:, 0])
    torch.testing.assert_close(actual[1], expected[:, 1])


@pytest.mark.parametrize("local", [False, True])
def test_oscillation_does_not_normalize_coefficients_or_velocity(local):
    model = estimator(local_time_conditioning=local).eval()
    constant_heads(model, 3, 6)
    time = torch.full((1, 4) if local else (1,), 0.5)
    result = model(
        torch.zeros(1, 3, 4), None, time, cond=torch.zeros(1, 4, 4),
        rw_route_sampling={"strategy": "oscillation", "cycles": 3},
    )
    # Both coefficients are 1/4 at the midpoint: 3/4 + 6/4 = 2.25.
    torch.testing.assert_close(result, torch.full_like(result, 2.25))


@pytest.mark.parametrize("tau", [0.2, 0.5, 0.8])
def test_linear_schedule_preserves_endpoints_and_crosses_at_tau(tau):
    routing = RWRouteSampling(strategy="linear-blend", tau=tau)
    times = torch.tensor([0, tau / 2, tau, (1 + tau) / 2, 1])
    torch.testing.assert_close(routing.intel_weight(times), torch.tensor([1, 0.75, 0.5, 0.25, 0]))


@pytest.mark.parametrize("tau", [0.2, 0.5, 0.8])
def test_exponential_crossover_and_original_default(tau):
    times = torch.tensor([tau - 0.1, tau, tau + 0.1])
    weights = RWRouteSampling(tau=tau).intel_weight(times)
    assert weights[0] > 0.5 and weights[1] == 0.5 and weights[2] < 0.5
    torch.testing.assert_close(weights[0] + weights[2], torch.tensor(1.0))
    times = torch.linspace(0, 1, 101)
    torch.testing.assert_close(RWRouteSampling().intel_weight(times), torch.sigmoid(4 * (1 - 2 * times)))
    torch.testing.assert_close(RWRouteSampling(kappa=0, tau=tau).intel_weight(times), torch.full_like(times, 0.5))


@pytest.mark.parametrize("tau", [0.0, 0.25, 1.0])
def test_hard_switch_includes_exact_split_time(tau):
    split = torch.tensor(tau)
    times = torch.stack(
        [torch.nextafter(split, torch.tensor(-math.inf)), split, torch.nextafter(split, torch.tensor(math.inf))]
    )
    torch.testing.assert_close(
        RWRouteSampling(strategy="hard-switching", tau=tau).intel_weight(times), torch.tensor([1.0, 1.0, 0.0])
    )


@pytest.mark.parametrize("options", ROUTES)
@pytest.mark.parametrize("local", [False, True])
def test_each_strategy_uses_actual_global_or_frame_time_and_padding(options, local):
    model = estimator(local_time_conditioning=local).eval()
    constant_heads(model, 2.0, -1.0)
    x, cond, mask = torch.zeros(5, 3, 5), torch.zeros(5, 4, 5), torch.ones(5, 1, 5)
    mask[1, :, 3:] = 0
    times = torch.tensor([0, 0.25, 0.5, 0.75, 1.0])
    expected = torch.tensor([reference_velocity(float(time), options) for time in times])
    if local:
        times = times[None].expand(5, -1)
        expected = expected[None, None]
    else:
        expected = expected[:, None, None]
    actual = model(x, mask, times, cond=cond, rw_route_sampling=options)
    torch.testing.assert_close(actual, (expected * mask).expand_as(x))
    assert model.rw_route_sampling == RWRouteSampling()


@pytest.mark.parametrize("head", ["intel", "nat"])
def test_non_blending_skips_unused_projection_and_its_nonfinite_values(head):
    model = estimator().eval()
    constant_heads(model, 2, -1)
    unused = model.proj_out_quality if head == "intel" else model.proj_out
    with torch.no_grad():
        unused.bias.fill_(float("nan"))
    calls = []
    hook = unused.register_forward_hook(lambda *_: calls.append(1))
    try:
        result = model(
            torch.zeros(1, 3, 4),
            None,
            torch.tensor(0.5),
            cond=torch.zeros(1, 4, 4),
            rw_route_sampling={"strategy": "non-blending", "head": head},
        )
    finally:
        hook.remove()
    assert not calls
    torch.testing.assert_close(result, torch.full_like(result, 2 if head == "intel" else -1))


def test_hard_switch_preserves_flow_time_precision_with_bfloat16_hidden_states():
    model = estimator().to(torch.bfloat16).eval()
    constant_heads(model, 2, -1)
    # Both times round to 0.5 in bf16; head selection must use the solver times.
    actual = model(
        torch.zeros(2, 3, 4, dtype=torch.bfloat16),
        None,
        torch.tensor([0.4999, 0.5001]),
        cond=torch.zeros(2, 4, 4, dtype=torch.bfloat16),
        rw_route_sampling={"strategy": "hard-switching", "tau": 0.5},
    )
    torch.testing.assert_close(actual[0], torch.full_like(actual[0], 2))
    torch.testing.assert_close(actual[1], torch.full_like(actual[1], -1))


def test_direct_chunk_iterator_passes_routing_to_every_window():
    model = route_model("cfm_forcing").eval()
    flow = model.generator
    constant_heads(flow.estimator, 2, -1)
    flow.configure_streaming(
        chunk_duration=2 * 256 / 24000, context_duration=256 / 24000, lookahead_duration=256 / 24000
    )
    chunks = list(
        flow.stream(
            torch.zeros(1, model.frontend.output_channels, 5),
            torch.ones(1, 1, 5),
            2,
            temperature=0,
            rw_route_sampling={"strategy": "non-blending", "head": "nat"},
        )
    )
    torch.testing.assert_close(torch.cat(chunks, dim=-1), -torch.ones(1, 3, 5))


@pytest.mark.parametrize("options", ROUTES)
def test_sampling_defaults_do_not_change_two_head_training_loss(options, monkeypatch):
    model = route_model(rw_route={"enabled": True, **options})
    flow = model.generator
    constant_heads(flow.estimator, 1, -1)
    monkeypatch.setattr(torch, "randn_like", torch.zeros_like)
    loss, _ = flow.compute_loss(
        torch.zeros(2, 3, 4),
        torch.ones(2, 1, 4),
        torch.zeros(2, model.frontend.output_channels, 4),
        sample_weights=torch.ones(2, 2),
    )
    torch.testing.assert_close(loss, torch.tensor(2.0))
    loss.backward()
    torch.testing.assert_close(flow.estimator.proj_out.bias.grad, torch.full((3,), 2 / 3))
    torch.testing.assert_close(flow.estimator.proj_out_quality.bias.grad, torch.full((3,), -2 / 3))


@pytest.mark.parametrize("options", ROUTES)
@pytest.mark.parametrize("mode", ["cfm", "parallel", "streaming"])
@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
def test_all_routes_integrate_correctly_with_cfg_and_streaming(options, mode, scheduler):
    model = route_model("cfm" if mode == "cfm" else "cfm_forcing").eval()
    flow = model.generator
    flow.configure_sampling(scheduler=scheduler, power=2)
    constant_heads(flow.estimator, 2, -1)
    cond, mask = torch.zeros(2, model.frontend.output_channels, 5), torch.ones(2, 1, 5)
    mask[1, :, 3:] = 0
    kwargs = {}
    if mode != "cfm":
        kwargs["generation_mode"] = mode
        flow.configure_streaming(
            chunk_duration=2 * 256 / 24000, context_duration=256 / 24000, lookahead_duration=256 / 24000
        )
    branches = [ConditionBranch(2.0, cond), ConditionBranch(-1.0, cond + 1)]
    actual = flow(cond, mask, 4, temperature=0, guidance=branches, rw_route_sampling=options, **kwargs)
    grid = [0, 0.25, 0.5, 0.75, 1] if scheduler == "uniform" else [0, 7 / 16, 12 / 16, 15 / 16, 1]
    expected = sum((end - start) * reference_velocity(start, options) for start, end in zip(grid, grid[1:]))
    torch.testing.assert_close(actual, (mask * expected).expand_as(actual))


def test_synthesis_and_interleaved_streams_keep_overrides_local():
    model = route_model("cfm_forcing").eval()
    constant_heads(model.generator.estimator, 2, -1)
    model.generator.configure_streaming(chunk_duration=256 / 24000, context_duration=256 / 24000, lookahead_duration=0)
    args = dict(x=torch.tensor([[1, 2, 3]]), x_lengths=torch.tensor([3]), n_timesteps=2, temperature=0)
    intel = {"strategy": "non-blending", "head": "intel"}
    nat = {"strategy": "non-blending", "head": "nat"}
    full = model.synthesise(**args, rw_route_sampling=nat)["mel"]
    torch.testing.assert_close(full, -torch.ones_like(full))
    streams = [model.synthesise_stream(**args, rw_route_sampling=options) for options in (intel, nat)]
    chunks = [[], []]
    for pair in zip(*streams):
        for index, chunk in enumerate(pair):
            chunks[index].append(chunk["mel"])
            torch.testing.assert_close(chunk["mel"], torch.full_like(chunk["mel"], 2 if index == 0 else -1))
    torch.testing.assert_close(torch.cat(chunks[1], dim=-1), full)
    assert model.generator.estimator.rw_route_sampling == RWRouteSampling()


@pytest.mark.parametrize("options", [
    dict(strategy="linear-blend", head="nat", gamma=0.7, tau=0.3, kappa=2.0),
    dict(strategy="oscillation", cycles=2),
])
def test_checkpoint_restores_new_sampling_defaults(tmp_path, options):
    model = route_model(rw_route={"enabled": True, **options})
    checkpoint = tmp_path / "route.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": lightning.__version__,
            "epoch": 0,
            "global_step": 0,
        },
        checkpoint,
    )
    restored = MoMoVoice.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=False)
    assert restored.generator.estimator.rw_route_sampling == RWRouteSampling(**options)


@pytest.mark.parametrize(
    "options",
    [
        {"strategy": "unknown"},
        {"head": "quality"},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"gamma": float("nan")},
        {"tau": float("inf")},
        {"tau": -0.1},
        {"tau": 1.1},
        {"strategy": "linear-blend", "tau": 0},
        {"strategy": "linear-blend", "tau": 1},
        {"kappa": -1},
        {"kappa": float("nan")},
        {"tau": "0.5"},
        {"gamma": True},
        {"cycles": -1},
        {"cycles": 1.5},
        {"cycles": 3.0},
        {"cycles": True},
        {"cycles": "3"},
        {"cycles": float("nan")},
        {"cycles": float("inf")},
        {"stratgey": "non-blending"},
    ],
)
def test_invalid_sampling_options_fail_before_generation(options):
    model = route_model()
    with pytest.raises(ValueError):
        model.generator.estimator.configure_rw_route_sampling(**options)
    assert model.generator.estimator.rw_route_sampling == RWRouteSampling()


def test_explicit_route_selection_rejects_single_head_checkpoint():
    model = build_eawm_model().eval()
    with pytest.raises(ValueError, match="RW-Route"):
        model.generator.estimator.configure_rw_route_sampling(strategy="non-blending", head="intel")


def test_cli_preserves_defaults_and_applies_all_routing_controls():
    parser = argparse.ArgumentParser()
    add_sampling_arguments(parser)
    model = route_model(rw_route={"enabled": True, "strategy": "constant-blending", "gamma": 0.7})
    configure_sampling(model, parser.parse_args([]))
    assert model.generator.estimator.rw_route_sampling.gamma == 0.7
    options = parser.parse_args(
        [
            "--rw-route-strategy",
            "exp-blend",
            "--rw-route-head",
            "nat",
            "--rw-route-gamma",
            "0.8",
            "--rw-route-tau",
            "0.3",
            "--rw-route-kappa",
            "2",
            "--sampling-scheduler",
            "tapered",
        ]
    )
    configure_sampling(model, options)
    assert model.generator.sampling_scheduler == "tapered"
    assert model.generator.estimator.rw_route_sampling == RWRouteSampling(
        strategy="exp-blend",
        head="nat",
        gamma=0.8,
        tau=0.3,
        kappa=2,
    )


def test_metadata_generation_parser_exposes_routing_options():
    from generate_by_metadata import build_argument_parser

    options = build_argument_parser().parse_args(
        [
            "--momovoice-checkpoint",
            "model.ckpt",
            "--output-dir",
            "outputs",
            "--rw-route-strategy",
            "hard-switching",
            "--rw-route-tau",
            "0.7",
        ]
    )
    assert options.rw_route_strategy == "hard-switching" and options.rw_route_tau == 0.7


@pytest.mark.parametrize("cycles", [0, 3])
def test_metadata_cli_configures_oscillation_and_preserves_checkpoint_cycles(cycles):
    from generate_by_metadata import build_argument_parser

    parser = build_argument_parser()
    base = ["--momovoice-checkpoint", "model.ckpt", "--output-dir", "outputs"]
    model = route_model(rw_route={"enabled": True, "strategy": "oscillation", "cycles": 2})
    configure_sampling(model, parser.parse_args(base))
    assert model.generator.estimator.rw_route_sampling.cycles == 2
    options = parser.parse_args(base + ["--rw-route-strategy", "oscillation", "--rw-route-cycles", str(cycles)])
    configure_sampling(model, options)
    assert model.generator.estimator.rw_route_sampling == RWRouteSampling(strategy="oscillation", cycles=cycles)

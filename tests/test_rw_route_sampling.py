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
    expected = torch.tensor([3 * reference_gate(float(time), options) - 1 for time in times])
    if local:
        times = times[None].expand(5, -1)
        expected = expected[None, None]
    else:
        expected = expected[:, None, None]
    actual = model(x, mask, times, cond=cond, rw_route_sampling=options)
    torch.testing.assert_close(actual, (expected * mask).expand_as(x))
    assert model.rw_route_sampling == RWRouteSampling()


@pytest.mark.parametrize("head", ["intel", "nat"])
def test_non_blending_skips_unused_blocks_projection_and_nonfinite_values(head):
    model = estimator(num_intel_layers=1, num_nat_layers=2).eval()
    constant_heads(model, 2, -1)
    unused = model.proj_out_quality if head == "intel" else model.proj_out
    unused_blocks = model.head_blocks["nat" if head == "intel" else "intel"]
    with torch.no_grad():
        unused.bias.fill_(float("nan"))
    calls = []
    hooks = [module.register_forward_hook(lambda *_: calls.append(1)) for module in (*unused_blocks, unused)]
    try:
        result = model(
            torch.zeros(1, 3, 4),
            None,
            torch.tensor(0.5),
            cond=torch.zeros(1, 4, 4),
            rw_route_sampling={"strategy": "non-blending", "head": head},
        )
    finally:
        for hook in hooks:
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
    expected = sum((end - start) * (3 * reference_gate(start, options) - 1) for start, end in zip(grid, grid[1:]))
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


def test_checkpoint_restores_new_sampling_defaults(tmp_path):
    options = dict(strategy="linear-blend", head="nat", gamma=0.7, tau=0.3, kappa=2.0)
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

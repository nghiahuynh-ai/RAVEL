#!/usr/bin/env python3
"""Print parameter counts and weight storage for a model from the Hydra config.

Examples:
    python scripts/print_model_size.py
    python scripts/print_model_size.py experiment=spk00-spk01
"""

import argparse
from pathlib import Path

import hydra
import rootutils
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Instantiate the configured model and print its parameter count and weight size.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Hydra overrides are positional. For example: "
            "python scripts/print_model_size.py experiment=spk00-spk01"
        ),
    )
    parser.add_argument("--config-name", default="train", help="Base config name in configs/. Default: train")
    parser.add_argument("overrides", nargs="*", help="Optional Hydra overrides.")
    return parser.parse_args()


def compose_config(config_name: str, overrides: list[str]) -> DictConfig:
    """Compose the same config tree used by training without creating a run directory."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name=config_name, overrides=overrides)


def module_stats(module):
    parameters = tuple(module.parameters())
    buffers = tuple(module.buffers())
    parameter_count = sum(parameter.numel() for parameter in parameters)
    trainable_count = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in buffers)
    return parameter_count, trainable_count, parameter_bytes, buffer_bytes


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("Unreachable")


def print_model_size(cfg: DictConfig, config_name: str) -> None:
    model = hydra.utils.instantiate(cfg.model)
    parameter_count, trainable_count, parameter_bytes, buffer_bytes = module_stats(model)
    decoder = getattr(model, "decoder", None)
    decoder_estimator = getattr(decoder, "estimator", None)
    decoder_input_proj = getattr(decoder_estimator, "input_proj", None)
    decoder_input_channels = getattr(decoder_input_proj, "in_channels", None)
    decoder_n_spks = getattr(decoder, "n_spks", None)

    print(f"Model: {cfg.model._target_}")
    print(f"Config: {config_name} (n_spks={getattr(model, 'n_spks', 'n/a')})")
    print(f"Parameters: {parameter_count:,} total | {trainable_count:,} trainable")
    print(f"Weight storage: {format_bytes(parameter_bytes)}")
    print(f"Buffers: {format_bytes(buffer_bytes)}")
    print(f"Model state storage: {format_bytes(parameter_bytes + buffer_bytes)}")

    if decoder is not None:
        decoder_conditioning = "disabled" if decoder_n_spks == 1 else "enabled"
        print(
            "Decoder speaker conditioning: "
            f"{decoder_conditioning} (decoder n_spks={decoder_n_spks}, "
            f"input channels={decoder_input_channels})"
        )

    print("\nPer-component parameters:")
    for name, child in model.named_children():
        child_parameter_count, child_trainable_count, child_parameter_bytes, _ = module_stats(child)
        print(
            f"  {name:<16} {child_parameter_count:>12,} total | "
            f"{child_trainable_count:>12,} trainable | {format_bytes(child_parameter_bytes):>10}"
        )


def main():
    args = parse_args()
    cfg = compose_config(args.config_name, args.overrides)
    print_model_size(cfg, args.config_name)


if __name__ == "__main__":
    main()

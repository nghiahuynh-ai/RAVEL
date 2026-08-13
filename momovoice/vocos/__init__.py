"""Vendored Vocos implementation and local checkpoint helpers."""

from pathlib import Path

import torch

from momovoice.vocos.pretrained import Vocos

__version__ = "0.1.0"
VOCOS_ROOT = Path(__file__).resolve().parent
DEFAULT_VOCOS_CONFIG = VOCOS_ROOT / "configs" / "vocos-mel-24khz.yaml"
DEFAULT_VOCOS_CHECKPOINT = VOCOS_ROOT / "checkpoints" / "pytorch_model.bin"


def load_vocos(
    checkpoint_path: str | Path,
    config_path: str | Path = DEFAULT_VOCOS_CONFIG,
    device: str = "cpu",
) -> Vocos:
    """Construct vendored Vocos and load weights from local files only."""
    checkpoint_path = Path(checkpoint_path)
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Vocos config not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Vocos checkpoint not found: {checkpoint_path}")

    model = Vocos.from_hparams(str(config_path))
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = state_dict.get("state_dict", state_dict) if isinstance(state_dict, dict) else state_dict
    if not isinstance(state_dict, dict):
        raise ValueError("Vocos checkpoint must contain a state dictionary.")
    model.load_state_dict(
        {key.removeprefix("model."): value for key, value in state_dict.items()},
        strict=True,
    )
    return model.eval().to(device)


@torch.inference_mode()
def decode(mel: torch.Tensor, vocoder: Vocos) -> torch.Tensor:
    """Decode mel-spectrogram features with Vocos."""
    return vocoder.decode(mel)

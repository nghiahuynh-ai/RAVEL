import argparse
import random
from pathlib import Path

import numpy as np
import torch
from lightning import LightningModule

from momovoice.cli import load_momovoice
from momovoice.vocos import DEFAULT_VOCOS_CONFIG, load_vocos

DEFAULT_OPSET = 15

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class MoMoVoiceWithVocoder(LightningModule):
    def __init__(self, momovoice, vocoder):
        super().__init__()
        self.momovoice = momovoice
        self.vocoder = vocoder

    def forward(self, x, x_lengths, scales, spks=None):
        mel, mel_lengths = self.momovoice(x, x_lengths, scales, spks)
        wavs = self.vocoder.decode(mel)
        lengths = mel_lengths * 256
        return wavs.squeeze(1), lengths


def get_exportable_module(momovoice, vocoder, n_timesteps):
    """
    Return an appropriate `LighteningModule` and output-node names
    based on whether the vocoder is embedded in  the final graph
    """

    def onnx_forward_func(x, x_lengths, scales, spks=None):
        """
        Custom forward function for accepting
        scaler parameters as tensors
        """
        # Extract scaler parameters from tensors
        temperature = scales[0]
        length_scale = scales[1]
        output = momovoice.synthesise(x, x_lengths, n_timesteps, temperature, spks, length_scale)
        return output["mel"], output["mel_lengths"]

    # Monkey-patch MoMoVoice's forward function
    momovoice.forward = onnx_forward_func

    if vocoder is None:
        model, output_names = momovoice, ["mel", "mel_lengths"]
    else:
        model = MoMoVoiceWithVocoder(momovoice, vocoder)
        output_names = ["wav", "wav_lengths"]
    return model, output_names


def get_inputs(is_multi_speaker):
    """
    Create dummy inputs for tracing
    """
    dummy_input_length = 50
    x = torch.randint(low=0, high=20, size=(1, dummy_input_length), dtype=torch.long)
    x_lengths = torch.LongTensor([dummy_input_length])

    # Scales
    temperature = 0.667
    length_scale = 1.0
    scales = torch.Tensor([temperature, length_scale])

    model_inputs = [x, x_lengths, scales]
    input_names = [
        "x",
        "x_lengths",
        "scales",
    ]

    if is_multi_speaker:
        spks = torch.LongTensor([1])
        model_inputs.append(spks)
        input_names.append("spks")

    return tuple(model_inputs), input_names


def main():
    parser = argparse.ArgumentParser(description="Export 🍵 MoMoVoice to ONNX")

    parser.add_argument(
        "checkpoint_path",
        type=str,
        help="Path to the model checkpoint",
    )
    parser.add_argument("output", type=str, help="Path to output `.onnx` file")
    parser.add_argument(
        "--n-timesteps", type=int, default=5, help="Number of steps to use for reverse diffusion in generator (default 5)"
    )
    parser.add_argument(
        "--embed-vocos",
        action="store_true",
        help="Embed Vocos in the exported ONNX graph.",
    )
    parser.add_argument("--vocos-checkpoint", help="Path to local Vocos weights for --embed-vocos.")
    parser.add_argument("--vocos-config", default=DEFAULT_VOCOS_CONFIG, help="Path to local Vocos configuration.")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET, help="ONNX opset version to use (default 15")

    args = parser.parse_args()

    print(f"[🍵] Loading MoMoVoice checkpoint from {args.checkpoint_path}")
    print(f"Setting n_timesteps to {args.n_timesteps}")

    checkpoint_path = Path(args.checkpoint_path)
    momovoice = load_momovoice(checkpoint_path.stem, checkpoint_path, "cpu")

    if args.embed_vocos and not args.vocos_checkpoint:
        parser.error("--embed-vocos requires --vocos-checkpoint.")
    vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, "cpu") if args.embed_vocos else None

    is_multi_speaker = momovoice.n_spks > 1

    dummy_input, input_names = get_inputs(is_multi_speaker)
    model, output_names = get_exportable_module(momovoice, vocoder, args.n_timesteps)

    # Set dynamic shape for inputs/outputs
    dynamic_axes = {
        "x": {0: "batch_size", 1: "time"},
        "x_lengths": {0: "batch_size"},
    }

    if vocoder is None:
        dynamic_axes.update(
            {
                "mel": {0: "batch_size", 2: "time"},
                "mel_lengths": {0: "batch_size"},
            }
        )
    else:
        print("Embedding the vocoder in the ONNX graph")
        dynamic_axes.update(
            {
                "wav": {0: "batch_size", 1: "time"},
                "wav_lengths": {0: "batch_size"},
            }
        )

    if is_multi_speaker:
        dynamic_axes["spks"] = {0: "batch_size"}

    # Create the output directory (if not exists)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    model.to_onnx(
        args.output,
        dummy_input,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        export_params=True,
        do_constant_folding=True,
    )
    print(f"[🍵] ONNX model exported to  {args.output}")


if __name__ == "__main__":
    main()

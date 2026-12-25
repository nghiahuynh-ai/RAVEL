"""Command-line synthesis with MoMoVoice and Vocos."""

import argparse
import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from momovoice.data.filelist import load_speaker_vector as load_speaker_vector_file
from momovoice.data.filelist import load_style_vector as load_style_vector_file
from momovoice.models.momovoice import MoMoVoice
from momovoice.models.components.sampling import RW_ROUTE_STRATEGIES
from momovoice.text import sequence_to_text, text_to_sequence
from momovoice.utils.utils import intersperse
from momovoice.utils.generation_metrics import report_cgl, report_ttfc
from momovoice.vocos import DEFAULT_VOCOS_CONFIG, decode, load_vocos


SAMPLE_RATE = 24000


def add_sampling_arguments(parser):
    parser.add_argument(
        "--sampling-scheduler",
        choices=("uniform", "tapered"),
        default=None,
        help="Euler step-size schedule; checkpoint setting or uniform by default.",
    )
    parser.add_argument(
        "--sampling-power",
        type=float,
        default=None,
        help="Tapered step-size exponent p >= 1; checkpoint setting or 2 by default.",
    )
    parser.add_argument(
        "--rw-route-strategy", choices=RW_ROUTE_STRATEGIES, default=None,
        help="RW-Route velocity selection; uses checkpoint settings (legacy: exp-blend) when omitted.",
    )
    parser.add_argument(
        "--rw-route-head", choices=("intel", "nat"), default=None,
        help="Head used by non-blending: intel (WER) or nat (MOS).",
    )
    parser.add_argument(
        "--rw-route-gamma", type=float, default=None,
        help="constant-blending intel ratio in [0,1]: gamma*intel + (1-gamma)*nat.",
    )
    parser.add_argument(
        "--rw-route-tau", type=float, default=None,
        help="Flow-time split/crossover in [0,1], strictly (0,1) for linear-blend; default 0.5.",
    )
    parser.add_argument(
        "--rw-route-kappa", type=float, default=None,
        help="exp-blend sharpness, finite and >=0; default 4. Zero gives 50/50 mixing.",
    )
    for head in ("intel", "nat"):
        parser.add_argument(
            f"--rw-route-{head}-scale", type=float, default=None,
            help=f"Independent {head} correction strength with --rw-route-strategy residual (default 0).",
        )


def configure_sampling(model, args):
    scheduler = getattr(args, "sampling_scheduler", None)
    power = getattr(args, "sampling_power", None)
    if scheduler is not None or power is not None:
        model.generator.configure_sampling(scheduler=scheduler, power=power)
    routing = {
        key: value for key in ("strategy", "head", "gamma", "tau", "kappa", "intel_scale", "nat_scale")
        if (value := getattr(args, f"rw_route_{key}", None)) is not None
    }
    if routing:
        model.generator.estimator.configure_rw_route_sampling(**routing)


def add_streaming_arguments(parser):
    for name, default in (("chunk", 0.64), ("context", 0.32), ("lookahead", 0.32)):
        parser.add_argument(
            f"--streaming-{name}-duration",
            type=float,
            default=None,
            help=f"Streaming {name} duration in seconds; checkpoint setting or {default} by default.",
        )


def configure_streaming(model, args):
    durations = {
        f"{name}_duration": getattr(args, f"streaming_{name}_duration", None)
        for name in ("chunk", "context", "lookahead")
    }
    if any(value is not None for value in durations.values()):
        if not hasattr(model.generator, "configure_streaming"):
            raise ValueError("Streaming window options require a CFM-Forcing checkpoint.")
        model.generator.configure_streaming(**durations)


def get_device(args=None):
    if getattr(args, "cpu", False):
        return "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def plot_spectrogram_to_numpy(spectrogram, filename):
    fig, ax = plt.subplots(figsize=(12, 3))
    image = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(image, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.title("Synthesised Mel-Spectrogram")
    fig.savefig(filename)
    plt.close(fig)


def process_text(index: int, text: str, device: torch.device):
    print(f"[{index}] - Input text: {text}")
    sequence, _ = text_to_sequence(text, lang="en", cleaner_names=["english_cleaners2"])
    x = torch.tensor(intersperse(sequence, 0), dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    x_phones = sequence_to_text(x.squeeze(0).tolist())
    print(f"[{index}] - Phonetised text: {x_phones[1::2]}")
    return {"x_orig": text, "x": x, "x_lengths": x_lengths, "x_phones": x_phones}


def load_momovoice(model_name, checkpoint_path, device):
    del model_name
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"MoMoVoice checkpoint not found: {checkpoint_path}")
    model = MoMoVoice.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        weights_only=False,
        vocoder="vocos",
        sample_rate=SAMPLE_RATE,
    )
    return model.eval()


def load_condition_vector(path, device, expected_dim, name, loader):
    if expected_dim == 0:
        if path is not None:
            raise ValueError(f"This checkpoint was configured without {name}-vector conditioning.")
        return None
    if path is None:
        raise ValueError(f"--{name}-vector is required for this checkpoint.")

    vector = loader(path)
    if vector.shape[0] != expected_dim:
        raise ValueError(f"Expected a {name} vector with shape ({expected_dim},), got {tuple(vector.shape)} in {path}.")
    return vector.unsqueeze(0).to(device)


def load_speaker_vector(path, device, expected_dim):
    return load_condition_vector(path, device, expected_dim, "speaker", load_speaker_vector_file)


def load_style_vector(path, device, expected_dim):
    return load_condition_vector(path, device, expected_dim, "style", load_style_vector_file)


def to_waveform(mel, vocoder):
    return decode(mel, vocoder).cpu().squeeze()


def save_to_folder(filename: str, output: dict, folder: str):
    folder_path = Path(folder)
    folder_path.mkdir(exist_ok=True, parents=True)
    plot_spectrogram_to_numpy(np.array(output["mel"].squeeze().float().cpu()), folder_path / f"{filename}.png")
    np.save(folder_path / filename, output["mel"].cpu().numpy())
    location = folder_path / f"{filename}.wav"
    sf.write(location, output["waveform"], SAMPLE_RATE, "PCM_24")
    return location.resolve()


def _texts(args):
    if args.text:
        return [args.text]
    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    raise ValueError("Provide --text or --file.")


@torch.inference_mode()
def cli():
    parser = argparse.ArgumentParser(description="🍵 MoMoVoice synthesis with Vocos")
    parser.add_argument("--checkpoint-path", required=True, help="Path to a MoMoVoice checkpoint.")
    parser.add_argument("--vocos-checkpoint", required=True, help="Path to local Vocos weights.")
    parser.add_argument("--vocos-config", default=DEFAULT_VOCOS_CONFIG, help="Path to local Vocos configuration.")
    parser.add_argument("--text", help="Text to synthesize.")
    parser.add_argument("--file", help="Text file to synthesize, one utterance per line.")
    parser.add_argument("--speaker-vector", help="Path to a .npy speaker vector.")
    parser.add_argument("--style-vector", help="Path to a .npy style vector.")
    parser.add_argument("--temperature", type=float, default=0.667, help="Sampling temperature.")
    parser.add_argument(
        "--spk-guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale on the speaker condition; 1.0 disables it.",
    )
    parser.add_argument(
        "--style-guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale on the style condition; 1.0 disables it.",
    )
    parser.add_argument("--speaking-rate", type=float, default=1.0, help="Length scale; larger values speak slower.")
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
        help="Generator schedule steps; for CFM-Forcing, global rows in parallel mode or steps per chunk in streaming mode.",
    )
    parser.add_argument(
        "--generation-mode",
        choices=("parallel", "streaming"),
        default=None,
        help="CFM-Forcing schedule; defaults to the checkpoint configuration.",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    add_sampling_arguments(parser)
    add_streaming_arguments(parser)
    parser.add_argument("--output-folder", default=".", help="Directory for WAV and mel outputs.")
    args = parser.parse_args()

    if args.temperature < 0 or args.steps <= 0 or args.speaking_rate <= 0:
        raise ValueError("Temperature must be non-negative; steps and speaking rate must be positive.")

    device = get_device(args)
    model = load_momovoice("checkpoint", args.checkpoint_path, device)
    configure_sampling(model, args)
    configure_streaming(model, args)
    vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, device)
    speaker_vector = load_speaker_vector(args.speaker_vector, device, model.spk_emb_dim)
    style_vector = load_style_vector(args.style_vector, device, model.style_emb_dim)

    for index, text in enumerate(_texts(args)):
        processed = process_text(index, text, device)
        started_at = dt.datetime.now()
        output = model.synthesise(
            processed["x"],
            processed["x_lengths"],
            n_timesteps=args.steps,
            temperature=args.temperature,
            spk_vectors=speaker_vector,
            style_vectors=style_vector,
            length_scale=args.speaking_rate,
            generation_mode=args.generation_mode,
            spk_guidance_scale=args.spk_guidance_scale,
            style_guidance_scale=args.style_guidance_scale,
        )
        output["waveform"] = to_waveform(output["mel"], vocoder)
        location = save_to_folder(f"utterance_{index:03d}", output, args.output_folder)
        elapsed = (dt.datetime.now() - started_at).total_seconds()
        print(f"[{index}] Saved {location} ({elapsed:.2f}s)")
        report_cgl(output.get("cgl_ms", []))
        report_ttfc([output["ttfc_ms"]] if "ttfc_ms" in output else [])


if __name__ == "__main__":
    cli()

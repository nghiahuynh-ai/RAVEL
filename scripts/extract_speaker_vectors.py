"""Extract w2v-BERT 2.0 speaker vectors for a MoMoVoice filelist."""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.vector_extraction import pending_entries, save_vector


def add_w2v_sv_import_paths(repository_path):
    repository_path = Path(repository_path).expanduser().resolve()
    required_paths = (
        repository_path,
        repository_path / "recipes" / "DeepASV",
        repository_path / "deeplab" / "pretrained" / "audio2vector" / "module" / "transformers" / "src",
    )
    missing_paths = [path for path in required_paths if not path.exists()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Invalid w2v-BERT-2.0_SV repository path. Missing: {missing}")

    for path in reversed(required_paths):
        path_string = str(path)
        if path_string not in sys.path:
            sys.path.insert(0, path_string)


def load_speaker_model(repository_path, checkpoint_path, config_path, device):
    add_w2v_sv_import_paths(repository_path)
    from deeplab.utils.fileio import read_hyperyaml

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hparams = read_hyperyaml(config_path)
    modules = hparams["modules"]
    if "spk_model" not in modules or "spk_model" not in checkpoint["modules"]:
        raise KeyError("The w2v-BERT checkpoint and config must define modules.spk_model.")

    model = modules["spk_model"]
    expected_state = model.state_dict()
    checkpoint_state = checkpoint["modules"]["spk_model"]
    matched_state = {
        name: value
        for name, value in checkpoint_state.items()
        if name in expected_state and value.shape == expected_state[name].shape
    }
    if not matched_state:
        raise ValueError("No speaker-model weights from the checkpoint match the supplied configuration.")
    model.load_state_dict(matched_state, strict=False)
    model.eval().to(device)

    sample_rate = int(hparams.get("sample_rate", 16000))
    max_duration = hparams.get("max_valid_dur")
    max_samples = int(float(max_duration) * sample_rate) if max_duration is not None else None
    return model, sample_rate, max_samples


def load_audio(audio_path, sample_rate, max_samples):
    signal, source_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    signal = signal[:, 0]
    if source_rate != sample_rate:
        # Stands in for the w2v-BERT recipe's sox chain (remix 1 + lowpass + rate); soxr
        # anti-aliases internally, and torchaudio no longer ships the sox extension.
        signal = soxr.resample(signal, source_rate, sample_rate, quality="HQ")
    signal = np.ascontiguousarray(signal, dtype=np.float32)
    if max_samples is not None:
        signal = signal[:max_samples]
    if signal.size == 0:
        raise ValueError(f"Audio is empty: {audio_path}")
    return torch.from_numpy(signal)


def batches(items, batch_size):
    """Yield consecutive batches without materialising a second copy of ``items``."""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filelist", required=True, help="Metadata: audio|speaker.npy|style.npy|text")
    parser.add_argument(
        "--repository-path",
        required=True,
        help="Path to a clone of ZXHY-82/w2v-BERT-2.0_SV.",
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a downloaded w2v-BERT-2.0_SV .pth checkpoint.")
    parser.add_argument(
        "--config",
        help="Matching training YAML. Defaults to train.yaml next to --checkpoint.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=1,
        help="Number of audio files to embed per model call (default: 1).",
    )
    output_policy = parser.add_mutually_exclusive_group()
    output_policy.add_argument(
        "--skip-existing",
        dest="overwrite",
        action="store_false",
        help="Skip existing speaker-vector files (default).",
    )
    output_policy.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        help="Replace existing speaker-vector files.",
    )
    parser.set_defaults(overwrite=False)
    args = parser.parse_args()

    entries = pending_entries(args.filelist, vector_field=1, overwrite=args.overwrite)
    if not entries:
        print("All speaker-vector files already exist.")
        return

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Speaker checkpoint not found: {checkpoint_path}")
    config_path = Path(args.config).expanduser().resolve() if args.config else checkpoint_path.with_name("train.yaml")
    if not config_path.is_file():
        raise FileNotFoundError(f"Speaker-model config not found: {config_path}")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    model, sample_rate, max_samples = load_speaker_model(
        args.repository_path,
        checkpoint_path,
        config_path,
        device,
    )
    with torch.inference_mode():
        for batch in tqdm(
            batches(entries, args.batch_size),
            total=(len(entries) + args.batch_size - 1) // args.batch_size,
            desc="Extracting speaker vectors",
            unit="batch",
        ):
            audio = pad_sequence(
                [load_audio(audio_path, sample_rate, max_samples) for audio_path, *_ in batch],
                batch_first=True,
            )
            vectors = model(audio)
            if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                raise ValueError(
                    "Speaker model must return one two-dimensional embedding tensor per input batch; "
                    f"got {tuple(vectors.shape)} for a batch of {len(batch)} files."
                )
            for vector, (_, speaker_vector_path, _, _) in zip(vectors, batch):
                save_vector(vector.float().cpu().numpy(), speaker_vector_path)


if __name__ == "__main__":
    main()

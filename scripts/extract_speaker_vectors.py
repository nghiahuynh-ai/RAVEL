"""Extract w2v-BERT 2.0 speaker vectors for a MoMoVoice filelist."""

import argparse
import sys
from contextlib import contextmanager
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

from scripts.vector_extraction import (
    add_common_arguments,
    autocast_for,
    extract_vectors,
    peek,
    pending_entries,
    resolve_device,
)


def w2v_sv_import_paths(repository_path):
    """Return the checkout directories that have to be importable, outermost last."""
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
    return required_paths


@contextmanager
def w2v_sv_imports(repository_path):
    """Make the checkout importable, then leave the process as it was found.

    The checkout carries its own patched Transformers 4.57 and imports it under the
    plain ``transformers`` name, so it can only be loaded by shadowing whatever
    Transformers is installed. Leaving that shadow behind breaks every later model
    load in the same process - CLSP, in ``generate.py``, is built by an installed
    Transformers 5 and dies inside the bundled copy's Hub calls - so the path
    entries, the ``transformers`` modules, and the two-argument
    ``torch.nn.Module.smart_apply`` that the bundled copy monkeypatches onto a torch
    global are all put back on the way out. The constructed speaker model keeps
    working afterwards because it holds direct references to the classes it was
    built from.
    """
    required_paths = w2v_sv_import_paths(repository_path)
    added_paths = []
    for path in reversed(required_paths):
        path_string = str(path)
        if path_string not in sys.path:
            sys.path.insert(0, path_string)
            added_paths.append(path_string)

    shadowed_transformers = {
        name: module
        for name, module in sys.modules.items()
        if name == "transformers" or name.startswith("transformers.")
    }
    for name in shadowed_transformers:
        del sys.modules[name]
    # Read the class attribute rather than getattr: an inherited or previously
    # restored value must not be mistaken for one this block installed.
    unset = object()
    shadowed_smart_apply = vars(torch.nn.Module).get("smart_apply", unset)

    try:
        yield
    finally:
        for name in list(sys.modules):
            if name == "transformers" or name.startswith("transformers."):
                del sys.modules[name]
        sys.modules.update(shadowed_transformers)
        for path_string in added_paths:
            if path_string in sys.path:
                sys.path.remove(path_string)
        if shadowed_smart_apply is unset:
            if "smart_apply" in vars(torch.nn.Module):
                del torch.nn.Module.smart_apply
        else:
            torch.nn.Module.smart_apply = shadowed_smart_apply


def load_speaker_model(repository_path, checkpoint_path, config_path, device):
    with w2v_sv_imports(repository_path):
        return _load_speaker_model(checkpoint_path, config_path, device)


def _load_speaker_model(checkpoint_path, config_path, device):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    add_common_arguments(parser, "speaker")
    args = parser.parse_args()

    first, entries = peek(
        pending_entries(args.filelist, vector_field=1, overwrite=args.overwrite, shard=args.shard)
    )
    if first is None:
        print("All speaker-vector files already exist." if args.shard == (0, 1)
              else f"All speaker-vector files for shard {args.shard[0]}/{args.shard[1]} already exist.")
        return

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Speaker checkpoint not found: {checkpoint_path}")
    config_path = Path(args.config).expanduser().resolve() if args.config else checkpoint_path.with_name("train.yaml")
    if not config_path.is_file():
        raise FileNotFoundError(f"Speaker-model config not found: {config_path}")

    device = resolve_device(args.device)
    model, sample_rate, max_samples = load_speaker_model(
        args.repository_path,
        checkpoint_path,
        config_path,
        device,
    )

    def embed(audio_samples):
        # The model runs its own feature extraction on CPU, so handing it a device
        # tensor makes it copy back: 474 ms/batch of 8 against 280 ms for CPU input.
        with autocast_for(args.precision, device):
            return model(pad_sequence(audio_samples, batch_first=True))

    with torch.inference_mode():
        skipped = extract_vectors(
            entries,
            lambda audio_path: load_audio(audio_path, sample_rate, max_samples),
            embed,
            vector_field=1,
            description="Extracting speaker vectors",
            model_name="Speaker model",
            batch_size=args.batch_size,
        )

    if skipped:
        print(f"Skipped {skipped} file(s) whose audio could not be read; re-run to pick them up.")


if __name__ == "__main__":
    main()

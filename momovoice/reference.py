"""MoMoVoice prompt conditioning, using the same audio encoders as generate.py on main."""

import io
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np


class ReferenceAudioError(ValueError):
    """An actionable error safe to return to the submitting client."""


def decode_reference(data, max_seconds):
    import soundfile as sf

    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            if source.format not in ("WAV", "WAVEX", "FLAC", "MP3"):
                raise ReferenceAudioError("Choose a WAV, FLAC or MP3 reference clip.")
            rate = source.samplerate
            if source.channels not in (1, 2) or not 8000 <= rate <= 96000:
                raise ReferenceAudioError("Use mono or stereo audio sampled at 8–96 kHz.")
            # Bound the decoded allocation independently of file size and header metadata.
            samples = source.read(rate * max_seconds + 1, dtype="float32", always_2d=True)
    except (sf.SoundFileError, OSError) as error:
        raise ReferenceAudioError("Could not read reference audio. Choose a WAV, FLAC or MP3 file.") from error
    if not rate <= len(samples) <= rate * max_seconds:
        raise ReferenceAudioError(f"Reference audio must be between 1 and {max_seconds} seconds.")
    if not np.isfinite(samples).all() or not samples[:, 0].any() or not samples.mean(axis=1).any():
        raise ReferenceAudioError("Reference audio is silent or invalid. Choose a clear speech clip.")
    return samples, rate


@lru_cache(maxsize=1)
def load_speaker(repository, checkpoint, config, device):
    """Load the trusted w2v-BERT-2.0_SV recipe inside the dedicated encoder process."""
    import torch

    repository = Path(repository).expanduser().resolve()
    checkpoint = Path(checkpoint or repository / "model_lmft_0.14.pth").expanduser()
    config = Path(config or repository / "s3.yaml").expanduser()
    if not checkpoint.is_file() or not config.is_file():
        raise ReferenceAudioError("Reference encoders are not configured on this server. Choose a preset voice.")

    # The recipe ships a patched Transformers and modifies torch.nn.Module. Restore
    # both before importing CLSP, which uses the installed Transformers package.
    paths = sys.path.copy()
    modules = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "transformers"}
    smart_apply = vars(torch.nn.Module).get("smart_apply")
    try:
        for name in modules:
            del sys.modules[name]
        sys.path[:0] = [
            str(repository),
            str(repository / "recipes/DeepASV"),
            str(repository / "deeplab/pretrained/audio2vector/module/transformers/src"),
        ]
        from deeplab.utils.fileio import read_hyperyaml

        params = read_hyperyaml(config)
        model = params["modules"]["spk_model"]
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["modules"]["spk_model"]
        missing, _ = model.load_state_dict(weights, strict=False)
        if set(missing).intersection(dict(model.named_parameters())):
            raise ValueError("Speaker checkpoint does not match the encoder configuration")
    finally:
        sys.path[:] = paths
        for name in list(sys.modules):
            if name.split(".")[0] == "transformers":
                del sys.modules[name]
        sys.modules.update(modules)
        if smart_apply is not None:
            torch.nn.Module.smart_apply = smart_apply
        elif "smart_apply" in vars(torch.nn.Module):
            del torch.nn.Module.smart_apply
    rate = int(params.get("sample_rate", 16000))
    duration = params.get("max_valid_dur")
    return model.eval().to(device), rate, int(rate * float(duration)) if duration else None


@lru_cache(maxsize=1)
def load_style(model_id, device):
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import (
        get_cached_module_file,
        get_class_from_dynamic_module,
    )
    from transformers.utils import cached_file

    # Pin the default remote code. Operators can also supply a trusted local snapshot.
    revision = "30355ce67960e4cc1562e4e5fa154baf86a21430" if model_id == "yfyeung/CLSP" else None
    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    if (Path(model_id) / "zipformer2.py").is_file():
        # Transformers 4.57 only caches direct imports for local snapshots.
        get_cached_module_file(model_id, "zipformer2.py")
    model_class = get_class_from_dynamic_module(config.auto_map["AutoModel"], model_id, revision=revision)
    # CLSP builds positional caches outside its state dict. Avoid meta-device construction.
    model = model_class(config)
    model.load_state_dict(load_file(cached_file(model_id, "model.safetensors", revision=revision)))
    return model.eval().to(device)


def encode_reference(data, config, max_seconds):
    """Return unnormalized float32 speaker and style vectors from the same clip."""
    samples, rate = decode_reference(data, max_seconds)
    import soxr
    import torch
    import torchaudio

    device = config.reference_device
    speaker, speaker_rate, limit = load_speaker(
        config.speaker_repository, config.speaker_encoder_checkpoint, config.speaker_encoder_config, device
    )
    style = load_style(config.clsp_model_id, device)
    # The speaker recipe uses channel one and extracts features on the CPU.
    first = np.ascontiguousarray(samples[:, 0])
    if rate != speaker_rate:
        first = soxr.resample(first, rate, speaker_rate, quality="HQ")
    mono = torch.from_numpy(samples.mean(axis=1))
    if rate != 16000:
        # A nearly coprime user-supplied rate would make torchaudio allocate a huge sinc kernel.
        if rate // math.gcd(rate, 16000) > 512:
            mono = torch.from_numpy(soxr.resample(mono.numpy(), rate, 16000, quality="HQ"))
        else:
            mono = torchaudio.functional.resample(mono, rate, 16000)
    with torch.inference_mode():
        spk = speaker(torch.from_numpy(first[:limit])[None])
        embedding, _, _ = style(
            audio=mono[None].to(device),
            audio_lens=torch.tensor([mono.numel()], device=device),
            freeze_audio_encoder=True,
        )
        return spk.float().cpu().numpy(), embedding.float().cpu().numpy()

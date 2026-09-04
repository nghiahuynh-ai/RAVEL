"""Extract CLSP style vectors for a MoMoVoice filelist."""

import argparse
import sys
import warnings
from pathlib import Path

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm


# Both of these re-fire on every clip and shred the progress bar over a long filelist.
# torchaudio.load's TorchCodec notice only concerns parameters we never pass, and the
# torch.cuda.amp deprecations come from CLSP's remote code, which we cannot edit.
warnings.filterwarnings(
    "ignore",
    message=r"In 2\.9, this function's implementation will be changed",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.cuda\.amp\.\w+",
    category=FutureWarning,
)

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


def load_clsp_model(model_id, device):
    """Build the CLSP remote-code model without transformers' meta-device loader.

    The published CLSP code predates transformers v5: `CLSPModel.__init__` never calls
    `post_init()` (so `all_tied_weights_keys` is missing), and the zipformer's positional
    encoding caches `pe` as a plain attribute, which `from_pretrained` leaves on the meta
    device. Instantiating the class directly and loading the checkpoint by hand avoids both.
    """
    try:
        from safetensors.torch import load_file
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.utils import cached_file
    except ImportError as error:
        message = "CLSP extraction requires transformers. Install it with `pip install transformers`."
        raise ImportError(message) from error

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    class_reference = getattr(config, "auto_map", {}).get("AutoModel")
    if class_reference is None:
        raise ValueError(f"{model_id} does not declare auto_map.AutoModel; it is not a CLSP model.")

    model_class = get_class_from_dynamic_module(class_reference, model_id)
    model = model_class(config)
    model.load_state_dict(load_file(cached_file(model_id, "model.safetensors")), strict=True)
    return model.eval().to(device)


def load_audio(audio_path, sample_rate):
    waveform, source_sample_rate = torchaudio.load(audio_path)
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_sample_rate, sample_rate)
    if waveform.shape[-1] == 0:
        raise ValueError(f"Audio is empty: {audio_path}")
    return waveform.squeeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="yfyeung/CLSP", help="Hugging Face model ID or local CLSP model path.")
    add_common_arguments(parser, "style")
    args = parser.parse_args()

    device = resolve_device(args.device)

    first, entries = peek(
        pending_entries(args.filelist, vector_field=2, overwrite=args.overwrite, shard=args.shard)
    )
    if first is None:
        print("All style-vector files already exist." if args.shard == (0, 1)
              else f"All style-vector files for shard {args.shard[0]}/{args.shard[1]} already exist.")
        return

    model = load_clsp_model(args.model_id, device)

    def embed(audio_samples):
        audio_lens = torch.tensor([audio.shape[-1] for audio in audio_samples], device=device)
        audio = pad_sequence(audio_samples, batch_first=True).to(device)
        # freeze_audio_encoder skips the encoder's torch.set_grad_enabled(True), which
        # would otherwise try to save inference-mode tensors for backward.
        with autocast_for(args.precision, device):
            audio_embedding, _, _ = model(audio=audio, audio_lens=audio_lens, freeze_audio_encoder=True)
        return audio_embedding

    with torch.inference_mode():
        skipped = extract_vectors(
            entries,
            lambda audio_path: load_audio(audio_path, 16000),
            embed,
            vector_field=2,
            description="Extracting style vectors",
            model_name="CLSP",
            batch_size=args.batch_size,
        )

    if skipped:
        print(f"Skipped {skipped} file(s) whose audio could not be read; re-run to pick them up.")


if __name__ == "__main__":
    main()

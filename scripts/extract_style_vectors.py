"""Extract CLSP style vectors for a MoMoVoice filelist."""

import argparse
import sys
from pathlib import Path

import torch
import torchaudio
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.vector_extraction import pending_entries, save_vector


def load_audio(audio_path, sample_rate, device):
    waveform, source_sample_rate = torchaudio.load(audio_path)
    waveform = waveform.mean(dim=0, keepdim=True)
    if source_sample_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_sample_rate, sample_rate)
    if waveform.shape[-1] == 0:
        raise ValueError(f"Audio is empty: {audio_path}")
    return waveform.to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filelist", required=True, help="Metadata: audio|speaker.npy|style.npy|text")
    parser.add_argument("--model-id", default="yfyeung/CLSP", help="Hugging Face model ID or local CLSP model path.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing style-vector files.")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    entries = pending_entries(args.filelist, vector_field=2, overwrite=args.overwrite)
    if not entries:
        print("All style-vector files already exist.")
        return

    try:
        from transformers import AutoModel
    except ImportError as error:
        message = "CLSP extraction requires transformers. Install it with `pip install transformers`."
        raise ImportError(message) from error

    model = AutoModel.from_pretrained(args.model_id, trust_remote_code=True).eval().to(device)
    with torch.inference_mode():
        for audio_path, _, style_vector_path, _ in tqdm(entries, desc="Extracting style vectors"):
            audio = load_audio(audio_path, 16000, device)
            audio_lens = torch.tensor([audio.shape[-1]], device=device)
            audio_embedding, _, _ = model(audio=audio, audio_lens=audio_lens)
            save_vector(audio_embedding.squeeze(0).float().cpu().numpy(), style_vector_path)


if __name__ == "__main__":
    main()

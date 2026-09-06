#!/usr/bin/env python3
import argparse
import datetime as dt
import gc
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

# MoMoVoice imports
from scripts.eval_filelist import build_output_names, metadata_dataset_name
from scripts.vector_extraction import autocast_for
from momovoice.cli import load_speaker_vector, load_style_vector
from momovoice.models.momovoice import MoMoVoice
from momovoice.text import sequence_to_text, text_to_sequence
from momovoice.utils.utils import intersperse
from momovoice.vocos import DEFAULT_VOCOS_CONFIG, decode, load_vocos


DEFAULT_TEXTS_VI = [
    "ngày mười ba tháng tám , phó chủ tịch nước đặng thị ngọc thịnh đã có buổi làm việc với lãnh đạo tỉnh thanh hóa về tình hình phát triển kinh tế xã hội sáu tháng đầu năm và công tác khắc phục thiệt hại do bão số ba gây ra . ",
    "phó chủ tịch quốc hội nguyễn đức kiên nhấn mạnh tuy được hình thành từ uỷ ban kinh tế và ngân sách của quốc hội khoá mười một , nhưng tách ra thành hai uỷ ban không có nghĩa là công việc ít đi mà đòi hỏi phải hoạt động rộng hơn , sâu sát hơn , hiệu quả hơn theo đúng quy định của hiến pháp và pháp luật . ",
    "bạn đã thanh toán , một trăm mười một ngàn đồng . ",
    "Rồi dì Giang dặn ráng giữ gìn giọng nói . ",
    "Sáng xưa , sương xuống xóm nhỏ rất sớm .",
    "Trời trưa , Trâm chờ chàng trai chạy qua Chợ Lớn . ",
    "Việt vội vàng đặt một vé xe Toàn Thắng về Vũng Tàu . ",
    "Mẹ hỏi : Con có ngã ở sân không? , rồi nhắc nhặt hết hạt , bỏ vào sọt .",
    "Trường Trưng Vương tổ chức trò chơi, cho các em chia đội chạy chặng ngắn .",
    "Ra rừng, Dũng đứng đợi rồi rủ Giang đi dọc đường ra ruộng .",
    "Giống như cô  Giang, Dũng cũng giấu thứ gì đó bí mật . ",
]

DEFAULT_TEXTS_EN = [
    "The quick brown fox jumps over the lazy dog.",
    "MoMoVoice can synthesise English speech from phoneme-based text conditioning.",
]

DEFAULT_TEXTS = {
    "vi": DEFAULT_TEXTS_VI,
    "en": DEFAULT_TEXTS_EN,
}

LANGUAGE_CLEANERS = {
    "vi": ["vietnamese_cleaners"],
    "en": ["english_cleaners2"],
}

_TEXT_NORMALIZER = None


def generation_output_dir(
    output_dir: str,
    checkpoint_path: str,
    lang: str,
    speaker_index: int,
    style_index: int,
    n_timesteps: int,
    temperature: float,
    generation_mode: str,
) -> Path:
    """Return the per-run directory used for generated audio files."""
    checkpoint_stem = Path(checkpoint_path).stem
    match = re.search(r"(?:^|[_-])step[_=-]?(\d+)(?:$|[_-])", checkpoint_stem, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(
            "Could not determine the training step from the MoMoVoice checkpoint filename "
            f"{Path(checkpoint_path).name!r}. Expected a name containing, for example, 'step_0579999'."
        )

    run_name = "_".join(
        (
            lang.upper(),
            match.group(1),
            f"{speaker_index:09d}",
            f"{style_index:09d}",
            str(n_timesteps),
            str(temperature),
            generation_mode,
        )
    )
    return Path(output_dir) / run_name


def metadata_output_dir(output_dir: str, text_file: str) -> Path:
    """Return the dataset/split directory for a metadata-conditioned batch."""
    split_name = Path(text_file).stem
    return Path(output_dir) / f"{metadata_dataset_name(text_file)}-{split_name}"


def output_vector_index(vector_path: str | None, vector_name: str) -> int:
    """Return the numeric index embedded in a speaker or style vector filename."""
    if not vector_path:
        raise ValueError(f"--{vector_name}-vector is required to name the generation output directory.")

    numbers = re.findall(r"\d+", Path(vector_path).stem)
    if not numbers:
        raise ValueError(
            f"Could not determine the {vector_name} index from {Path(vector_path).name!r}. "
            "Expected a numeric index in the vector filename, for example '000000010.npy'."
        )
    return int(numbers[-1])


def parse_args():
    parser = argparse.ArgumentParser(
        description="MoMoVoice synthesis script with configurable checkpoints and output directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--momovoice-checkpoint", required=True, help="Path to MoMoVoice .ckpt file.")
    parser.add_argument("--vocos-checkpoint", default="/home/user/workspace/vocos/pytorch_model.bin", help="Path to local Vocos weights.")
    parser.add_argument("--vocos-config", default=DEFAULT_VOCOS_CONFIG, help="Path to local Vocos configuration.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Parent directory for the per-run mel and WAV output directory.",
    )
    parser.add_argument("--device", default="auto", help="Device string (e.g., cuda:0, cpu, mps) or auto.")
    parser.add_argument(
        "--lang",
        choices=tuple(LANGUAGE_CLEANERS),
        default="vi",
        help="Text language and phonemization frontend. It must match the checkpoint's training language.",
    )
    parser.add_argument(
        "--n-timesteps",
        type=int,
        default=32,
        help="Generator schedule steps; for CFM-Forcing, global rows in parallel mode or steps per chunk in causal mode.",
    )
    parser.add_argument(
        "--generation-mode",
        choices=("parallel", "causal"),
        default=None,
        help="CFM-Forcing schedule; defaults to the checkpoint configuration.",
    )
    parser.add_argument("--length-scale", type=float, default=1.0, help="Length scale for synthesis.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16", "fp16"),
        default="bf16",
        help=(
            "Autocast precision for the generator and vocoder. bf16 roughly halves "
            "activation memory on CUDA (measured ~1e-6 cosine distance from fp32 on "
            "similar MoMoVoice models), which is what keeps long items from spilling "
            "into the CUDA-OOM-to-CPU fallback. fp16 is offered but not recommended "
            "(known to emit NaN on other MoMoVoice components' autocast-guarded paths)."
        ),
    )
    parser.add_argument("--speaker-vector", help="Path to a .npy speaker vector.")
    parser.add_argument("--style-vector", help="Path to a .npy style vector.")
    parser.add_argument(
        "--text-file",
        default=None,
        help=(
            "Path to a text file. Lines may be text, source_path|text, or "
            "audio_path|speaker.npy|style.npy|text."
        ),
    )
    parser.add_argument("--text-normalize", action="store_true", help="Apply Vietnamese text normalization (off by default).")
    parser.add_argument("--text", action="append", dest="texts", default=None, help="Text to synthesize (repeatable).")
    parser.add_argument("--max-texts", type=int, default=None, help="Limit number of texts processed.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip any item whose output WAV already exists in the run directory instead of regenerating it.",
    )
    parser.add_argument(
        "--max-oom-wait-seconds",
        type=float,
        default=600.0,
        help=(
            "Before an item whose estimated memory use likely exceeds what's currently free on the "
            "GPU, poll for headroom freed by a co-located process (e.g. a training job) for up to "
            "this long. Generation always runs on the target device either way; this only avoids "
            "starting a doomed attempt while another process is transiently holding the memory."
        ),
    )
    args = parser.parse_args()

    args.sample_rate = 24000
    
    return args


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def text_normalize(text: str) -> str:
    global _TEXT_NORMALIZER
    if _TEXT_NORMALIZER is None:
        text_norm_root = Path(__file__).resolve().parent / "text_normalization"
        # Ensure text_normalization's absolute imports (constants, cores, utils) resolve.
        if str(text_norm_root) not in sys.path:
            sys.path.insert(0, str(text_norm_root))
        from cores.normalizer import TextNormalizer

        _TEXT_NORMALIZER = TextNormalizer(str(text_norm_root / "exps" / "vncorenlp"))
    normalized = _TEXT_NORMALIZER(text)
    if isinstance(normalized, list):
        normalized = " ".join([chunk for chunk in normalized if chunk])
    return str(normalized).strip()


def load_texts(args) -> list[dict]:
    if args.texts:
        texts = [{"text": t.strip(), "basename": None} for t in args.texts if t.strip()]
    elif args.text_file:
        text_path = Path(args.text_file)
        if not text_path.is_file():
            raise FileNotFoundError(f"Text file not found: {text_path}")
        output_names = build_output_names(text_path)
        with text_path.open("r", encoding="utf-8") as f:
            texts = []
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                basename = output_names.get(line_number)
                vector_paths = None
                fields = [field.strip() for field in line.split("|")]
                if len(fields) == 4:
                    audio_path, speaker_vector_path, style_vector_path, line = fields
                    if not all(fields):
                        raise ValueError(
                            f"Invalid metadata at {text_path}:{line_number}. "
                            "Expected audio_path|speaker.npy|style.npy|text."
                        )
                    vector_paths = {
                        "speaker_vector_path": speaker_vector_path,
                        "style_vector_path": style_vector_path,
                    }
                elif "|" in line:
                    _, line = line.rsplit("|", 1)
                    line = line.strip()
                    if not line:
                        continue
                should_normalize = args.lang == "vi" and getattr(args, "text_normalize", False)
                normalized = text_normalize(line) if should_normalize else line
                if normalized:
                    item = {"text": normalized, "basename": basename}
                    if vector_paths is not None:
                        item.update(vector_paths)
                    texts.append(item)
    else:
        texts = [{"text": text, "basename": None} for text in DEFAULT_TEXTS[args.lang]]

    if args.max_texts is not None:
        texts = texts[: args.max_texts]
    if not texts:
        raise ValueError("No texts provided to synthesize.")
    return texts


def load_momovoice_model(checkpoint_path: str, device: str, vocoder: str, sample_rate: int) -> MoMoVoice:
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"MoMoVoice checkpoint not found: {ckpt}")
    model = MoMoVoice.load_from_checkpoint(
        ckpt,
        map_location=device,
        weights_only=False,
        vocoder=vocoder,
        sample_rate=sample_rate,
    )
    model.eval()
    count_params = lambda x: f"{sum(p.numel() for p in x.parameters()):,}"
    print(f"MoMoVoice model loaded. Parameter count: {count_params(model)}")
    return model


@torch.inference_mode()
def process_text(text: str, device: str, lang: str = "vi"):
    try:
        cleaner_names = LANGUAGE_CLEANERS[lang]
    except KeyError as error:
        raise ValueError(f"Unsupported language {lang!r}; choose one of {tuple(LANGUAGE_CLEANERS)}.") from error

    sequence, _ = text_to_sequence(text, lang=lang, cleaner_names=cleaner_names)
    x = torch.tensor(intersperse(sequence, 0), dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    x_phones = sequence_to_text(x.squeeze(0).tolist())
    return {
        "x_orig": text,
        "x": x,
        "x_lengths": x_lengths,
        "x_phones": x_phones,
    }


@torch.inference_mode()
def synthesise(
    text,
    model,
    device,
    n_timesteps,
    temperature,
    length_scale,
    spk_vectors=None,
    style_vectors=None,
    generation_mode=None,
    lang="vi",
):
    text_processed = process_text(text, device=device, lang=lang)
    start_t = dt.datetime.now()
    output = model.synthesise(
        text_processed["x"],
        text_processed["x_lengths"],
        n_timesteps=n_timesteps,
        temperature=temperature,
        spk_vectors=spk_vectors,
        style_vectors=style_vectors,
        length_scale=length_scale,
        generation_mode=generation_mode,
        return_alignment=False,
    )
    output.update({"start_t": start_t, **text_processed})
    return output


@torch.inference_mode()
def to_waveform(mel, vocoder):
    # decode() may run under autocast, so its output can be bf16/fp16; numpy has no
    # matching dtype, so force fp32 before crossing to the CPU/numpy side.
    return decode(mel, vocoder).float().squeeze().cpu().numpy()


def is_cuda_oom(error: BaseException) -> bool:
    """Return True when ``error`` is a CUDA out-of-memory failure."""
    if isinstance(error, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


class MemoryEstimator:
    """Learns bytes-of-GPU-memory-per-input-character from this run's own items.

    There's no static weights-don't-fit problem here (the checkpoint is ~100M
    params, a few hundred MB either way), so HuggingFace-style parameter
    offloading has nothing to buy back: peak memory is almost entirely
    per-item activations that scale with utterance length. Character count is
    a cheap, already-known-before-synthesis proxy for that length (the exact
    mel-frame count isn't available until after the expensive generator call
    it would be used to guard). The estimate only ever needs to be
    conservative enough to decide whether to wait for a co-located process to
    free memory before attempting; a bad guess just means an avoidable retry,
    not a correctness issue.
    """

    def __init__(self, safety_factor=1.4, fixed_overhead_bytes=1.5 * 1024**3):
        self.bytes_per_char = None
        self.safety_factor = safety_factor
        self.fixed_overhead_bytes = fixed_overhead_bytes

    def estimate(self, text_length: int):
        if self.bytes_per_char is None or text_length <= 0:
            return None
        return int(self.fixed_overhead_bytes + self.bytes_per_char * text_length * self.safety_factor)

    def observe(self, text_length: int, peak_bytes: int) -> None:
        if text_length <= 0:
            return
        ratio = max(0, peak_bytes - self.fixed_overhead_bytes) / text_length
        if self.bytes_per_char is None or ratio > self.bytes_per_char:
            self.bytes_per_char = ratio


def wait_for_free_memory(device, required_bytes, max_wait_seconds, poll_seconds=5.0):
    """Poll free CUDA memory until ``required_bytes`` is available or time runs out.

    Returns True once there's enough room, False if ``max_wait_seconds`` elapsed first
    (the caller still attempts on GPU regardless; this only avoids racing a doomed
    attempt against a co-located process that is transiently holding memory).
    """
    if required_bytes is None:
        return True
    deadline = time.monotonic() + max_wait_seconds
    logged = False
    while True:
        gc.collect()
        torch.cuda.empty_cache()
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        if free_bytes >= required_bytes:
            return True
        if required_bytes >= total_bytes:
            # The estimate exceeds the card itself, so no amount of waiting produces
            # the headroom. The estimate carries a safety factor, so let the attempt
            # decide rather than burning the wait budget on an impossible target.
            return True
        if time.monotonic() >= deadline:
            return False
        if not logged:
            print(
                f"Waiting for ~{required_bytes / 1024**3:.1f} GB free on {device} "
                f"(currently {free_bytes / 1024**3:.1f} GB free; a co-located process "
                f"is likely holding the rest); polling for up to {max_wait_seconds:.0f}s.",
                file=sys.stderr,
            )
            logged = True
        time.sleep(poll_seconds)


def synthesise_item(
    text,
    model,
    vocoder,
    target_device,
    *,
    n_timesteps,
    temperature,
    length_scale,
    speaker_vector,
    style_vector,
    generation_mode,
    lang,
    precision="fp32",
):
    """Run synthesis and vocoding for one item on ``target_device``.

    ``model`` and ``vocoder`` are moved onto ``target_device`` for the call; the
    caller is responsible for restoring their placement afterwards. The passed
    conditioning vectors are copied onto ``target_device`` without mutating the
    originals, so the caller's GPU copies stay usable for later items.
    """
    model.to(target_device)
    vocoder.to(target_device)
    spk = speaker_vector.to(target_device) if speaker_vector is not None else None
    style = style_vector.to(target_device) if style_vector is not None else None
    with autocast_for(precision, torch.device(target_device)):
        output = synthesise(
            text,
            model,
            device=target_device,
            n_timesteps=n_timesteps,
            temperature=temperature,
            length_scale=length_scale,
            spk_vectors=spk,
            style_vectors=style,
            generation_mode=generation_mode,
            lang=lang,
        )
        output["waveform"] = to_waveform(output["mel"], vocoder)
    return output


def save_to_folder(filename: str, output: dict, folder: str, sample_rate: int, save_mel: bool = False):
    target = Path(folder) / filename
    target.parent.mkdir(exist_ok=True, parents=True)
    if save_mel:
        np.save(target, output["mel"].cpu().numpy())
    sf.write(target.parent / f"{target.name}.wav", output["waveform"], sample_rate, "PCM_24")


def warn_duplicate_output_names(texts: list[dict]) -> None:
    """Warn when several rows would be written to the same generated file."""
    counts = Counter(item["basename"] for item in texts if item.get("basename"))
    duplicates = {name: count for name, count in counts.items() if count > 1}
    if not duplicates:
        return
    rows = sum(duplicates.values())
    examples = ", ".join(sorted(duplicates)[:3])
    print(
        f"WARNING: {rows} rows share {len(duplicates)} output names, so "
        f"{rows - len(duplicates)} generated clips will be overwritten. "
        f"Examples: {examples}",
        file=sys.stderr,
    )


def main():
    args = parse_args()
    device = resolve_device(args.device)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    texts = load_texts(args)
    warn_duplicate_output_names(texts)
    model = load_momovoice_model(
        args.momovoice_checkpoint,
        device=device,
        vocoder="vocos",
        sample_rate=args.sample_rate,
    )
    generation_mode = args.generation_mode or getattr(model.generator, "inference_mode", "parallel")
    per_item_vectors = ["speaker_vector_path" in item for item in texts]
    if any(per_item_vectors) and not all(per_item_vectors):
        raise ValueError(
            "A text file cannot mix metadata rows with per-item speaker/style vectors and rows without them."
        )

    if all(per_item_vectors):
        # Metadata rows already carry the desired conditioning vectors. Save directly
        # into --output-dir, using the ground-truth audio stem as the generated name.
        output_dir = metadata_output_dir(args.output_dir, args.text_file)
        speaker_vector = style_vector = None
    else:
        speaker_index = output_vector_index(args.speaker_vector, "speaker")
        style_index = output_vector_index(args.style_vector, "style")
        output_dir = generation_output_dir(
            args.output_dir,
            args.momovoice_checkpoint,
            args.lang,
            speaker_index,
            style_index,
            args.n_timesteps,
            args.temperature,
            generation_mode,
        )
        speaker_vector = load_speaker_vector(args.speaker_vector, device, model.spk_emb_dim)
        style_vector = load_style_vector(args.style_vector, device, model.style_emb_dim)
    print(f"Saving generated audio to: {output_dir}")

    vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, device=device)

    rtfs = []
    rtfs_w = []
    skipped = 0
    failed = 0
    gpu_retries = 0
    is_cuda_device = torch.device(device).type == "cuda"
    memory_estimator = MemoryEstimator()
    synth_kwargs = dict(
        n_timesteps=args.n_timesteps,
        temperature=args.temperature,
        length_scale=args.length_scale,
        generation_mode=generation_mode,
        lang=args.lang,
        precision=args.precision,
    )
    for i, item in enumerate(tqdm(texts)):
        text = item["text"]
        filename = item.get("basename") or str(i)
        if args.skip_existing and (output_dir / f"{filename}.wav").is_file():
            skipped += 1
            continue
        if per_item_vectors[i]:
            speaker_vector = load_speaker_vector(item["speaker_vector_path"], device, model.spk_emb_dim)
            style_vector = load_style_vector(item["style_vector_path"], device, model.style_emb_dim)

        if is_cuda_device:
            estimated_bytes = memory_estimator.estimate(len(text))
            if not wait_for_free_memory(device, estimated_bytes, args.max_oom_wait_seconds):
                print(
                    f"WARNING: item {i} ({filename!r}) still lacks the estimated "
                    f"{estimated_bytes / 1024**3:.1f} GB of headroom after waiting; attempting anyway.",
                    file=sys.stderr,
                )
            torch.cuda.reset_peak_memory_stats(device)

        try:
            output = synthesise_item(
                text, model, vocoder, device,
                speaker_vector=speaker_vector, style_vector=style_vector, **synth_kwargs,
            )
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            del error
            # A neighbouring process sharing this GPU (e.g. a training job) can leave
            # just enough headroom that our own allocator's fragmentation, not true
            # memory exhaustion, is what trips the OOM. Clear the cache, let the
            # neighbour give memory back, and retry on the same device.
            gc.collect()
            torch.cuda.empty_cache()
            wait_for_free_memory(device, memory_estimator.estimate(len(text)), args.max_oom_wait_seconds)
            try:
                output = synthesise_item(
                    text, model, vocoder, device,
                    speaker_vector=speaker_vector, style_vector=style_vector, **synth_kwargs,
                )
                gpu_retries += 1
            except RuntimeError as retry_error:
                if not is_cuda_oom(retry_error):
                    raise
                failed += 1
                print(
                    f"ERROR: item {i} ({filename!r}, {len(text)} chars) did not fit on {device} even "
                    f"after a cache-clear retry; skipping it rather than running on CPU. {retry_error}",
                    file=sys.stderr,
                )
                del retry_error
                gc.collect()
                torch.cuda.empty_cache()
                continue

        if is_cuda_device:
            memory_estimator.observe(len(text), torch.cuda.max_memory_reserved(device))
            # Proactively return unused cached blocks to the shared pool every item:
            # when headroom is thin, a few items' worth of fragmentation is enough
            # to make the next, longer item fail to find a contiguous block.
            torch.cuda.empty_cache()

        t = (dt.datetime.now() - output["start_t"]).total_seconds()
        rtf_w = t * args.sample_rate / (output["waveform"].shape[-1])
        if output.get("rtf") is not None:
            rtfs.append(output["rtf"])
        rtfs_w.append(rtf_w)

        save_to_folder(
            filename,
            output,
            output_dir,
            args.sample_rate,
        )

    if args.skip_existing and skipped:
        print(f"Skipped {skipped} item(s) with an existing output WAV.")
    if gpu_retries:
        print(f"Recovered {gpu_retries} item(s) on {device} after a cache-clear retry.")
    if failed:
        print(f"Skipped {failed} item(s) that did not fit on {device}; re-run them once it has more free memory.")
    print(f"Generator schedule steps: {args.n_timesteps}")
    if rtfs:
        print(f"Mean RTF:\t\t\t\t{np.mean(rtfs):.6f} ± {np.std(rtfs):.6f}")
    if rtfs_w:
        print(f"Mean RTF Waveform (incl. vocoder):\t{np.mean(rtfs_w):.6f} ± {np.std(rtfs_w):.6f}")


if __name__ == "__main__":
    main()

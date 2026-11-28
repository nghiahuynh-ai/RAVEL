#!/usr/bin/env python3
import argparse
import datetime as dt
import gc
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from momovoice.cli import (
    add_sampling_arguments,
    add_streaming_arguments,
    configure_sampling,
    configure_streaming,
    load_speaker_vector,
    load_style_vector,
)
from momovoice.models.momovoice import MoMoVoice
from momovoice.streaming_audio import StreamingAudioBuffer
from momovoice.text import sequence_to_text, text_to_sequence
from momovoice.utils.generation_metrics import (
    report_cgl,
    report_ttfc,
    synchronize_device,
)
from momovoice.utils.utils import intersperse
from momovoice.vocos import DEFAULT_VOCOS_CONFIG, decode, load_vocos
from momovoice.vocos.streaming import vocoder_context_frames

# MoMoVoice imports
from scripts.eval_filelist import build_output_names, metadata_dataset_name
from scripts.vector_extraction import autocast_for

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
    sampling_scheduler: str = "uniform",
    sampling_power: float = 2.0,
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
    if sampling_scheduler != "uniform":
        run_name += f"_{sampling_scheduler}_p{sampling_power:g}"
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


def _reward_bin(value: str) -> int:
    index = int(value)
    if index < 0:
        raise argparse.ArgumentTypeError("Reward bin indices must be non-negative.")
    return index


def _reward_guidance_scale(value: str) -> float:
    scale = float(value)
    if not math.isfinite(scale) or scale < 0:
        raise argparse.ArgumentTypeError("Reward guidance scale must be finite and non-negative.")
    return scale


def reward_synthesis_kwargs(reward_bins=None, negative_reward_bins=None, reward_guidance_scale=None) -> dict:
    """Forward explicit quality controls while preserving checkpoint defaults."""
    return {
        name: value
        for name, value in (
            ("reward_bins", reward_bins),
            ("negative_reward_bins", negative_reward_bins),
            ("reward_guidance_scale", reward_guidance_scale),
        )
        if value is not None
    }


def reward_kwargs_from_args(args) -> dict:
    return reward_synthesis_kwargs(
        getattr(args, "reward_bins", None),
        getattr(args, "negative_reward_bins", None),
        getattr(args, "reward_guidance_scale", None),
    )


def build_argument_parser(
    *,
    description: str = "MoMoVoice synthesis script with configurable checkpoints and output directory.",
    text_file_help: str = (
        "Path to a text file. Lines may be text, source_path|text, or " "audio_path|speaker.npy|style.npy|text."
    ),
) -> argparse.ArgumentParser:
    """Build the shared command-line parser used by generation entry points."""
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--momovoice-checkpoint", required=True, help="Path to MoMoVoice .ckpt file.")
    parser.add_argument(
        "--vocos-checkpoint",
        default="/home/user/workspace/vocos/pytorch_model.bin",
        help="Path to local Vocos weights.",
    )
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
        help="Generator schedule steps; for CFM-Forcing, global rows in parallel mode or steps per chunk in streaming mode.",
    )
    parser.add_argument(
        "--generation-mode",
        choices=("parallel", "streaming"),
        default="parallel",
        help="CFM-Forcing schedule; streaming uses bounded windows with context and lookahead.",
    )
    parser.add_argument("--length-scale", type=float, default=1.0, help="Length scale for synthesis.")
    add_sampling_arguments(parser)
    add_streaming_arguments(parser)
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument(
        "--reward-bins", nargs=2, type=_reward_bin, default=None, metavar=("WER", "MOS"),
        help="MIRO positive quality-bin targets; higher is better on both axes. Defaults to checkpoint maxima.",
    )
    parser.add_argument(
        "--negative-reward-bins", nargs=2, type=_reward_bin, default=None, metavar=("WER", "MOS"),
        help="MIRO negative quality-bin targets. Defaults to checkpoint minima.",
    )
    parser.add_argument(
        "--reward-guidance-scale", type=_reward_guidance_scale, default=None,
        help="MIRO omega: (1 + omega) * positive - omega * negative; 0 uses only the positive target.",
    )
    parser.add_argument(
        "--spk-guidance-scale",
        type=float,
        default=1.0,
        help=(
            "Classifier-free guidance on the speaker condition. 1.0 leaves it as the "
            "model predicts it and costs one forward pass per schedule step; above 1.0 "
            "pushes the sample further towards the prompt's voice for one extra pass "
            "per step. Needs a checkpoint trained with model.spk_drop_prob above zero."
        ),
    )
    parser.add_argument(
        "--style-guidance-scale",
        type=float,
        default=1.0,
        help=(
            "Classifier-free guidance on the style condition, measured on top of the "
            "speaker so that it isolates what the style adds. It shares the speaker's "
            "forward passes while the two scales agree, and costs a third pass per step "
            "when they differ."
        ),
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16", "fp16"),
        default="fp32",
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
        help=text_file_help,
    )
    parser.add_argument(
        "--text-normalize", action="store_true", help="Apply Vietnamese text normalization (off by default)."
    )
    parser.add_argument("--text", action="append", dest="texts", default=None, help="Text to synthesize (repeatable).")
    parser.add_argument("--max-texts", type=int, default=None, help="Limit number of texts processed.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help=(
            "Number of items synthesised per forward pass. Every item in a batch is "
            "padded to the longest one in it, so throughput comes from batching items "
            "of similar length; a batch that does not fit on the GPU is split and "
            "retried rather than failed."
        ),
    )
    parser.add_argument(
        "--no-length-bucketing",
        dest="length_bucketing",
        action="store_false",
        help=(
            "Batch items in file order instead of grouping similar-length ones together. "
            "Keeps generation order predictable, at the cost of padding every batch out "
            "to its longest item."
        ),
    )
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
    return parser


def parse_args():
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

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
                if len(fields) in (4, 6):
                    audio_path, speaker_vector_path, style_vector_path, line = fields[:4]
                    if not all(fields[:4]):
                        raise ValueError(
                            f"Invalid metadata at {text_path}:{line_number}. "
                            "Expected audio_path|speaker.npy|style.npy|text, optionally followed by |wer|mos."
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

    def count_params(module):
        return f"{sum(p.numel() for p in module.parameters()):,}"

    print(f"MoMoVoice model loaded. Parameter count: {count_params(model)}")
    return model


@torch.inference_mode()
def process_texts(texts, device: str, lang: str = "vi"):
    """Phonemise ``texts`` into one right-padded batch.

    Rows are padded with the blank id 0 that ``intersperse`` already places
    between phonemes, and ``x_lengths`` is what the model builds its mask from,
    so the padded tail reaches neither the attention nor the duration predictor.
    """
    try:
        cleaner_names = LANGUAGE_CLEANERS[lang]
    except KeyError as error:
        raise ValueError(f"Unsupported language {lang!r}; choose one of {tuple(LANGUAGE_CLEANERS)}.") from error

    sequences = []
    for text in texts:
        sequence, _ = text_to_sequence(text, lang=lang, cleaner_names=cleaner_names)
        sequences.append(intersperse(sequence, 0))

    lengths = [len(sequence) for sequence in sequences]
    x = torch.zeros((len(sequences), max(lengths)), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        x[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return {
        "x_orig": list(texts),
        "x": x.to(device),
        "x_lengths": torch.tensor(lengths, dtype=torch.long, device=device),
        "x_phones": [sequence_to_text(sequence) for sequence in sequences],
    }


@torch.inference_mode()
def process_text(text: str, device: str, lang: str = "vi"):
    """Single-item view of :func:`process_texts`."""
    batch = process_texts([text], device=device, lang=lang)
    return {**batch, "x_orig": text, "x_phones": batch["x_phones"][0]}


@torch.inference_mode()
def synthesise(
    texts,
    model,
    device,
    n_timesteps,
    temperature,
    length_scale,
    spk_vectors=None,
    style_vectors=None,
    generation_mode=None,
    lang="vi",
    spk_guidance_scale=1.0,
    style_guidance_scale=1.0,
    reward_bins=None,
    negative_reward_bins=None,
    reward_guidance_scale=None,
):
    """Generate mel spectrograms for a batch; waveform decoding is a separate step."""
    text_started = time.perf_counter()
    text_processed = process_texts(texts, device=device, lang=lang)
    text_ms = (time.perf_counter() - text_started) * 1000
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
        spk_guidance_scale=spk_guidance_scale,
        style_guidance_scale=style_guidance_scale,
        **reward_synthesis_kwargs(reward_bins, negative_reward_bins, reward_guidance_scale),
    )
    output.update({"start_t": start_t, **text_processed})
    if "ttfc_ms" in output:
        # A request's first chunk also waits for phonemisation.
        output["ttfc_ms"] += text_ms
    return output


@torch.inference_mode()
def first_chunk_vocode_ms(mel, model, vocoder, device):
    """Time the first playable decode from finalized mel, matching decode_stream."""
    generator = model.generator
    length = mel.shape[-1]
    context = vocoder_context_frames(vocoder, model.hop_length)
    ready_frames = min(length, (context // generator.streaming_chunk_size + 1) * generator.streaming_chunk_size)
    buffer = StreamingAudioBuffer(context, model.hop_length, vocoder.head.istft.padding)
    synchronize_device(device)
    started = time.perf_counter()
    buffer.push(mel[:, :ready_frames], lambda window: vocoder.decode(window[None])[0], final=ready_frames == length)
    synchronize_device(device)
    return (time.perf_counter() - started) * 1000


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

    For a batch the proxy is ``batch size x longest text`` rather than the sum
    of its texts, because that is the padded rectangle the forward pass actually
    allocates. With ``--batch-size 1`` it reduces to the item's own length.
    """

    def __init__(self, safety_factor=1.4, fixed_overhead_bytes=1.5 * 1024**3):
        self.bytes_per_char = None
        self.safety_factor = safety_factor
        self.fixed_overhead_bytes = fixed_overhead_bytes

    def estimate(self, padded_chars: int):
        if self.bytes_per_char is None or padded_chars <= 0:
            return None
        return int(self.fixed_overhead_bytes + self.bytes_per_char * padded_chars * self.safety_factor)

    def observe(self, padded_chars: int, peak_bytes: int) -> None:
        if padded_chars <= 0:
            return
        ratio = max(0, peak_bytes - self.fixed_overhead_bytes) / padded_chars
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


def synthesise_batch(
    texts,
    model,
    vocoder,
    target_device,
    *,
    n_timesteps,
    temperature,
    length_scale,
    speaker_vectors,
    style_vectors,
    generation_mode,
    lang,
    precision="fp32",
    spk_guidance_scale=1.0,
    style_guidance_scale=1.0,
    reward_bins=None,
    negative_reward_bins=None,
    reward_guidance_scale=None,
):
    """Run synthesis and vocoding for a batch of texts on ``target_device``.

    ``model`` and ``vocoder`` are moved onto ``target_device`` for the call; the
    caller is responsible for restoring their placement afterwards. The passed
    conditioning vectors are copied onto ``target_device`` without mutating the
    originals, so the caller's GPU copies stay usable for later items.

    Returns one output dict per text, each already cut back to that item's own
    predicted length, since everything in a batch is padded to its longest item
    and that padding must reach neither the saved mel nor the audio. ``rtf`` is
    rescaled onto the frames the batch keeps, so it stays comparable with the
    unbatched number.
    """
    model.to(target_device)
    vocoder.to(target_device)
    spk = speaker_vectors.to(target_device) if speaker_vectors is not None else None
    style = style_vectors.to(target_device) if style_vectors is not None else None
    with autocast_for(precision, torch.device(target_device)):
        output = synthesise(
            texts,
            model,
            device=target_device,
            n_timesteps=n_timesteps,
            temperature=temperature,
            length_scale=length_scale,
            spk_vectors=spk,
            style_vectors=style,
            generation_mode=generation_mode,
            lang=lang,
            spk_guidance_scale=spk_guidance_scale,
            style_guidance_scale=style_guidance_scale,
            **reward_synthesis_kwargs(reward_bins, negative_reward_bins, reward_guidance_scale),
        )
        mel_lengths = output["mel_lengths"]
        mels = [output["mel"][index, :, : int(length)] for index, length in enumerate(mel_lengths)]
        ttfc = {}
        if "ttfc_ms" in output:
            # Batched windows finish together; the first item's chunk is the first audio out.
            ready_windows = min(
                math.ceil(mels[0].shape[-1] / model.generator.streaming_chunk_size),
                vocoder_context_frames(vocoder, model.hop_length) // model.generator.streaming_chunk_size + 1,
            )
            ttfc = {
                "ttfc_ms": output["ttfc_ms"],
                "ttfc_w_ms": output["ttfc_ms"]
                + sum(output.get("cgl_ms", [])[1:ready_windows])
                + first_chunk_vocode_ms(mels[0], model, vocoder, target_device),
            }
        # Vocode one item at a time even though the generator ran as a batch: Vocos'
        # ConvNeXt stack takes no padding mask, so a padded batch bleeds the fill
        # value into the last ~24 frames of every shorter item. It is also cheap
        # beside the generator - one pass over the frames against n_timesteps passes
        # through the DiT - so batching it wins little and costs bit-exact agreement
        # with an unbatched run.
        waveforms = [to_waveform(mel[None], vocoder) for mel in mels]

    kept_frames = max(int(mel_lengths.sum()), 1)
    rtf = None if output.get("rtf") is None else output["rtf"] * output["mel"].shape[-1] / kept_frames
    return [
        {
            "start_t": output["start_t"],
            "x_orig": output["x_orig"][index],
            "x_phones": output["x_phones"][index],
            "mel": mels[index],
            "mel_lengths": int(mel_lengths[index]),
            "rtf": rtf,
            **({"cgl_ms": output["cgl_ms"]} if "cgl_ms" in output else {}),
            **ttfc,
            "waveform": waveform,
        }
        for index, waveform in enumerate(waveforms)
    ]


def output_filename(item: dict) -> str:
    """Name the generated file for ``item``, independent of generation order."""
    return item.get("basename") or str(item["index"])


def batch_padded_chars(batch: list[dict]) -> int:
    """Character proxy for the work a batch does: every item is padded to the longest."""
    return len(batch) * max(len(item["text"]) for item in batch)


def describe_batch(batch: list[dict]) -> str:
    """Name a batch for a warning or error message."""
    if len(batch) == 1:
        item = batch[0]
        return f"item {item['index']} ({output_filename(item)!r}, {len(item['text'])} chars)"
    names = ", ".join(output_filename(item) for item in batch[:3])
    suffix = ", ..." if len(batch) > 3 else ""
    return f"batch of {len(batch)} ({names}{suffix})"


def build_batches(items: list[dict], batch_size: int, length_bucketing: bool = True) -> list[list[dict]]:
    """Split ``items`` into batches of at most ``batch_size``.

    With bucketing, items are ordered by text length first so each batch holds
    utterances of similar duration. That is what makes batching pay: every item
    is padded out to the longest in its batch, so a batch mixing a one-clause
    prompt with a paragraph spends most of its compute on padding. Output names
    come from the item rather than from its position, so the reordering changes
    only the order in which files appear.
    """
    if batch_size <= 1:
        return [[item] for item in items]
    ordered = sorted(items, key=lambda item: len(item["text"])) if length_bucketing else list(items)
    return [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]


def expand_condition_vector(vector, batch_size: int):
    """Share one (1, dim) conditioning vector across a batch without copying it."""
    if vector is None:
        return None
    return vector.expand(batch_size, -1)


def stack_condition_vectors(vectors):
    """Join per-item (1, dim) vectors into one (batch, dim) tensor.

    The loaders return None exactly when the model was built without that
    conditioning, which is a property of the checkpoint, so the whole list agrees.
    """
    return None if vectors[0] is None else torch.cat(vectors, dim=0)


def batch_condition_vectors(batch, model, device, speaker_vector, style_vector):
    """Return the (batch, dim) speaker and style tensors conditioning ``batch``.

    Rows can carry their own conditioning either as vectors already in memory,
    which is what ``generate.py`` embeds each row's reference prompt into, or as
    the ``.npy`` paths a metadata filelist names; every other run shares the
    single pair named on the command line.
    """
    if all("speaker_vector" in item for item in batch):
        return (
            stack_condition_vectors([item["speaker_vector"] for item in batch]),
            stack_condition_vectors([item["style_vector"] for item in batch]),
        )
    if all("speaker_vector_path" in item for item in batch):
        speakers = [load_speaker_vector(item["speaker_vector_path"], device, model.spk_emb_dim) for item in batch]
        styles = [load_style_vector(item["style_vector_path"], device, model.style_emb_dim) for item in batch]
        return stack_condition_vectors(speakers), stack_condition_vectors(styles)
    return (
        expand_condition_vector(speaker_vector, len(batch)),
        expand_condition_vector(style_vector, len(batch)),
    )


def synthesise_with_recovery(
    batch,
    model,
    vocoder,
    device,
    *,
    speaker_vector,
    style_vector,
    memory_estimator,
    max_oom_wait_seconds,
    sample_rate,
    stats,
    synth_kwargs,
):
    """Synthesise one batch on ``device``, halving it when it does not fit.

    A CUDA OOM means the batch was too large for the memory free at that moment,
    not that any single item in it is too large, so the batch is split and the
    halves retried before any item is written off. A lone item still gets the
    cache-clear retry: a neighbouring process sharing this GPU (e.g. a training
    job) can leave just enough headroom that our own allocator's fragmentation,
    not true memory exhaustion, is what trips the OOM.

    Returns the ``(item, output)`` pairs it generated; an item that could not be
    made to fit even on its own is absent, and counted in ``stats``.
    """
    is_cuda_device = torch.device(device).type == "cuda"
    padded_chars = batch_padded_chars(batch)
    texts = [item["text"] for item in batch]
    speaker_vectors, style_vectors = batch_condition_vectors(batch, model, device, speaker_vector, style_vector)

    if is_cuda_device:
        estimated_bytes = memory_estimator.estimate(padded_chars)
        if not wait_for_free_memory(device, estimated_bytes, max_oom_wait_seconds):
            print(
                f"WARNING: {describe_batch(batch)} still lacks the estimated "
                f"{estimated_bytes / 1024**3:.1f} GB of headroom after waiting; attempting anyway.",
                file=sys.stderr,
            )
        torch.cuda.reset_peak_memory_stats(device)

    try:
        outputs = synthesise_batch(
            texts,
            model,
            vocoder,
            device,
            speaker_vectors=speaker_vectors,
            style_vectors=style_vectors,
            **synth_kwargs,
        )
    except RuntimeError as error:
        if not is_cuda_oom(error):
            raise
        del error
        gc.collect()
        torch.cuda.empty_cache()
        if len(batch) > 1:
            stats["splits"] += 1
            middle = len(batch) // 2
            retry_kwargs = dict(
                speaker_vector=speaker_vector,
                style_vector=style_vector,
                memory_estimator=memory_estimator,
                max_oom_wait_seconds=max_oom_wait_seconds,
                sample_rate=sample_rate,
                stats=stats,
                synth_kwargs=synth_kwargs,
            )
            return synthesise_with_recovery(
                batch[:middle], model, vocoder, device, **retry_kwargs
            ) + synthesise_with_recovery(batch[middle:], model, vocoder, device, **retry_kwargs)
        wait_for_free_memory(device, memory_estimator.estimate(padded_chars), max_oom_wait_seconds)
        try:
            outputs = synthesise_batch(
                texts,
                model,
                vocoder,
                device,
                speaker_vectors=speaker_vectors,
                style_vectors=style_vectors,
                **synth_kwargs,
            )
            stats["gpu_retries"] += 1
        except RuntimeError as retry_error:
            if not is_cuda_oom(retry_error):
                raise
            stats["failed"] += 1
            print(
                f"ERROR: {describe_batch(batch)} did not fit on {device} even after a cache-clear "
                f"retry; skipping it rather than running on CPU. {retry_error}",
                file=sys.stderr,
            )
            del retry_error
            gc.collect()
            torch.cuda.empty_cache()
            return []

    if is_cuda_device:
        memory_estimator.observe(padded_chars, torch.cuda.max_memory_reserved(device))
        # Proactively return unused cached blocks to the shared pool every batch:
        # when headroom is thin, a few batches' worth of fragmentation is enough
        # to make the next, longer batch fail to find a contiguous block.
        torch.cuda.empty_cache()

    elapsed = (dt.datetime.now() - outputs[0]["start_t"]).total_seconds()
    samples = max(sum(output["waveform"].shape[-1] for output in outputs), 1)
    stats["rtfs_w"].append(elapsed * sample_rate / samples)
    if outputs[0]["rtf"] is not None:
        stats["rtfs"].append(outputs[0]["rtf"])
    # Each timing describes a whole batched window, not an individual item.
    if outputs[0].get("cgl_ms"):
        stats.setdefault("cgl_ms", []).extend(outputs[0]["cgl_ms"])
    if "ttfc_ms" in outputs[0]:
        stats.setdefault("ttfc_ms", []).append(outputs[0]["ttfc_ms"])
        stats.setdefault("ttfc_w_ms", []).append(outputs[0]["ttfc_w_ms"])
    return list(zip(batch, outputs))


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
    configure_sampling(model, args)
    configure_streaming(model, args)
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
            sampling_scheduler=model.generator.sampling_scheduler,
            sampling_power=model.generator.sampling_power,
        )
        speaker_vector = load_speaker_vector(args.speaker_vector, device, model.spk_emb_dim)
        style_vector = load_style_vector(args.style_vector, device, model.style_emb_dim)
    print(f"Saving generated audio to: {output_dir}")

    vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, device=device)

    skipped = 0
    stats = {"rtfs": [], "rtfs_w": [], "gpu_retries": 0, "failed": 0, "splits": 0}
    memory_estimator = MemoryEstimator()
    recovery_kwargs = dict(
        speaker_vector=speaker_vector,
        style_vector=style_vector,
        memory_estimator=memory_estimator,
        max_oom_wait_seconds=args.max_oom_wait_seconds,
        sample_rate=args.sample_rate,
        stats=stats,
        synth_kwargs=dict(
            n_timesteps=args.n_timesteps,
            temperature=args.temperature,
            length_scale=args.length_scale,
            generation_mode=generation_mode,
            lang=args.lang,
            precision=args.precision,
            spk_guidance_scale=args.spk_guidance_scale,
            style_guidance_scale=args.style_guidance_scale,
            **reward_kwargs_from_args(args),
        ),
    )

    pending = []
    for index, item in enumerate(texts):
        item = {**item, "index": index}
        if args.skip_existing and (output_dir / f"{output_filename(item)}.wav").is_file():
            skipped += 1
            continue
        pending.append(item)

    batches = build_batches(pending, args.batch_size, args.length_bucketing)
    with tqdm(total=len(pending)) as progress:
        for batch in batches:
            for item, output in synthesise_with_recovery(batch, model, vocoder, device, **recovery_kwargs):
                save_to_folder(
                    output_filename(item),
                    output,
                    output_dir,
                    args.sample_rate,
                )
            progress.update(len(batch))

    if args.skip_existing and skipped:
        print(f"Skipped {skipped} item(s) with an existing output WAV.")
    if stats["splits"]:
        print(
            f"Split {stats['splits']} batch(es) that did not fit on {device}; "
            f"a smaller --batch-size avoids paying for the failed attempt."
        )
    if stats["gpu_retries"]:
        print(f"Recovered {stats['gpu_retries']} item(s) on {device} after a cache-clear retry.")
    if stats["failed"]:
        print(
            f"Skipped {stats['failed']} item(s) that did not fit on {device}; "
            f"re-run them once it has more free memory."
        )
    print(f"Generator schedule steps: {args.n_timesteps}")
    if args.batch_size > 1:
        print(f"Batch size: {args.batch_size} ({len(batches)} batches; RTF is reported per batch)")
    if stats["rtfs"]:
        print(f"Mean RTF:\t\t\t\t{np.mean(stats['rtfs']):.6f} ± {np.std(stats['rtfs']):.6f}")
    if stats["rtfs_w"]:
        print(f"Mean RTF Waveform (incl. vocoder):\t{np.mean(stats['rtfs_w']):.6f} ± {np.std(stats['rtfs_w']):.6f}")

    report_cgl(stats.get("cgl_ms", []))
    report_ttfc(stats.get("ttfc_ms", []), stats.get("ttfc_w_ms", []))


if __name__ == "__main__":
    main()

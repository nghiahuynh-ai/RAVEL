#!/usr/bin/env python3
"""Generate one continuous MoMoVoice WAV for each long-text input.

Text chunking follows the punctuation-aware UTF-8 byte packing used by F5-TTS,
which in turn uses Amphion's inference preprocessor. Each chunk is synthesized
independently and the resulting waveforms are joined with a short cross-fade.
"""

from __future__ import annotations

import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

import generate_by_metadata
from momovoice.cli import load_speaker_vector, load_style_vector
from momovoice.vocos import load_vocos


DEFAULT_MAX_CHARS = 135
DEFAULT_CROSS_FADE_DURATION = 0.15


def chunk_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Pack punctuation-delimited text into UTF-8-byte-limited chunks.

    This mirrors the chunking algorithm in F5-TTS's current inference
    preprocessor, sourced there from Amphion. It prefers punctuation boundaries
    and measures text as UTF-8 bytes for multilingual input.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")

    chunks: list[str] = []
    current = ""
    sentences = re.split(r"(?<=[;:,.!?])\s+|(?<=[；：，。！？])", text)
    for sentence in sentences:
        if not sentence:
            continue
        if len(current.encode("utf-8")) + len(sentence.encode("utf-8")) <= max_chars:
            current += (
                sentence + " "
                if sentence and len(sentence[-1].encode("utf-8")) == 1
                else sentence
            )
        else:
            if current:
                chunks.append(current.strip())
            current = (
                sentence + " "
                if sentence and len(sentence[-1].encode("utf-8")) == 1
                else sentence
            )
    if current:
        chunks.append(current.strip())
    return chunks


def cross_fade_waveforms(
    waveforms: list[np.ndarray], sample_rate: int, duration: float
) -> np.ndarray:
    """Join waveforms with F5-TTS-style linear cross-fades."""
    if not waveforms:
        raise ValueError("Cannot join an empty waveform list.")
    if duration < 0:
        raise ValueError("cross-fade duration cannot be negative")

    combined = np.asarray(waveforms[0], dtype=np.float32).reshape(-1)
    requested_overlap = int(duration * sample_rate)
    for waveform in waveforms[1:]:
        following = np.asarray(waveform, dtype=np.float32).reshape(-1)
        overlap = min(requested_overlap, len(combined), len(following))
        if overlap <= 0:
            combined = np.concatenate((combined, following))
            continue
        fade_out = np.linspace(1.0, 0.0, overlap)
        fade_in = np.linspace(0.0, 1.0, overlap)
        transition = combined[-overlap:] * fade_out + following[:overlap] * fade_in
        combined = np.concatenate((combined[:-overlap], transition, following[overlap:]))
    return combined


def expand_long_texts(texts: list[dict], max_chars: int) -> list[dict]:
    """Expand each source item into ordered synthesis chunks."""
    expanded: list[dict] = []
    for source_index, source in enumerate(texts):
        chunks = chunk_text(source["text"], max_chars=max_chars)
        if not chunks:
            continue
        for chunk_index, text in enumerate(chunks):
            expanded.append(
                {
                    **source,
                    "text": text,
                    "source_index": source_index,
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunks),
                    # generate.py's recovery helpers require a unique item index.
                    "index": len(expanded),
                }
            )
    return expanded


def load_long_texts(args) -> list[dict]:
    """Load inputs, treating a plain text file as one continuous document.

    Pipe-delimited files keep ``generate.py``'s filelist behavior so each row
    can retain its output name and optional conditioning vectors.
    """
    if not args.text_file or args.texts:
        return generate_by_metadata.load_texts(args)

    text_path = Path(args.text_file)
    if not text_path.is_file():
        raise FileNotFoundError(f"Text file not found: {text_path}")
    document = text_path.read_text(encoding="utf-8").strip()
    nonempty_lines = [line for line in document.splitlines() if line.strip()]
    if any("|" in line for line in nonempty_lines):
        return generate_by_metadata.load_texts(args)
    if not document:
        raise ValueError("No texts provided to synthesize.")

    should_normalize = args.lang == "vi" and getattr(args, "text_normalize", False)
    text = generate_by_metadata.text_normalize(document) if should_normalize else document
    return [{"text": text, "basename": text_path.stem}]


def parse_args():
    parser = generate_by_metadata.build_argument_parser(
        description=(
            "MoMoVoice long-text synthesis using F5-TTS/Amphion chunking and "
            "cross-faded waveform concatenation."
        ),
        text_file_help=(
            "Plain text document to synthesize as one WAV, or a pipe-delimited "
            "filelist using generate.py's per-row formats."
        ),
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="Maximum UTF-8 byte length of each generated text chunk.",
    )
    parser.add_argument(
        "--cross-fade-duration",
        type=float,
        default=DEFAULT_CROSS_FADE_DURATION,
        help="Seconds of linear cross-fade between adjacent generated chunks.",
    )
    parser.add_argument(
        "--save-chunks",
        action="store_true",
        help="Also save each generated chunk beside the combined WAV.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.max_chars < 1:
        parser.error("--max-chars must be at least 1.")
    if args.cross_fade_duration < 0:
        parser.error("--cross-fade-duration cannot be negative.")
    args.sample_rate = 24000
    return args


def _output_directory(args, texts, model, device: str, generation_mode: str):
    per_item_vectors = ["speaker_vector_path" in item for item in texts]
    if any(per_item_vectors) and not all(per_item_vectors):
        raise ValueError(
            "A text file cannot mix metadata rows with per-item speaker/style "
            "vectors and rows without them."
        )

    if all(per_item_vectors):
        return generate_by_metadata.metadata_output_dir(args.output_dir, args.text_file), None, None

    speaker_index = generate_by_metadata.output_vector_index(args.speaker_vector, "speaker")
    style_index = generate_by_metadata.output_vector_index(args.style_vector, "style")
    output_dir = generate_by_metadata.generation_output_dir(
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
    speaker_vector = load_speaker_vector(
        args.speaker_vector, device, model.spk_emb_dim
    )
    style_vector = load_style_vector(args.style_vector, device, model.style_emb_dim)
    return output_dir, speaker_vector, style_vector


def _save_chunk(
    output_dir: Path,
    source_name: str,
    item: dict,
    output: dict,
    sample_rate: int,
):
    chunk_dir = output_dir / f"{source_name}_chunks"
    width = max(4, len(str(item["chunk_count"])))
    generate_by_metadata.save_to_folder(
        f"{item['chunk_index']:0{width}d}", output, chunk_dir, sample_rate
    )


def main():
    args = parse_args()
    device = generate_by_metadata.resolve_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    texts = load_long_texts(args)
    generate_by_metadata.warn_duplicate_output_names(texts)
    model = generate_by_metadata.load_momovoice_model(
        args.momovoice_checkpoint,
        device=device,
        vocoder="vocos",
        sample_rate=args.sample_rate,
    )
    generate_by_metadata.configure_sampling(model, args)
    generate_by_metadata.configure_streaming(model, args)
    generation_mode = args.generation_mode or getattr(
        model.generator, "inference_mode", "parallel"
    )
    output_dir, speaker_vector, style_vector = _output_directory(
        args, texts, model, device, generation_mode
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving generated audio to: {output_dir}")

    pending_sources: list[dict] = []
    skipped_existing = 0
    for source_index, source in enumerate(texts):
        source = {**source, "index": source_index}
        output_path = output_dir / f"{generate_by_metadata.output_filename(source)}.wav"
        if args.skip_existing and output_path.is_file():
            skipped_existing += 1
            continue
        pending_sources.append(source)

    chunks = expand_long_texts(pending_sources, args.max_chars)
    if not chunks and pending_sources:
        raise ValueError("Long-text chunking produced no text to synthesize.")
    print(
        f"Split {len(pending_sources)} input item(s) into {len(chunks)} chunk(s) "
        f"with a {args.max_chars}-byte limit."
    )

    vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, device=device)
    stats = {"rtfs": [], "rtfs_w": [], "gpu_retries": 0, "failed": 0, "splits": 0}
    recovery_kwargs = dict(
        speaker_vector=speaker_vector,
        style_vector=style_vector,
        memory_estimator=generate_by_metadata.MemoryEstimator(),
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
            **generate_by_metadata.reward_kwargs_from_args(args),
        ),
    )

    generated: dict[int, dict[int, tuple[dict, dict]]] = defaultdict(dict)
    batches = generate_by_metadata.build_batches(chunks, args.batch_size, args.length_bucketing)
    with tqdm(total=len(chunks), desc="Generating chunks") as progress:
        for batch in batches:
            results = generate_by_metadata.synthesise_with_recovery(
                batch, model, vocoder, device, **recovery_kwargs
            )
            for item, output in results:
                generated[item["source_index"]][item["chunk_index"]] = (item, output)
            progress.update(len(batch))

    written = 0
    for source_index, source in enumerate(pending_sources):
        source_chunks = generated.get(source_index, {})
        expected = next(
            (item["chunk_count"] for item in chunks if item["source_index"] == source_index),
            0,
        )
        if len(source_chunks) != expected:
            warnings.warn(
                f"Skipping combined output {generate_by_metadata.output_filename(source)!r}: "
                f"generated {len(source_chunks)}/{expected} chunks.",
                RuntimeWarning,
                stacklevel=1,
            )
            continue
        ordered = [source_chunks[index] for index in range(expected)]
        waveform = cross_fade_waveforms(
            [output["waveform"] for _, output in ordered],
            args.sample_rate,
            args.cross_fade_duration,
        )
        filename = generate_by_metadata.output_filename(source)
        sf.write(output_dir / f"{filename}.wav", waveform, args.sample_rate, "PCM_24")
        if args.save_chunks:
            for item, output in ordered:
                _save_chunk(output_dir, filename, item, output, args.sample_rate)
        written += 1

    if skipped_existing:
        print(f"Skipped {skipped_existing} item(s) with an existing output WAV.")
    if stats["splits"]:
        print(f"Split {stats['splits']} batch(es) after an out-of-memory error.")
    if stats["gpu_retries"]:
        print(f"Recovered {stats['gpu_retries']} chunk(s) after a cache-clear retry.")
    if stats["failed"]:
        warnings.warn(
            f"Failed to generate {stats['failed']} chunk(s); their combined outputs "
            "were not written.",
            RuntimeWarning,
            stacklevel=1,
        )
    print(f"Wrote {written} combined long-text WAV file(s).")
    if stats["rtfs"]:
        print(f"Mean RTF:\t\t\t\t{np.mean(stats['rtfs']):.6f} ± {np.std(stats['rtfs']):.6f}")
    if stats["rtfs_w"]:
        print(
            "Mean RTF Waveform (incl. vocoder):\t"
            f"{np.mean(stats['rtfs_w']):.6f} ± {np.std(stats['rtfs_w']):.6f}"
        )

    generate_by_metadata.report_cgl(stats.get("cgl_ms", []))
    generate_by_metadata.report_ttfc(stats.get("ttfc_ms", []), stats.get("ttfc_w_ms", []))


if __name__ == "__main__":
    main()

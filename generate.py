#!/usr/bin/env python3
"""Synthesize speech end to end from text and a reference prompt.

``generate_by_metadata.py`` conditions on speaker and style vectors that were
extracted beforehand, which is what an evaluation filelist carries. This entry
point takes the prompt itself instead: reference speech goes through
w2v-BERT-2.0_SV for the speaker vector, and reference speech *or* a written
description of the delivery goes through CLSP for the style vector. Everything
downstream of the vectors - phonemisation, batching, out-of-memory recovery,
vocoding - is ``generate_by_metadata.py``'s, so the same conditioning gives the
same audio from either script.

    python generate.py \\
      --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \\
      --output-dir outputs/demo \\
      --ref-audio prompts/speaker.wav \\
      --text "Xin chào, đây là MoMoVoice."

    python generate.py \\
      --momovoice-checkpoint checkpoints/momovoice-en.ckpt \\
      --output-dir outputs/demo \\
      --speaker-audio prompts/speaker.wav \\
      --style-description "an excited young woman speaking quickly" \\
      --text "The quick brown fox jumps over the lazy dog."
"""

from __future__ import annotations

import gc
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

import generate_by_metadata
from momovoice.cli import load_speaker_vector, load_style_vector
from momovoice.vocos import load_vocos
from scripts.extract_speaker_vectors import load_audio as load_speaker_prompt
from scripts.extract_speaker_vectors import load_speaker_model
from scripts.extract_style_vectors import load_audio as load_style_prompt
from scripts.extract_style_vectors import load_clsp_model
from scripts.vector_extraction import autocast_for, save_vector


PROJECT_ROOT = Path(__file__).resolve().parent

# The published inference pair: s3.yaml selects config_prune_tea.json, whose encoder
# weights ship inside model_lmft_0.14.pth, so no separate upstream download is needed.
DEFAULT_SPEAKER_REPOSITORY = PROJECT_ROOT.parent / "w2v-BERT-2.0_SV"
DEFAULT_SPEAKER_CHECKPOINT_NAME = "model_lmft_0.14.pth"
DEFAULT_SPEAKER_CONFIG_NAME = "s3.yaml"
DEFAULT_CLSP_MODEL_ID = "yfyeung/CLSP"

# CLSP is trained at 16 kHz, the rate scripts/extract_style_vectors.py resamples to.
CLSP_SAMPLE_RATE = 16000

# Marks a filelist style field as a written description rather than a path to a clip.
STYLE_DESCRIPTION_PREFIX = "text:"


def split_style_source(field: str | None) -> tuple[str | None, str | None]:
    """Return the ``(style_audio, style_description)`` a row's style field stands for.

    A description is marked rather than guessed: a mistyped path would otherwise be
    embedded as prose and produce plausible-sounding audio for the wrong prompt.
    """
    if field is None:
        return None, None
    if field.startswith(STYLE_DESCRIPTION_PREFIX):
        description = field[len(STYLE_DESCRIPTION_PREFIX) :].strip()
        if not description:
            raise ValueError(f"Empty style description in {field!r}.")
        return None, description
    return field, None


def parse_prompt_line(line: str, line_number: int, text_path: Path) -> tuple[str | None, str | None, str]:
    """Split one filelist row into ``(speaker_audio, style_field, text)``."""
    fields = [field.strip() for field in line.split("|")]
    if len(fields) == 1:
        return None, None, fields[0]
    if not all(fields):
        raise ValueError(f"Invalid row at {text_path}:{line_number}: every field must be non-empty.")
    if len(fields) == 2:
        reference, text = fields
        return reference, reference, text
    if len(fields) == 3:
        speaker_audio, style_field, text = fields
        return speaker_audio, style_field, text
    raise ValueError(
        f"Invalid row at {text_path}:{line_number}. Expected text, ref_audio|text, or "
        "speaker_audio|style_audio|text. Four-field rows already name extracted "
        "vectors, so synthesize those with generate_by_metadata.py."
    )


def build_prompt_output_names(rows: list[dict]) -> dict[int, str | None]:
    """Name each row after the prompt clip it conditions on.

    A row with no prompt of its own is left unnamed and falls back to its index, the
    way a plain ``--text`` run does. One clip usually drives a whole file of texts,
    so a stem that several rows share is separated by line number - the same
    disambiguation ``scripts/eval_filelist.py`` applies to evaluation filelists.
    """
    stems = {
        row["line_number"]: Path(prompt).stem if (prompt := row["speaker_audio"] or row["style_audio"]) else None
        for row in rows
    }
    counts = Counter(stem for stem in stems.values() if stem is not None)
    return {
        line_number: None if stem is None else (stem if counts[stem] == 1 else f"{stem}_r{line_number:06d}")
        for line_number, stem in stems.items()
    }


def load_prompt_filelist(args) -> list[dict]:
    """Read a text file whose rows may carry their own reference prompts."""
    text_path = Path(args.text_file)
    if not text_path.is_file():
        raise FileNotFoundError(f"Text file not found: {text_path}")

    should_normalize = args.lang == "vi" and getattr(args, "text_normalize", False)
    rows = []
    with text_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            speaker_audio, style_field, text = parse_prompt_line(line, line_number, text_path)
            text = generate_by_metadata.text_normalize(text) if should_normalize else text
            if not text:
                continue
            style_audio, style_description = split_style_source(style_field)
            rows.append(
                {
                    "line_number": line_number,
                    "text": text,
                    "speaker_audio": speaker_audio,
                    "style_audio": style_audio,
                    "style_description": style_description,
                }
            )

    names = build_prompt_output_names(rows)
    return [{**row, "basename": names[row.pop("line_number")]} for row in rows]


def load_prompted_texts(args) -> list[dict]:
    """Return the texts to synthesize, each with whatever prompts its row named."""
    if args.texts:
        texts = [
            {"text": text.strip(), "basename": None, "speaker_audio": None, "style_audio": None, "style_description": None}
            for text in args.texts
            if text.strip()
        ]
    elif args.text_file:
        texts = load_prompt_filelist(args)
    else:
        texts = [
            {"text": text, "basename": None, "speaker_audio": None, "style_audio": None, "style_description": None}
            for text in generate_by_metadata.DEFAULT_TEXTS[args.lang]
        ]

    if args.max_texts is not None:
        texts = texts[: args.max_texts]
    if not texts:
        raise ValueError("No texts provided to synthesize.")
    return texts


def prompt_sources(item: dict, args) -> tuple[str | None, str | None, str | None]:
    """Return the ``(speaker_audio, style_audio, style_description)`` for one row.

    A row's own prompts win over the ones named on the command line, and the two
    conditionings are resolved separately so a run can hold the voice fixed while
    the delivery varies, or the other way round. ``--ref-audio`` is the prompt for
    whichever of the two nothing more specific was given for.
    """
    speaker_audio = item["speaker_audio"] or args.speaker_audio or args.ref_audio
    style_audio, style_description = item["style_audio"], item["style_description"]
    if style_audio is None and style_description is None:
        style_description = args.style_description
        style_audio = args.style_audio or (None if style_description else args.ref_audio)
    return speaker_audio, style_audio, style_description


def as_condition_vector(vector, expected_dim: int, name: str, source: str):
    """Validate one freshly extracted ``(1, dim)`` conditioning vector."""
    vector = vector.reshape(1, -1).float()
    if vector.shape[1] != expected_dim:
        raise ValueError(
            f"The {name} encoder returned a {vector.shape[1]}-dimensional vector for {source}, "
            f"but this checkpoint conditions on {expected_dim} dimensions."
        )
    if not torch.isfinite(vector).all():
        raise ValueError(f"The {name} encoder returned non-finite values for {source}.")
    return vector


class PromptEncoder:
    """Embed reference prompts into the vectors MoMoVoice conditions on.

    Reference speech goes through w2v-BERT-2.0_SV for the speaker vector and
    through CLSP for the style vector; a written description of the delivery goes
    through CLSP's text encoder instead. These are the models
    ``scripts/extract_speaker_vectors.py`` and ``scripts/extract_style_vectors.py``
    write filelist vectors with, called the same way and left unnormalised, so a
    prompt embedded here matches the ``.npy`` a training run was conditioned on.

    Each model is loaded on first use and released by :meth:`close`, and one vector
    is kept per distinct prompt, since a filelist usually points many rows at the
    same clip. Prompts are embedded one at a time rather than batched: both models
    pool over the padded length of a batch, so batching would make a clip's vector
    depend on what happened to be embedded beside it.
    """

    def __init__(self, device, *, repository_path, checkpoint_path, config_path, clsp_model_id, precision="fp32"):
        self.device = torch.device(device)
        self.repository_path = repository_path
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.clsp_model_id = clsp_model_id
        self.precision = precision
        self.speaker_model = None
        self.speaker_sample_rate = None
        self.speaker_max_samples = None
        self.clsp_model = None
        self.vectors: dict[tuple[str, str], torch.Tensor] = {}

    def _speaker(self):
        if self.speaker_model is None:
            for label, path in (
                ("Speaker checkpoint", self.checkpoint_path),
                ("Speaker-model config", self.config_path),
            ):
                if not Path(path).is_file():
                    raise FileNotFoundError(f"{label} not found: {path}")
            print(f"Loading the w2v-BERT-2.0_SV speaker encoder from {self.checkpoint_path}")
            (
                self.speaker_model,
                self.speaker_sample_rate,
                self.speaker_max_samples,
            ) = load_speaker_model(self.repository_path, self.checkpoint_path, self.config_path, self.device)
        return self.speaker_model

    def _clsp(self):
        if self.clsp_model is None:
            print(f"Loading the CLSP style encoder from {self.clsp_model_id}")
            self.clsp_model = load_clsp_model(self.clsp_model_id, self.device)
        return self.clsp_model

    def _cached(self, key: tuple[str, str], embed):
        vector = self.vectors.get(key)
        if vector is None:
            vector = embed()
            self.vectors[key] = vector
        return vector

    @torch.inference_mode()
    def _embed_speaker(self, audio_path: str):
        model = self._speaker()
        # The model runs its own feature extraction on CPU, so it wants a CPU waveform;
        # handing it a device tensor only makes it copy back.
        waveform = load_speaker_prompt(audio_path, self.speaker_sample_rate, self.speaker_max_samples)
        with autocast_for(self.precision, self.device):
            return model(waveform[None]).float()

    @torch.inference_mode()
    def _embed_style_audio(self, audio_path: str):
        model = self._clsp()
        waveform = load_style_prompt(audio_path, CLSP_SAMPLE_RATE).to(self.device)
        audio_lens = torch.tensor([waveform.shape[-1]], device=self.device)
        with autocast_for(self.precision, self.device):
            # freeze_audio_encoder skips the encoder's torch.set_grad_enabled(True),
            # which would otherwise try to save inference-mode tensors for backward.
            audio_embedding, _, _ = model(audio=waveform[None], audio_lens=audio_lens, freeze_audio_encoder=True)
        return audio_embedding.float()

    @torch.inference_mode()
    def _embed_style_description(self, description: str):
        model = self._clsp()
        with autocast_for(self.precision, self.device):
            # CLSP tokenizes inside forward and moves the ids to its own device.
            _, text_embedding, _ = model(text=[description], freeze_text_encoder=True)
        return text_embedding.float()

    def speaker_vector(self, audio_path: str):
        return self._cached(("speaker", audio_path), lambda: self._embed_speaker(audio_path))

    def style_vector_from_audio(self, audio_path: str):
        return self._cached(("style-audio", audio_path), lambda: self._embed_style_audio(audio_path))

    def style_vector_from_description(self, description: str):
        return self._cached(("style-text", description), lambda: self._embed_style_description(description))

    def close(self):
        """Release both encoders before the generator runs.

        They are only needed until every prompt has been embedded, and dropping
        them gives the generator back the several gigabytes they hold - which is
        what keeps a long batch from having to be split.
        """
        self.speaker_model = None
        self.clsp_model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def resolve_speaker_vector(speaker_audio, model, encoder, override):
    """Return one row's speaker vector, and the prompt it was extracted from.

    An override is a vector that already exists on disk rather than a prompt, so it
    reports no source and is not written out again by ``--save-vectors``. A
    checkpoint built without speaker conditioning takes no vector at all, and a
    prompt named for it is simply unused - ``--speaker-vector`` is the one the
    loader rejects outright, since naming a file that cannot be used is a mistake.
    """
    if model.spk_emb_dim == 0:
        return None, None
    if override is not None:
        return override, None
    if not speaker_audio:
        raise ValueError(
            "No reference speech for the speaker vector. Pass --ref-audio or --speaker-audio, "
            "give the row its own prompt, or name an extracted vector with --speaker-vector."
        )
    return (
        as_condition_vector(encoder.speaker_vector(speaker_audio), model.spk_emb_dim, "speaker", speaker_audio),
        speaker_audio,
    )


def resolve_style_vector(style_audio, style_description, model, encoder, override):
    """Return one row's style vector, and the prompt it was extracted from."""
    if model.style_emb_dim == 0:
        return None, None
    if override is not None:
        return override, None
    if style_description:
        vector = encoder.style_vector_from_description(style_description)
        source = f"{STYLE_DESCRIPTION_PREFIX}{style_description}"
    elif style_audio:
        vector = encoder.style_vector_from_audio(style_audio)
        source = style_audio
    else:
        raise ValueError(
            "No style prompt. Pass --ref-audio, --style-audio or --style-description, "
            "give the row its own prompt, or name an extracted vector with --style-vector."
        )
    return as_condition_vector(vector, model.style_emb_dim, "style", source), source


def attach_condition_vectors(texts: list[dict], args, model, encoder, device) -> list[dict]:
    """Embed every row's prompts and attach the vectors it will be synthesized with.

    This runs to completion before the generator is reached so that the prompt
    encoders can be released first, and so that an unreadable prompt or a
    dimension mismatch fails the run before any audio has been written.
    """
    speaker_override = load_speaker_vector(args.speaker_vector, device, model.spk_emb_dim) if args.speaker_vector else None
    style_override = load_style_vector(args.style_vector, device, model.style_emb_dim) if args.style_vector else None

    conditioned = []
    for item in tqdm(texts, desc="Embedding prompts"):
        speaker_audio, style_audio, style_description = prompt_sources(item, args)
        speaker_vector, speaker_source = resolve_speaker_vector(speaker_audio, model, encoder, speaker_override)
        style_vector, style_source = resolve_style_vector(style_audio, style_description, model, encoder, style_override)
        conditioned.append(
            {
                **item,
                "speaker_vector": speaker_vector,
                "style_vector": style_vector,
                "speaker_source": speaker_source,
                "style_source": style_source,
            }
        )
    return conditioned


def prompt_vector_stem(source: str) -> str:
    """Name the file a prompt's vector is saved to."""
    if source.startswith(STYLE_DESCRIPTION_PREFIX):
        description = source[len(STYLE_DESCRIPTION_PREFIX) :]
        digest = hashlib.sha1(description.encode("utf-8")).hexdigest()[:8]
        return f"description_{digest}"
    return Path(source).stem


def save_prompt_vectors(texts: list[dict], directory: str) -> None:
    """Write each distinct prompt's vector, so a later run can skip the encoders.

    The files are what ``scripts/extract_*_vectors.py`` would have written for the
    same prompt, so they can be named in a filelist or passed to
    ``generate_by_metadata.py``.
    """
    directory = Path(directory)
    written: dict[Path, str] = {}
    for item in texts:
        for name in ("speaker", "style"):
            vector, source = item.get(f"{name}_vector"), item.get(f"{name}_source")
            if vector is None or source is None:
                continue
            path = directory / f"{prompt_vector_stem(source)}.{name}.npy"
            if path in written:
                if written[path] != source:
                    raise ValueError(
                        f"{written[path]!r} and {source!r} would both be saved as {path}; "
                        "rename one of the prompts."
                    )
                continue
            save_vector(vector.reshape(-1).cpu().numpy(), path)
            written[path] = source
    if written:
        print(f"Wrote {len(written)} prompt vector(s) to {directory}")


def parse_args():
    parser = generate_by_metadata.build_argument_parser(
        description=(
            "MoMoVoice end-to-end synthesis: speaker conditioning is extracted from "
            "reference speech with w2v-BERT-2.0_SV, style conditioning from reference "
            "speech or a written description with CLSP."
        ),
        text_file_help=(
            "Path to a text file. Lines may be text, ref_audio|text, or "
            "speaker_audio|style_audio|text, where a style field may instead be "
            f"'{STYLE_DESCRIPTION_PREFIX}<description of the delivery>'."
        ),
    )
    prompts = parser.add_argument_group("reference prompts")
    prompts.add_argument(
        "--ref-audio",
        help="Reference speech conditioning both the voice and the delivery.",
    )
    prompts.add_argument(
        "--speaker-audio",
        help="Reference speech for the voice only; overrides --ref-audio.",
    )
    style_prompt = prompts.add_mutually_exclusive_group()
    style_prompt.add_argument(
        "--style-audio",
        help="Reference speech for the delivery only; overrides --ref-audio.",
    )
    style_prompt.add_argument(
        "--style-description",
        help=(
            "Written description of the delivery, embedded with CLSP's text encoder "
            "instead of a style prompt clip (e.g. 'a calm older man speaking slowly')."
        ),
    )

    encoders = parser.add_argument_group("prompt encoders")
    encoders.add_argument(
        "--speaker-repository",
        default=str(DEFAULT_SPEAKER_REPOSITORY),
        help="Path to a clone of ZXHY-82/w2v-BERT-2.0_SV.",
    )
    encoders.add_argument(
        "--speaker-encoder-checkpoint",
        default=None,
        help=f"w2v-BERT-2.0_SV .pth checkpoint (default: {DEFAULT_SPEAKER_CHECKPOINT_NAME} in --speaker-repository).",
    )
    encoders.add_argument(
        "--speaker-encoder-config",
        default=None,
        help=f"Matching w2v-BERT-2.0_SV YAML (default: {DEFAULT_SPEAKER_CONFIG_NAME} in --speaker-repository).",
    )
    encoders.add_argument(
        "--clsp-model-id",
        default=DEFAULT_CLSP_MODEL_ID,
        help="Hugging Face model ID or local path of the CLSP style encoder.",
    )
    encoders.add_argument(
        "--prompt-precision",
        choices=("fp32", "bf16"),
        default="fp32",
        help=(
            "Autocast precision for the two prompt encoders. bf16 measures 1.90x on "
            "CLSP and 0.88x on the speaker model at cosine 0.9999 against fp32; fp16 "
            "is not offered because CLSP's zipformer emits NaN under it."
        ),
    )
    encoders.add_argument(
        "--save-vectors",
        help="Directory to write each distinct prompt's extracted vector into.",
    )

    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    repository = Path(args.speaker_repository).expanduser()
    args.speaker_encoder_checkpoint = Path(
        args.speaker_encoder_checkpoint or repository / DEFAULT_SPEAKER_CHECKPOINT_NAME
    ).expanduser()
    args.speaker_encoder_config = Path(
        args.speaker_encoder_config or repository / DEFAULT_SPEAKER_CONFIG_NAME
    ).expanduser()

    args.sample_rate = 24000
    return args


def report(stats: dict, device: str, batches: list, n_timesteps: int, batch_size: int) -> None:
    """Print the same run summary ``generate_by_metadata.py`` ends with."""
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
    print(f"Generator schedule steps: {n_timesteps}")
    if batch_size > 1:
        print(f"Batch size: {batch_size} ({len(batches)} batches; RTF is reported per batch)")
    if stats["rtfs"]:
        print(f"Mean RTF:\t\t\t\t{np.mean(stats['rtfs']):.6f} ± {np.std(stats['rtfs']):.6f}")
    if stats["rtfs_w"]:
        print(f"Mean RTF Waveform (incl. vocoder):\t{np.mean(stats['rtfs_w']):.6f} ± {np.std(stats['rtfs_w']):.6f}")

    generate_by_metadata.report_cgl(stats.get("cgl_ms", []))
    generate_by_metadata.report_ttfc(stats.get("ttfc_ms", []), stats.get("ttfc_w_ms", []))


def main():
    args = parse_args()
    device = generate_by_metadata.resolve_device(args.device)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    texts = load_prompted_texts(args)
    generate_by_metadata.warn_duplicate_output_names(texts)
    model = generate_by_metadata.load_momovoice_model(
        args.momovoice_checkpoint,
        device=device,
        vocoder="vocos",
        sample_rate=args.sample_rate,
    )
    generate_by_metadata.configure_sampling(model, args)
    generate_by_metadata.configure_streaming(model, args)
    generation_mode = args.generation_mode or getattr(model.generator, "inference_mode", "parallel")

    # Unlike generate_by_metadata.py, the conditioning here is a prompt rather than a
    # numbered vector pair, so there is no run key to build a subdirectory from: the
    # generated audio lands directly in --output-dir.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving generated audio to: {output_dir}")

    # Skipping before extraction keeps a resumed run from embedding prompts for items
    # it is about to skip; each prompt costs a forward pass over the whole clip.
    skipped = 0
    pending = []
    for index, item in enumerate(texts):
        item = {**item, "index": index}
        if args.skip_existing and (output_dir / f"{generate_by_metadata.output_filename(item)}.wav").is_file():
            skipped += 1
            continue
        pending.append(item)

    encoder = PromptEncoder(
        device,
        repository_path=args.speaker_repository,
        checkpoint_path=args.speaker_encoder_checkpoint,
        config_path=args.speaker_encoder_config,
        clsp_model_id=args.clsp_model_id,
        precision=args.prompt_precision,
    )
    try:
        pending = attach_condition_vectors(pending, args, model, encoder, device)
    finally:
        encoder.close()
    if args.save_vectors:
        save_prompt_vectors(pending, args.save_vectors)

    vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, device=device)

    stats = {"rtfs": [], "rtfs_w": [], "gpu_retries": 0, "failed": 0, "splits": 0}
    recovery_kwargs = dict(
        # Every item carries its own conditioning, so there is no run-wide pair.
        speaker_vector=None,
        style_vector=None,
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

    batches = generate_by_metadata.build_batches(pending, args.batch_size, args.length_bucketing)
    with tqdm(total=len(pending), desc="Generating") as progress:
        for batch in batches:
            for item, output in generate_by_metadata.synthesise_with_recovery(
                batch, model, vocoder, device, **recovery_kwargs
            ):
                generate_by_metadata.save_to_folder(
                    generate_by_metadata.output_filename(item),
                    output,
                    output_dir,
                    args.sample_rate,
                )
            progress.update(len(batch))

    if args.skip_existing and skipped:
        print(f"Skipped {skipped} item(s) with an existing output WAV.")
    report(stats, device, batches, args.n_timesteps, args.batch_size)


if __name__ == "__main__":
    main()

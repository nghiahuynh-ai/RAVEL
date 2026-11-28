import math
import os
from pathlib import Path

import numpy as np
import torch


def iter_filelist(filelist_path, split_char="|"):
    """Yield four-column metadata, optionally followed by raw ``wer|mos`` scores.

    Streaming keeps callers off the multi-gigabyte filelists these corpora ship; the
    fields remain strings so existing indexed consumers and filelist writers work.
    """
    with open(filelist_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            fields = [field.strip() for field in line.split(split_char)]
            if len(fields) not in (4, 6) or not all(fields[:4]):
                raise ValueError(
                    f"Invalid metadata at {filelist_path}:{line_number}. "
                    "Expected audio_path|speaker_emb_path.npy|style_emb_path.npy|text"
                    " optionally followed by |wer|mos (unused score columns may be empty)."
                )
            for name, path in (("speaker embedding", fields[1]), ("style embedding", fields[2])):
                # splitext matches Path.suffix here but skips building a Path per line;
                # these filelists reach millions of entries.
                if os.path.splitext(path)[1].lower() != ".npy":
                    raise ValueError(
                        f"Invalid {name} path at {filelist_path}:{line_number}. Expected a .npy file."
                    )
            for name, score in zip(("WER", "MOS"), fields[4:]):
                if not score:
                    continue
                try:
                    finite = math.isfinite(float(score))
                except ValueError:
                    finite = False
                if not finite:
                    raise ValueError(
                        f"Invalid {name} score at {filelist_path}:{line_number}. "
                        f"Expected a finite number, got {score!r}."
                    )
            yield fields


def parse_filelist(filelist_path, split_char="|"):
    """Read metadata with optional raw ``wer|mos`` quality columns."""
    return list(iter_filelist(filelist_path, split_char))


def quality_scores_from_metadata(fields):
    """Keep fixed WER/MOS column positions, with blank scores represented by None."""
    if len(fields) != 6:
        return None, None
    return tuple(float(value) if value is not None and value != "" else None for value in fields[4:])


def load_embedding_vector(embedding_path, name):
    vector_path = Path(embedding_path)
    if not vector_path.is_file():
        raise FileNotFoundError(f"{name} file not found: {vector_path}")

    loaded = np.load(vector_path, allow_pickle=False)
    if not isinstance(loaded, np.ndarray):
        loaded.close()
        raise ValueError(f"{name} file must contain one array: {vector_path}")
    if loaded.ndim != 1 or loaded.size == 0:
        raise ValueError(f"{name} must have shape (dimension,), got {loaded.shape} in {vector_path}.")

    vector = np.array(loaded, dtype=np.float32, copy=True)
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} contains non-finite values: {vector_path}")
    return torch.from_numpy(vector)


def load_speaker_vector(speaker_vector_path):
    return load_embedding_vector(speaker_vector_path, "Speaker vector")


def load_style_vector(style_vector_path):
    return load_embedding_vector(style_vector_path, "Style vector")


def stack_vectors(vectors, name):
    dimensions = {vector.numel() for vector in vectors}
    if len(dimensions) != 1:
        raise ValueError(
            f"All {name} vectors in a batch must have the same dimension, got {sorted(dimensions)}."
        )
    return torch.stack(vectors)


def stack_speaker_vectors(speaker_vectors):
    return stack_vectors(speaker_vectors, "speaker")


def stack_style_vectors(style_vectors):
    return stack_vectors(style_vectors, "style")


def stack_quality_scores(batch):
    """Collate each available score column independently; active experts require it."""
    columns = []
    for name in ("wer", "mos"):
        values = [item.get(name) for item in batch]
        present = [value is not None for value in values]
        if not any(present):
            columns.append(None)
            continue
        if not all(present):
            raise ValueError(f"Cannot mix samples with and without {name.upper()} scores in a batch.")
        scores = torch.tensor(values, dtype=torch.float32)
        if not torch.isfinite(scores).all():
            raise ValueError(f"{name.upper()} scores must be finite float32 values.")
        columns.append(scores)
    return tuple(columns)

import os
from pathlib import Path

import numpy as np
import torch


def iter_filelist(filelist_path, split_char="|"):
    """Yield ``audio_path|speaker_emb_path|style_emb_path|text`` entries one at a time.

    Streaming keeps callers off the multi-gigabyte filelists these corpora ship; the
    validation below is identical to what ``parse_filelist`` has always applied.
    """
    with open(filelist_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            fields = [field.strip() for field in line.split(split_char)]
            if len(fields) != 4 or not all(fields):
                raise ValueError(
                    f"Invalid metadata at {filelist_path}:{line_number}. "
                    "Expected audio_path|speaker_emb_path.npy|style_emb_path.npy|text."
                )
            for name, path in (("speaker embedding", fields[1]), ("style embedding", fields[2])):
                # splitext matches Path.suffix here but skips building a Path per line;
                # these filelists reach millions of entries.
                if os.path.splitext(path)[1].lower() != ".npy":
                    raise ValueError(
                        f"Invalid {name} path at {filelist_path}:{line_number}. Expected a .npy file."
                    )
            yield fields


def parse_filelist(filelist_path, split_char="|"):
    """Read ``audio_path|speaker_emb_path|style_emb_path|text`` metadata."""
    return list(iter_filelist(filelist_path, split_char))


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

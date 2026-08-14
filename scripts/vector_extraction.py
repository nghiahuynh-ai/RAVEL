from pathlib import Path
from uuid import uuid4

import numpy as np

from momovoice.data.filelist import parse_filelist


def pending_entries(filelist_path, vector_field, overwrite=False):
    """Return filelist entries whose target vector needs extraction."""
    entries = parse_filelist(filelist_path)
    if overwrite:
        return entries
    return [entry for entry in entries if not Path(entry[vector_field]).is_file()]


def save_vector(vector, output_path):
    """Write one finite, one-dimensional float32 vector atomically."""
    output_path = Path(output_path)
    array = np.asarray(vector, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"Expected a one-dimensional vector, got {array.shape} for {output_path}.")
    if array.size == 0:
        raise ValueError(f"Cannot save an empty vector to {output_path}.")
    if not np.isfinite(array).all():
        raise ValueError(f"Cannot save non-finite values to {output_path}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.stem}.{uuid4().hex}.npy")
    try:
        np.save(temporary_path, array)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

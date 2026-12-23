"""Deterministic output names for evaluation filelists.

CV3-Eval and ZTTS1-Eval reuse the same audio basename across subsets, so a flat
``<stem>.wav`` naming silently overwrites most of the set: CV3-Eval's English
filelist has 7064 rows but only 626 distinct basenames.

``evaluate.py`` matches synthesized audio to manifest rows by *basename*, never
by the directory the clip sits in, so the disambiguation has to live in the
filename itself.  The subset directory is kept as well, purely so per-subset
breakdowns are a glob away.

``generate.py`` and ``scripts/rewrite_eval_filelist.py`` both derive names from
this module, so a synthesis run and its rewritten manifest always agree.  Keep
it dependency-free: the rewrite script runs in the evaluation environment.
"""

from collections import Counter
from pathlib import Path


# Evaluation sets whose filelists reuse basenames across subsets.  Every other
# dataset keeps the historical flat ``<stem>`` naming.
SUBDIR_SCOPED_DATASETS = frozenset({"CV3-Eval", "ZTTS1-Eval"})


def metadata_dataset_name(text_file: str | Path) -> str:
    """Return the dataset name encoded in a ``<dataset>-filelists`` directory."""
    parent_name = Path(text_file).parent.name
    return parent_name.removesuffix("-filelists") or parent_name


def subset_prefix(audio_path: str | Path, dataset_name: str) -> str:
    """Fold the subdirectories below the dataset root into a single name.

    ``<root>/CV3-Eval/data/cross_lingual_zeroshot/to_en/waveform/x.wav`` becomes
    ``cross_lingual_zeroshot_to_en_waveform``.  Returns ``""`` for datasets that
    are not subdirectory-scoped, and for paths that do not sit under the
    expected dataset root.
    """
    if dataset_name not in SUBDIR_SCOPED_DATASETS:
        return ""
    parts = Path(audio_path).parent.parts
    if dataset_name not in parts:
        return ""
    # Anchor on the last occurrence: the dataset directory sits inside a data
    # root that may repeat the name.
    subdirs = parts[len(parts) - parts[::-1].index(dataset_name) :]
    if subdirs and subdirs[0] == "data":
        subdirs = subdirs[1:]
    return "_".join(subdirs)


def source_path_from_line(line: str) -> str | None:
    """Return the source audio path a filelist row conditions on, if any.

    Mirrors ``generate_by_metadata.py``'s parsing: metadata rows are
    ``audio|speaker.npy|style.npy|text`` with optional ``|wer|mos``, and anything
    else with a separator is ``source_path|text``. Plain text lines have no source audio.
    """
    fields = [field.strip() for field in line.split("|")]
    if len(fields) in (4, 6) and all(fields[:4]):
        return fields[0]
    if len(fields) > 1:
        return line.rsplit("|", 1)[0].strip() or None
    return None


def _iter_rows(text_file: Path):
    """Yield ``(line_number, subset_prefix, stem)`` for every row with source audio."""
    dataset_name = metadata_dataset_name(text_file)
    with Path(text_file).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            source = source_path_from_line(line)
            if source is None:
                continue
            yield line_number, subset_prefix(source, dataset_name), Path(source).stem


def build_clip_names(text_file: str | Path) -> dict[int, str]:
    """Map each row's 1-based line number to the source *clip* it conditions on.

    Rows that share a prompt share a clip name, so a symlink farm keyed on this
    holds one entry per clip rather than one per row -- 4302 instead of 21192 for
    CV3-Eval, which matters because the data mount creates ~15 symlinks a second.
    Contrast :func:`build_output_names`, which identifies a synthesized row.
    """
    return {
        line_number: f"{prefix}_{stem}" if prefix else stem
        for line_number, prefix, stem in _iter_rows(Path(text_file))
    }


def build_output_names(text_file: str | Path) -> dict[int, str]:
    """Map each row's 1-based line number to its generated name.

    Subdirectory-scoped datasets get ``<subset>/<subset>_<stem>``, with
    ``_r<line>`` appended whenever a subset reuses a stem across rows: CV3-Eval's
    ``subjective_zeroshot`` pairs ten prompt clips with 564 texts each inside a
    single directory, so the directory alone cannot separate them.  Line numbers
    come from the raw file, so they are stable regardless of how a caller filters
    rows afterwards.
    """
    rows = list(_iter_rows(Path(text_file)))

    stem_counts = Counter((prefix, stem) for _, prefix, stem in rows)
    names: dict[int, str] = {}
    for line_number, prefix, stem in rows:
        if not prefix:
            names[line_number] = stem
            continue
        basename = f"{prefix}_{stem}"
        if stem_counts[(prefix, stem)] > 1:
            basename = f"{basename}_r{line_number:06d}"
        names[line_number] = f"{prefix}/{basename}"
    return names

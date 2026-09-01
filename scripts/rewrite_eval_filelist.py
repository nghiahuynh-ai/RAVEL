"""Rewrite an evaluation filelist so every row has a unique audio basename.

``evaluate.py`` matches synthesized audio, prompt audio and style vectors to
manifest rows by *basename*.  CV3-Eval and ZTTS1-Eval reuse basenames across
subsets, which makes the evaluator either bail out (``Ambiguous style vectors``)
or silently score the wrong pairing, so the manifest has to be restated with the
same unique names ``generate.py`` writes.

The rewrite does not copy audio: it builds a symlink farm of disambiguated names
and points the new manifest at it.  The farm holds one entry per source *clip*,
not per row -- ``parse_manifest`` only requires the speaker and style stems to
match each other, and the prompt audio behind 564 rows of the same speaker is
one clip.  That is 4302 links for CV3-Eval instead of 21192, which matters
because the data mount creates about fifteen symlinks a second (measured; the
limit is server-side, so threading the creates does not help).

The target field is written as a bare filename, which is what makes the row
unambiguous on its own.  ``parse_manifest`` only indexes *absolute* target
paths, so a bare name sends it to ``_infer_reference_audio_from_vector``, which
probes ``<root>/wavs/<name>`` relative to the speaker vector.  That is why the
audio links live in ``wavs/`` and the vectors in ``spks/`` and ``styles/``:
renaming those directories silently costs S-SIM its reference audio.

Typical use::

    python scripts/rewrite_eval_filelist.py \
        --filelist /astro/nghiahuynh/data/CV3-Eval-filelists/en.txt \
        --output-dir /astro/nghiahuynh/data/CV3-Eval-filelists-unique

Synthesize from the *original* filelist (generate.py derives the same names) and
evaluate with the rewritten one.
"""

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_filelist import (
    build_clip_names,
    build_output_names,
    metadata_dataset_name,
    subset_prefix,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--filelist", required=True, help="Path to the evaluation filelist.")
    parser.add_argument(
        "--output-dir",
        help=(
            "Directory for the symlink farm and the rewritten filelist. "
            "With --in-place, defaults to <filelist dir>/unique and holds only the farm."
        ),
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the filelist itself, keeping a <name>.orig backup of the original.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be written without creating anything.",
    )
    return parser.parse_args()


def read_rows(filelist: Path) -> list[tuple[int, list[str]]]:
    """Return ``(line_number, fields)`` for every vector-conditioned row."""
    rows = []
    with filelist.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            fields = [field.strip() for field in line.split("|")]
            if len(fields) != 4 or not all(fields):
                raise SystemExit(
                    f"{filelist}:{line_number} is not a vector-conditioned row. "
                    "Expected audio_path|speaker.npy|style.npy|text."
                )
            rows.append((line_number, fields))
    if not rows:
        raise SystemExit(f"No usable rows in {filelist}.")
    return rows


_DIRECTORY_ENTRIES: dict[Path, set[str]] = {}


def source_exists(path: Path) -> bool:
    """Check existence from one listing per directory.

    The data mount answers a stat in tens of milliseconds, so probing all
    21k paths of a CV3-Eval rewrite individually takes ~20 minutes.  The rows
    only span a few dozen directories, so list those instead.
    """
    entries = _DIRECTORY_ENTRIES.get(path.parent)
    if entries is None:
        try:
            entries = {child.name for child in path.parent.iterdir()}
        except OSError:
            entries = set()
        _DIRECTORY_ENTRIES[path.parent] = entries
    return path.name in entries


def link(source: Path, destination: Path) -> None:
    """Point *destination* at *source*, replacing a stale link if present."""
    try:
        destination.symlink_to(source)
    except FileExistsError:
        if destination.is_symlink() and destination.readlink() == source:
            return
        destination.unlink()
        destination.symlink_to(source)


def main():
    args = parse_args()
    filelist = Path(args.filelist).expanduser().resolve()
    if not filelist.is_file():
        raise SystemExit(f"Filelist not found: {filelist}")
    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    elif args.in_place:
        output_dir = filelist.parent / "unique"
    else:
        raise SystemExit("--output-dir is required unless --in-place is given.")
    manifest_path = filelist if args.in_place else output_dir / filelist.name
    backup_path = filelist.with_name(f"{filelist.name}.orig") if args.in_place else None

    rows = read_rows(filelist)
    names = build_output_names(filelist)
    clips = build_clip_names(filelist)
    dataset_name = metadata_dataset_name(filelist)

    basenames = [Path(names[line_number]).name for line_number, _ in rows]
    duplicates = [name for name, count in Counter(basenames).items() if count > 1]
    if duplicates:
        examples = ", ".join(sorted(duplicates)[:5])
        raise SystemExit(
            f"{len(duplicates)} output names are still not unique after rewriting "
            f"({examples}). eval_filelist.build_output_names needs a stronger "
            "discriminator for this filelist."
        )

    if not args.dry_run:
        for subdir in ("wavs", "spks", "styles"):
            (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    manifest_lines = []
    missing: list[str] = []
    links: dict[Path, Path] = {}
    for (line_number, fields), basename in zip(rows, basenames):
        audio, speaker_vector, style_vector, text = fields
        clip = clips[line_number]
        farm = (
            (audio, output_dir / "wavs" / f"{clip}{Path(audio).suffix or '.wav'}"),
            (speaker_vector, output_dir / "spks" / f"{clip}.npy"),
            (style_vector, output_dir / "styles" / f"{clip}.npy"),
        )
        for source_field, destination in farm:
            source = Path(source_field).expanduser()
            if not source.is_absolute():
                source = filelist.parent / source
            if source == destination:
                # Re-run against an already-rewritten filelist: the farm entry is
                # the source, and linking it to itself would destroy it.
                continue
            if not source_exists(source):
                missing.append(str(source))
                continue
            links[destination] = source
        # The target is a bare per-row filename; the vectors stay absolute so
        # _infer_reference_audio_from_vector can walk back to the clip audio.
        _, speaker_link, style_link = (destination for _, destination in farm)
        target_suffix = Path(audio).suffix or ".wav"
        manifest_lines.append(
            f"{basename}{target_suffix}|{speaker_link}|{style_link}|{text}"
        )

    if not args.dry_run:
        for destination, source in links.items():
            link(source, destination)

    subsets = Counter(
        subset_prefix(fields[0], dataset_name) or "(flat)" for _, fields in rows
    )
    print(f"Dataset: {dataset_name}")
    print(f"Rows: {len(rows)}   unique output names: {len(set(basenames))}")
    for subset, count in sorted(subsets.items()):
        print(f"  {subset}: {count}")
    if missing:
        print(f"WARNING: {len(missing)} source paths do not exist, e.g. {missing[0]}", file=sys.stderr)

    if args.dry_run:
        if backup_path is not None:
            print(f"[dry-run] would back up {filelist} to {backup_path}")
        print(f"[dry-run] would write {manifest_path} and {len(links)} symlinks under {output_dir}")
        print("[dry-run] first row:")
        print(f"  {manifest_lines[0]}")
        return

    if backup_path is not None:
        if backup_path.exists():
            print(f"Keeping existing backup {backup_path}")
        else:
            shutil.copy2(filelist, backup_path)
            print(f"Backed up {filelist} to {backup_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({len(manifest_lines)} rows, {len(links)} symlinks under {output_dir})")


if __name__ == "__main__":
    main()

"""Build a filelist restricted to entries whose speaker AND style vectors already exist.

Extraction runs for days over an 18M-line corpus, so a smaller, immediately-usable
training set has to be carved out of whatever has finished so far rather than waiting
for the whole corpus. This streams a source filelist the same way the extractors'
--skip-existing scan does - one directory listing per book, cached across the run - so
building the subset costs one pass over the corpus, not 18M individual stats.

A separate .wav -> .flac converter runs over the same corpus, so a vector can exist
for an entry whose audio_path has since been renamed out from under it - the vector
survives because it was written before the rename, but the training datamodules load
audio_path literally, with no .flac fallback the way the extractors have. So this also
resolves audio_path to whichever of the two currently exists and rewrites the entry to
name it, rather than handing training a filelist with dangling audio paths.

When more entries qualify than the target duration needs, keeps a uniform random
sample (reservoir sampling) instead of a prefix, so the result isn't biased toward
whichever directories happen to appear first in the file.
"""

import argparse
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.data.filelist import iter_filelist
from scripts.vector_extraction import (
    AUDIO_FALLBACK_SUFFIX,
    DIRECTORY_SCAN_WORKERS,
    PREFETCH_ENTRIES,
    batches,
    existing_names,
    split_target,
)


def resolve_audio_path(audio_path, listings):
    """Return ``audio_path`` rewritten to whichever of it or its .flac sibling exists.

    ``listings`` caches one directory listing per audio directory, same as the vector
    checks. Returns ``None`` if neither the filelist's own name nor its .flac sibling
    is present - the converter can catch a file mid-rename.
    """
    directory, name = split_target(audio_path)
    if directory not in listings:
        listings[directory] = existing_names(directory)
    names = listings[directory]
    if name in names:
        return audio_path
    stem, extension = os.path.splitext(name)
    if extension.lower() == AUDIO_FALLBACK_SUFFIX:
        return None
    fallback_name = stem + AUDIO_FALLBACK_SUFFIX
    if fallback_name in names:
        return os.path.join(directory, fallback_name)
    return None


def ready_entries(filelist_path):
    """Yield entries from ``filelist_path`` whose speaker vector, style vector, and
    audio are all present, with ``audio_path`` rewritten to the file that actually
    exists.

    Checks the speaker vector first and only looks up the style/audio directories for
    entries that already passed - style extraction is far ahead of speaker's, so this
    keeps the other listing volumes down to roughly what the speaker side needs anyway.
    """
    entries = iter_filelist(filelist_path)
    speaker_listings = {}
    style_listings = {}
    audio_listings = {}
    with ThreadPoolExecutor(max_workers=DIRECTORY_SCAN_WORKERS) as pool:
        for chunk in batches(entries, PREFETCH_ENTRIES):
            speaker_targets = [split_target(entry[1]) for entry in chunk]
            unlisted = [d for d in dict.fromkeys(d for d, _ in speaker_targets) if d not in speaker_listings]
            speaker_listings.update(zip(unlisted, pool.map(existing_names, unlisted)))

            speaker_ready = [
                entry for entry, (directory, name) in zip(chunk, speaker_targets)
                if name in speaker_listings[directory]
            ]
            if not speaker_ready:
                continue

            style_targets = [split_target(entry[2]) for entry in speaker_ready]
            unlisted = [d for d in dict.fromkeys(d for d, _ in style_targets) if d not in style_listings]
            style_listings.update(zip(unlisted, pool.map(existing_names, unlisted)))

            both_ready = [
                entry for entry, (directory, name) in zip(speaker_ready, style_targets)
                if name in style_listings[directory]
            ]
            if not both_ready:
                continue

            audio_directories = [split_target(entry[0])[0] for entry in both_ready]
            unlisted = [d for d in dict.fromkeys(audio_directories) if d not in audio_listings]
            audio_listings.update(zip(unlisted, pool.map(existing_names, unlisted)))

            for entry in both_ready:
                resolved = resolve_audio_path(entry[0], audio_listings)
                if resolved is not None:
                    yield (resolved, *entry[1:])


def reservoir_sample(items, capacity, rng):
    """Return a uniform random sample of up to ``capacity`` items from a stream.

    Algorithm R: makes one pass, needs no upfront count, and degrades to "keep
    everything" when the stream turns out smaller than ``capacity``.
    """
    reservoir = []
    for index, item in enumerate(items):
        if index < capacity:
            reservoir.append(item)
        else:
            slot = rng.randint(0, index)
            if slot < capacity:
                reservoir[slot] = item
    return reservoir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filelist", required=True, help="Source metadata: audio|speaker.npy|style.npy|text")
    parser.add_argument("--output", required=True, help="Path to write the filtered filelist")
    parser.add_argument(
        "--hours", type=float, default=None,
        help="Target duration in hours. Omit to keep every ready entry uncapped.",
    )
    parser.add_argument(
        "--mean-seconds", type=float, default=9.85,
        help="Mean clip duration used to convert --hours to an entry count (default: this "
        "corpus's measured mean, 9.85s/entry).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Reservoir-sampling seed (default: 0).")
    args = parser.parse_args()

    stream = ready_entries(args.filelist)
    ready_count = 0

    def counted():
        nonlocal ready_count
        for entry in stream:
            ready_count += 1
            yield entry

    if args.hours is None:
        sample = list(counted())
    else:
        capacity = round(args.hours * 3600 / args.mean_seconds)
        sample = reservoir_sample(counted(), capacity, random.Random(args.seed))
        sample.sort(key=lambda entry: entry[0])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for entry in sample:
            f.write("|".join(entry) + "\n")

    hours = len(sample) * args.mean_seconds / 3600
    print(
        f"{ready_count} of the source entries already had both vectors; "
        f"wrote {len(sample)} (~{hours:.0f}h at {args.mean_seconds}s/entry) to {output_path}"
    )


if __name__ == "__main__":
    main()

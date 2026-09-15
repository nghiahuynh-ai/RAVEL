import argparse
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, islice
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from tqdm.auto import tqdm

from momovoice.data.filelist import iter_filelist


# A converter rewrites these corpora from .wav to .flac while extraction runs, so an
# entry's audio can be absent, or caught half-written, between the filelist being
# built and read here. Skipping such a clip keeps a multi-hour run going; re-running
# picks it up once conversion settles, because existing vectors are skipped.
UNREADABLE_AUDIO_ERRORS = (OSError, RuntimeError, ValueError)

# Entries buffered while discovering which directories to list. These filelists
# interleave their shards, so even a small chunk names most of the output directories
# and their listings all overlap; buffering more would only delay the first batch.
PREFETCH_ENTRIES = 16_384

# Listings block on NFS round trips rather than the GIL, so overlap them.
DIRECTORY_SCAN_WORKERS = 16

# Batches are formed from a window this many batches long, sorted by length. A batch
# pads to its longest member, so mixing a 3 s clip with a 30 s one makes the model
# process ten times the audio it needs: measured 95.7% of padded samples were padding
# in filelist order, 4.0% after sorting.
BUCKET_BATCHES = 32

# Reads and writes on this mount cost ~580 ms and ~380 ms against ~25 ms of GPU time,
# and scale only ~1.3x with concurrency, so the win is overlapping them, not widening.
IO_WORKERS = 8

# That converter rewrites each shard in place, so a filelist written beforehand names a
# .wav whose audio now only exists as this sibling.
AUDIO_FALLBACK_SUFFIX = ".flac"


def audio_candidates(audio_path, preferred_suffix=None):
    """Return the paths to try for one entry, most likely first.

    The filelist's own path leads, unless a sibling in the same directory already
    resolved to ``preferred_suffix``. A failed open costs a full NFS lookup (~67 ms
    measured), so in an already-converted shard that reordering saves a round trip per
    clip - 335 hours across an 18M-entry filelist.
    """
    stem, extension = os.path.splitext(audio_path)
    if extension.lower() == AUDIO_FALLBACK_SUFFIX:
        return (audio_path,)
    fallback = stem + AUDIO_FALLBACK_SUFFIX
    if preferred_suffix == AUDIO_FALLBACK_SUFFIX:
        return (fallback, audio_path)
    return (audio_path, fallback)


def split_target(vector_path):
    """Split a target vector path into its directory and file name."""
    directory, name = os.path.split(vector_path)
    return directory or os.curdir, name


def existing_names(directory):
    """Return the names of the files in ``directory``.

    One listing per directory replaces one ``stat`` per target. These filelists live on
    NFS volumes where a lookup costs ~65 ms while a listing streams thousands per round
    trip, so stat'ing every target of a million-line filelist takes far longer than the
    extraction it is meant to skip. An unreadable directory lists nothing, which
    re-extracts rather than silently skipping.
    """
    try:
        with os.scandir(directory) as listing:
            return {entry.name for entry in listing if entry.is_file()}
    except OSError:
        return frozenset()


def shard_argument(value):
    """Parse ``i/n``: process only slice ``i`` of ``n``."""
    index, separator, count = value.partition("/")
    if not separator:
        raise argparse.ArgumentTypeError("expected INDEX/COUNT, for example 1/4")
    try:
        index, count = int(index), int(count)
    except ValueError:
        raise argparse.ArgumentTypeError("INDEX and COUNT must be integers") from None
    if count < 1 or not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"need 0 <= INDEX < COUNT and COUNT >= 1, got {value}")
    return index, count


def pending_entries(filelist_path, vector_field, overwrite=False, shard=(0, 1)):
    """Yield filelist entries whose target vector still needs extraction.

    Streams the filelist instead of materialising it: these lists reach millions of
    lines, where holding every entry costs minutes and tens of gigabytes before the
    first batch reaches the GPU.

    Each output directory is listed once, and the listings a chunk needs are issued
    together. A resumed run walks past finished entries at the speed of the slowest
    listing in each chunk rather than the sum of them, which is what otherwise lands
    on the first batch.

    ``shard`` takes an ``(index, count)`` slice of the filelist. Throughput here scales
    with processes but not with threads - decoding holds the GIL for ~209 ms of each
    clip's ~585 ms - so several runs over disjoint shards is how to use the machine.
    """
    entries = iter_filelist(filelist_path)
    shard_index, shard_count = shard
    if shard_count > 1:
        # Slice on line position, not on what is still pending, so the split stays the
        # same no matter how much each shard has already finished.
        entries = (entry for position, entry in enumerate(entries) if position % shard_count == shard_index)
    if overwrite:
        yield from entries
        return

    listings = {}
    with ThreadPoolExecutor(max_workers=DIRECTORY_SCAN_WORKERS) as pool:
        for chunk in batches(entries, PREFETCH_ENTRIES):
            targets = [split_target(entry[vector_field]) for entry in chunk]
            unlisted = [
                directory
                for directory in dict.fromkeys(directory for directory, _ in targets)
                if directory not in listings
            ]
            listings.update(zip(unlisted, pool.map(existing_names, unlisted)))
            for entry, (directory, name) in zip(chunk, targets):
                if name not in listings[directory]:
                    yield entry


def peek(entries):
    """Return the first entry and a stream that still yields it, or ``(None, stream)``.

    Lets a caller skip loading a model for an empty run without materialising the
    filelist behind ``pending_entries``.
    """
    iterator = iter(entries)
    for entry in iterator:
        return entry, chain((entry,), iterator)
    return None, iterator


def batches(entries, batch_size):
    """Yield consecutive batches from a stream of entries."""
    iterator = iter(entries)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def readable_audio(batch, load, preferred_suffixes=None, pool=None):
    """Load a batch's audio, dropping entries whose file cannot be read.

    Falls back to the .flac sibling before giving up, so clips already converted out
    from under the filelist still get vectors. Returns the surviving entries, their
    waveforms, and the ``(path, error)`` pairs that were skipped.

    ``preferred_suffixes`` maps a directory to the extension that last loaded from it;
    pass the same dict across batches so a converted shard costs one failed open in
    total rather than one per clip.
    """
    if preferred_suffixes is None:
        preferred_suffixes = {}

    def load_one(entry):
        audio_path = entry[0]
        directory = os.path.dirname(audio_path)
        failure = None
        for candidate in audio_candidates(audio_path, preferred_suffixes.get(directory)):
            try:
                waveform = load(candidate)
            except UNREADABLE_AUDIO_ERRORS as error:
                failure = failure or error
                continue
            preferred_suffixes[directory] = os.path.splitext(candidate)[1].lower()
            return waveform, None
        return None, failure

    loaded = pool.map(load_one, batch) if pool is not None else map(load_one, batch)
    entries, audio, unreadable = [], [], []
    for entry, (waveform, failure) in zip(batch, loaded):
        if waveform is None:
            unreadable.append((entry[0], failure))
            continue
        entries.append(entry)
        audio.append(waveform)
    return entries, audio, unreadable


def prefetch(items, transform, depth=1, workers=2):
    """Yield ``transform(item)`` with up to ``depth`` further items computed ahead.

    The extraction loop is otherwise strictly serial - read a batch, run the model,
    write its vectors, only then read the next batch - while the reads and writes are
    NFS round trips an order of magnitude longer than the GPU work between them.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inflight = deque()
        for item in items:
            inflight.append(pool.submit(transform, item))
            if len(inflight) > depth:
                yield inflight.popleft().result()
        while inflight:
            yield inflight.popleft().result()


def drain(futures, keep=0):
    """Retire finished writes until at most ``keep`` remain, re-raising any failure."""
    while len(futures) > keep:
        futures.popleft().result()


def save_vector(vector, output_path, created_directories=None):
    """Write one finite, one-dimensional float32 vector atomically.

    ``created_directories`` remembers the parents already made. On this mount the
    redundant mkdir and the post-rename existence check cost a round trip each
    (~62 ms measured), a quarter of the write; the rename leaves nothing to clean up,
    so only a failure pays for cleanup now.
    """
    output_path = Path(output_path)
    array = np.asarray(vector, dtype=np.float32)
    if array.ndim != 1:
        raise ValueError(f"Expected a one-dimensional vector, got {array.shape} for {output_path}.")
    if array.size == 0:
        raise ValueError(f"Cannot save an empty vector to {output_path}.")
    if not np.isfinite(array).all():
        raise ValueError(f"Cannot save non-finite values to {output_path}.")

    parent = output_path.parent
    if created_directories is None or parent not in created_directories:
        parent.mkdir(parents=True, exist_ok=True)
        if created_directories is not None:
            created_directories.add(parent)

    temporary_path = output_path.with_name(f".{output_path.stem}.{uuid4().hex}.npy")
    try:
        np.save(temporary_path, array)
        temporary_path.replace(output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def add_common_arguments(parser, noun):
    """Add the arguments both extractors share, phrased for ``noun``-vector files."""
    parser.add_argument("--filelist", required=True, help="Metadata: audio|speaker.npy|style.npy|text")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=1,
        help="Number of audio files to embed per model call (default: 1).",
    )
    parser.add_argument(
        "--shard",
        type=shard_argument,
        default=(0, 1),
        metavar="INDEX/COUNT",
        help="Process only slice INDEX of COUNT (e.g. 1/4). Run several shards at once: "
        "throughput scales with processes, not threads.",
    )
    parser.add_argument(
        "--precision",
        choices=tuple(PRECISIONS),
        default="fp32",
        help="Autocast precision. bf16 measures 1.90x on CLSP but 0.88x on the speaker "
        "model, so pass it per job rather than assuming it helps. fp16 makes CLSP emit NaN.",
    )
    output_policy = parser.add_mutually_exclusive_group()
    output_policy.add_argument(
        "--skip-existing",
        dest="overwrite",
        action="store_false",
        help=f"Skip existing {noun}-vector files (default).",
    )
    output_policy.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        help=f"Replace existing {noun}-vector files.",
    )
    parser.set_defaults(overwrite=False)
    return parser


# Autocast precisions. bf16 measured 1.90x on CLSP at cosine 0.999995 against fp32, and
# 0.9999 on the speaker model. fp16 is offered but CLSP's zipformer hardcodes casts to
# float16 on autocast-guarded paths and emits NaN, which save_vector then rejects.
PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def autocast_for(precision, device):
    """Return the autocast context for ``precision`` (disabled for fp32)."""
    dtype = PRECISIONS[precision]
    return torch.autocast(device.type, dtype=dtype, enabled=dtype is not None)


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def extract_vectors(entries, load, embed, vector_field, description, model_name, batch_size,
                    bucket_batches=BUCKET_BATCHES, read=None, length=None):
    """Run the read -> embed -> write pipeline over a stream of filelist entries.

    The two extractors differ only in how they load one clip and how they turn a batch
    of waveforms into one row each, so everything around that - the .flac fallback,
    prefetching the next batch past the GPU, and bounded asynchronous writes - lives
    here rather than being kept in step by hand in both. Returns the number of clips
    skipped because their audio could not be read.

    ``read(window)`` replaces the audio reader for inputs that are not audio files, such
    as text captions; it returns ``(entries, samples, unreadable)`` like
    ``readable_audio`` and leaves ``load`` unused. ``length(sample)`` is the size a
    batch pads to, which bucketing sorts on; it defaults to a waveform's sample count.
    """
    skipped = 0
    preferred_suffixes = {}
    created_directories = set()
    writes = deque()
    if length is None:
        length = lambda sample: sample.shape[-1]
    with (
        ThreadPoolExecutor(max_workers=IO_WORKERS) as readers,
        ThreadPoolExecutor(max_workers=IO_WORKERS) as writers,
    ):
        if read is None:
            read = lambda window: readable_audio(window, load, preferred_suffixes, readers)
        windows = prefetch(batches(entries, batch_size * bucket_batches), read)
        # The filelist streams, so tqdm reports a running count rather than a total.
        progress = tqdm(desc=description, unit="batch")
        for window, audio_samples, unreadable in windows:
            for audio_path, error in unreadable:
                tqdm.write(f"Skipping unreadable audio {audio_path}: {error}")
            skipped += len(unreadable)
            # Sort the window by length so each batch pads to near-uniform length. Only the
            # order of processing changes; every entry still gets its own vector.
            order = sorted(range(len(window)), key=lambda i: length(audio_samples[i]))
            for start in range(0, len(order), batch_size):
                picked = order[start : start + batch_size]
                batch = [window[i] for i in picked]
                vectors = embed([audio_samples[i] for i in picked])
                if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                    raise ValueError(
                        f"{model_name} must return one two-dimensional embedding tensor per input batch; "
                        f"got {tuple(vectors.shape)} for a batch of {len(batch)} files."
                    )
                for vector, entry in zip(vectors, batch):
                    writes.append(
                        writers.submit(
                            save_vector, vector.float().cpu().numpy(), entry[vector_field], created_directories
                        )
                    )
                # Keep writes in flight behind the GPU, but bounded so failures surface early.
                drain(writes, keep=IO_WORKERS * 4)
                progress.update(1)
        progress.close()
        drain(writes)
    return skipped

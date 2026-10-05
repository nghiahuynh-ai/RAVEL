"""Copy a curated set of dolly-audio voices into ``voices/`` for the streaming demo.

Each preset keeps the speaker/style vectors the model is conditioned on and the
source clip, so the UI can preview a voice before synthesising with it.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import soundfile as sf

DEFAULT_ROOT = Path("/astro/nghiahuynh/data/dolly-audio")
VOICES = [
    "Narrator", "Calm Woman", "Reliable Man", "Confident Woman", "Captivating Storyteller",
    "Wise Scholar", "Whimsical Girl", "Energetic Boy", "Gentle Woman", "Humorous Elder",
    "Powerful Soldier", "Santa Claus",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "voices")
    parser.add_argument("--min-chars", type=int, default=70)
    parser.add_argument("--max-chars", type=int, default=140)
    args = parser.parse_args()

    picked = {}
    with (args.root / "metadata.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="|"):
            name = row["voice_id"]
            if name in VOICES and name not in picked and args.min_chars <= len(row["text"]) <= args.max_chars:
                picked[name] = row
            if len(picked) == len(VOICES):
                break

    args.output.mkdir(parents=True, exist_ok=True)
    presets = []
    for name in VOICES:
        row = picked[name]
        stem = Path(row["audio"]).stem
        voice_id = name.lower().replace(" ", "-")
        for kind, suffix in (("spks", ".npy"), ("styles", ".npy"), ("wavs", ".flac")):
            shutil.copyfile(args.root / kind / f"{stem}{suffix}", args.output / f"{voice_id}.{kind}{suffix}")
        info = sf.info(str(args.output / f"{voice_id}.wavs.flac"))
        presets.append(
            {"id": voice_id, "name": name, "source": stem, "text": row["text"], "duration": round(info.duration, 2)}
        )
        print(f"{name:24s} {stem}  {info.duration:5.2f}s  {row['text'][:60]}")
    (args.output / "voices.json").write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

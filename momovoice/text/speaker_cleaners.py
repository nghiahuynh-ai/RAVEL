"""Select text cleaners using the paths in vector-based speaker metadata."""

from fnmatch import fnmatchcase
from pathlib import Path

from momovoice.text import validate_cleaners


class SpeakerCleanerSelector:
    """Resolve a cleaner pipeline from speaker-vector and audio paths.

    A selector key may be an exact speaker-vector path, an exact parent-directory
    name, or a shell-style glob matched against either full path. Unmatched rows
    use the dataset's default cleaner pipeline.
    """

    def __init__(self, cleaners, lang, speaker_cleaners=None):
        self.cleaners = validate_cleaners(cleaners, lang)
        if speaker_cleaners is not None and not hasattr(speaker_cleaners, "items"):
            raise ValueError(
                "speaker_cleaners must map speaker names or path patterns to cleaners."
            )

        self.speaker_cleaners = {}
        for speaker, pipeline in (speaker_cleaners or {}).items():
            key = str(speaker)
            if not key.strip():
                raise ValueError("speaker_cleaners keys must not be empty.")
            self.speaker_cleaners[key] = validate_cleaners(pipeline, lang)

    def __call__(self, speaker_vector_path=None, audio_path=None):
        if not self.speaker_cleaners:
            return self.cleaners

        # An exact embedding-path rule is the most specific possible override.
        if speaker_vector_path is not None:
            exact = self.speaker_cleaners.get(str(speaker_vector_path))
            if exact is not None:
                return exact

        paths = [str(path) for path in (speaker_vector_path, audio_path) if path is not None]
        directories = {part for path in paths for part in Path(path).parent.parts}
        matches = [
            (key, pipeline)
            for key, pipeline in self.speaker_cleaners.items()
            if key in directories or any(fnmatchcase(path, key) for path in paths)
        ]

        if not matches:
            return self.cleaners
        if any(pipeline != matches[0][1] for _, pipeline in matches[1:]):
            raise ValueError(
                f"Conflicting speaker_cleaners rules for {paths}: "
                f"{[key for key, _ in matches]}"
            )
        return matches[0][1]

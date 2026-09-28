""" from https://github.com/keithito/tacotron """
import logging

from momovoice.text import cleaners
from momovoice.text.symbols import symbols

log = logging.getLogger(__name__)

# Mappings from symbol to numeric ID and vice versa:
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}  # pylint: disable=unnecessary-comprehension

# Symbols already reported as out-of-vocabulary, so each one is only warned about once
_warned_oov_symbols = set()


LANGUAGE_SUPPORTED = ['en', 'vi', 'vi-vn-x-south', 'vi-vn-x-central']
LANGUAGE_MAPPING = {
    'en': ['english'],
    'vi': ['vietnamese'],
    'vi-vn-x-south': ['vietnamese'],
    'vi-vn-x-central': ['vietnamese'],
}


class UnknownCleanerException(Exception):
    pass


def validate_cleaners(cleaner_names, lang):
    """Normalize and validate a cleaner pipeline before processing samples."""
    if isinstance(cleaner_names, str):
        cleaner_names = [cleaner_names]
    else:
        try:
            cleaner_names = list(cleaner_names)
        except TypeError as exc:
            raise ValueError(
                "Text cleaners must be a cleaner name or a sequence of names."
            ) from exc

    if not cleaner_names:
        raise ValueError("At least one text cleaner must be configured.")

    lang = lang.lower()
    if lang not in LANGUAGE_SUPPORTED:
        raise ValueError(f"Given language must be one of {LANGUAGE_SUPPORTED}!")

    for name in cleaner_names:
        if not isinstance(name, str) or not callable(getattr(cleaners, name, None)):
            raise UnknownCleanerException(f"Unknown cleaner: {name}")

    cleaner_prefix = cleaner_names[0].split("_")[0]
    if cleaner_prefix not in LANGUAGE_MAPPING[lang]:
        raise ValueError(
            f"Given cleaner ``{cleaner_names}`` must be compatible with given language ``{lang}``!"
        )
    return cleaner_names


def text_to_sequence(text, lang="en", cleaner_names=("english_cleaners2",)):
    """Converts a string of text to a sequence of IDs corresponding to the symbols in the text.
    Args:
      text: string to convert to a sequence
      cleaner_names: names of the cleaner functions to run the text through
    Returns:
      List of integers corresponding to the symbols in the text
    """
    cleaner_names = validate_cleaners(cleaner_names, lang)

    sequence = []

    clean_text = _clean_text(text, cleaner_names)
    kept_text = []
    for symbol in clean_text:
        symbol_id = _symbol_to_id.get(symbol)
        if symbol_id is None:
            # Drop rather than crash: a single stray character in a large corpus
            # would otherwise kill a dataloader worker mid-epoch.
            if symbol not in _warned_oov_symbols:
                _warned_oov_symbols.add(symbol)
                log.warning("Dropping out-of-vocabulary symbol %r (cleaned from %r)", symbol, text)
            continue
        kept_text.append(symbol)
        sequence += [symbol_id]
    return sequence, "".join(kept_text)


def cleaned_text_to_sequence(cleaned_text):
    """Converts a string of text to a sequence of IDs corresponding to the symbols in the text.
    Args:
      text: string to convert to a sequence
    Returns:
      List of integers corresponding to the symbols in the text
    """
    sequence = [_symbol_to_id[symbol] for symbol in cleaned_text]
    return sequence


def sequence_to_text(sequence):
    """Converts a sequence of IDs back to a string"""
    result = ""
    for symbol_id in sequence:
        s = _id_to_symbol[symbol_id]
        result += s
    return result


def _clean_text(text, cleaner_names):
    for name in cleaner_names:
        cleaner = getattr(cleaners, name, None)
        if not callable(cleaner):
            raise UnknownCleanerException(f"Unknown cleaner: {name}")
        text = cleaner(text)
    return text

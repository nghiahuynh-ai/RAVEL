""" from https://github.com/keithito/tacotron

Cleaners are transformations that run over the input text at both training and eval time.

Cleaners can be selected by passing a comma-delimited list of cleaner names as the "cleaners"
hyperparameter. Some cleaners are English-specific. You'll typically want to use:
  1. "english_cleaners" for English text
  2. "transliteration_cleaners" for non-English text that can be transliterated to ASCII using
     the Unidecode library (https://pypi.python.org/pypi/Unidecode)
  3. "basic_cleaners" if you do not want to transliterate (in this case, you should also update
     the symbols in symbols.py to match your data).
"""

import logging
import re

import phonemizer
from unidecode import unidecode

# To avoid excessive logging we set the log level of the phonemizer package to Critical
critical_logger = logging.getLogger("phonemizer")
critical_logger.setLevel(logging.CRITICAL)

# Intializing the phonemizer globally significantly reduces the speed
# now the phonemizer is not initialising at every call
# Might be less flexible, but it is much-much faster
global_phonemizer = phonemizer.backend.EspeakBackend(
    language="en-us",
    preserve_punctuation=True,
    with_stress=True,
    language_switch="remove-flags",
    logger=critical_logger,
)
vi_phonemizer = phonemizer.backend.EspeakBackend(
    language="vi",
    preserve_punctuation=True,
    with_stress=False,
    language_switch="remove-flags",
    logger=critical_logger,
)
vi_sgn_phonemizer = phonemizer.backend.EspeakBackend(
    language="vi-vn-x-south",
    preserve_punctuation=True,
    with_stress=False,
    language_switch="remove-flags",
    logger=critical_logger,
)


# Regular expression matching whitespace:
_whitespace_re = re.compile(r"\s+")

# Remove brackets
_brackets_re = re.compile(r"[\[\]\(\)\{\}]")
_word_boundary_re = re.compile(r"^(\W*)(.*?)(\W*)$")
_edge_punctuation_re = re.compile(r"^\W*(.*?)\W*$")
_oi_rhyme_suffixes = ("ôi", "ối", "ồi", "ổi", "ỗi", "ội")
_vietnamese_vowels = set("aăâeêioôơuưyáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
_i_variants = set("iíìỉĩị")
_phoneme_vowels = set("aɑɐɒæeəɘɚɛɜɞiɪɨoɔɵøœɤuʊʉɯʌyʏ")

# List of (regular expression, replacement) pairs for abbreviations:
_abbreviations = [
    (re.compile(f"\\b{x[0]}\\.", re.IGNORECASE), x[1])
    for x in [
        ("mrs", "misess"),
        ("mr", "mister"),
        ("dr", "doctor"),
        ("st", "saint"),
        ("co", "company"),
        ("jr", "junior"),
        ("maj", "major"),
        ("gen", "general"),
        ("drs", "doctors"),
        ("rev", "reverend"),
        ("lt", "lieutenant"),
        ("hon", "honorable"),
        ("sgt", "sergeant"),
        ("capt", "captain"),
        ("esq", "esquire"),
        ("ltd", "limited"),
        ("col", "colonel"),
        ("ft", "fort"),
    ]
]


def expand_abbreviations(text):
    for regex, replacement in _abbreviations:
        text = re.sub(regex, replacement, text)
    return text


def lowercase(text):
    return text.lower()


def remove_brackets(text):
    return re.sub(_brackets_re, "", text)


def collapse_whitespace(text):
    return re.sub(_whitespace_re, " ", text)


def _strip_edge_punctuation(word):
    match = _edge_punctuation_re.match(word)
    return match.group(1) if match else word


def _split_edge_punctuation(word):
    match = _word_boundary_re.match(word)
    return match.groups() if match else ("", word, "")


def _has_simple_oi_rhyme(word):
    core = _strip_edge_punctuation(word.lower())
    if not core:
        return False

    for suffix in _oi_rhyme_suffixes:
        if core.endswith(suffix):
            onset = core[: -len(suffix)]
            return not onset or onset[-1] not in _vietnamese_vowels
    return False


def convert_to_ascii(text):
    return unidecode(text)


def basic_cleaners(text):
    """Basic pipeline that lowercases and collapses whitespace without transliteration."""
    text = lowercase(text)
    text = collapse_whitespace(text)
    return text


def transliteration_cleaners(text):
    """Pipeline for non-English text that transliterates to ASCII."""
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = collapse_whitespace(text)
    return text


def english_cleaners2(text):
    """Pipeline for English text, including abbreviation expansion. + punctuation + stress"""
    text = convert_to_ascii(text)
    text = lowercase(text)
    text = expand_abbreviations(text)
    phonemes = global_phonemizer.phonemize([text], strip=True, njobs=1)[0]
    # Added in some cases espeak is not removing brackets
    phonemes = remove_brackets(phonemes)
    # Simplify IPA so we stay within the training vocabulary (e.g. map ᵻ -> ɪ)
    phonemes = ipa_simplifier(phonemes)
    phonemes = collapse_whitespace(phonemes)
    return phonemes


def vietnamese_hn_cleaners(text):
    """Phonemize normalized Vietnamese with the Hanoi backend."""
    text = lowercase(text)
    phonemes = vi_phonemizer.phonemize([text], strip=True, njobs=1)[0]
    # Brackets are outside the symbol vocabulary and survive the phonemizer's punctuation preservation
    phonemes = remove_brackets(phonemes)
    phonemes = collapse_whitespace(phonemes)
    return phonemes


def _as_phoneme_list(phonemes):
    return [phonemes] if isinstance(phonemes, str) else list(phonemes)


def _fix_sgn_word_onset(core_word, phoneme_word):
    """Apply the orthographic onset corrections used by the Saigon cleaner."""
    if core_word.startswith("tr"):
        # Preserve the orthographic tr/ch distinction while keeping the southern inventory.
        if phoneme_word.startswith("cr"):
            pass
        elif phoneme_word.startswith("c"):
            phoneme_word = "cr" + phoneme_word[1:]
        elif phoneme_word.startswith("tʃ"):
            phoneme_word = "cr" + phoneme_word[2:]
    elif core_word.startswith("ch"):
        if phoneme_word.startswith("cr"):
            phoneme_word = "c" + phoneme_word[2:]
        elif phoneme_word.startswith("tʃ"):
            phoneme_word = "c" + phoneme_word[2:]
    elif core_word.startswith("r"):
        if phoneme_word.startswith(("ɣ", "z", "ʐ")):
            phoneme_word = "r" + phoneme_word[1:]
    elif core_word.startswith("gh") or (
        core_word.startswith("g") and (len(core_word) == 1 or core_word[1] not in _i_variants)
    ):
        if phoneme_word.startswith(("r", "z", "ʐ")):
            phoneme_word = "ɣ" + phoneme_word[1:]

    if core_word.startswith("v"):
        # In HCM voice, 'v' often becomes something like ʝ (or sometimes j depending on settings).
        # Replace ONLY the first onset phone.
        phoneme_word = phoneme_word.replace("ʝ", "v", 1)
        phoneme_word = phoneme_word.replace("j", "v", 1)
    return phoneme_word.strip()


def _phonemize_sgn_words(input_words):
    """Phonemize words with the Saigon backend and its existing corrections."""
    if not input_words:
        return []

    phoneme_words = _as_phoneme_list(
        vi_sgn_phonemizer.phonemize(input_words, strip=True, njobs=1)
    )

    # The southern eSpeak voice mis-phonemizes the plain "ôi" rhyme
    # (e.g. "nối" -> "nɔɜ" instead of "noɜj"). Override just those words
    # with the generic Vietnamese backend so the training phone inventory stays consistent.
    oi_word_indices = [idx for idx, word in enumerate(input_words) if _has_simple_oi_rhyme(word)]
    if oi_word_indices:
        oi_words = [input_words[idx] for idx in oi_word_indices]
        oi_phonemes = _as_phoneme_list(
            vi_phonemizer.phonemize(oi_words, strip=True, njobs=1)
        )
        for idx, oi_phoneme in zip(oi_word_indices, oi_phonemes):
            phoneme_words[idx] = oi_phoneme

    fixed_words = []
    for orig_word, phoneme_word in zip(input_words, phoneme_words):
        _, core_word, _ = _split_edge_punctuation(orig_word.lower())
        fixed_words.append(_fix_sgn_word_onset(core_word, phoneme_word))

    # If the phonemizer returned more tokens (e.g., stray punctuation), keep them.
    if len(phoneme_words) > len(fixed_words):
        fixed_words.extend(word.strip() for word in phoneme_words[len(fixed_words):])
    return fixed_words


def _replace_phoneme_onset(hn_phonemes, sgn_phonemes):
    """Use the Saigon onset while preserving the Hanoi rhyme and tone."""
    hn_vowel = next((idx for idx, phone in enumerate(hn_phonemes) if phone in _phoneme_vowels), None)
    sgn_vowel = next((idx for idx, phone in enumerate(sgn_phonemes) if phone in _phoneme_vowels), None)
    if hn_vowel is None or sgn_vowel is None:
        return sgn_phonemes
    return sgn_phonemes[:sgn_vowel] + hn_phonemes[hn_vowel:]


def vietnamese_cleaners(text):
    """Hanoi Vietnamese phonemes with Saigon d, r, and tr onsets."""
    input_words = re.findall(r"\S+", lowercase(text))
    if not input_words:
        return ""
    hn_words = _as_phoneme_list(vi_phonemizer.phonemize(input_words, strip=True, njobs=1))

    sgn_indices = []
    sgn_input_words = []
    for idx, word in enumerate(input_words):
        _, core_word, _ = _split_edge_punctuation(word)
        if core_word.startswith(("d", "r", "tr")):
            sgn_indices.append(idx)
            sgn_input_words.append(word)

    if sgn_input_words:
        sgn_words = _phonemize_sgn_words(sgn_input_words)
        for idx, sgn_word in zip(sgn_indices, sgn_words):
            hn_words[idx] = _replace_phoneme_onset(hn_words[idx], sgn_word)

    phonemes = " ".join(word.strip() for word in hn_words)
    phonemes = remove_brackets(phonemes)
    phonemes = collapse_whitespace(phonemes)
    return phonemes


def vietnamese_sgn_cleaners(text):
    """Phonemize normalized Vietnamese with the corrected Saigon backend."""
    input_words = re.findall(r"\S+", lowercase(text))
    phonemes = " ".join(_phonemize_sgn_words(input_words))
    phonemes = remove_brackets(phonemes)
    phonemes = collapse_whitespace(phonemes)
    return phonemes


def ipa_simplifier(text):
    replacements = [
        ("ɐ", "ə"),
        ("ˈə", "ə"),
        ("ʤ", "dʒ"),
        ("ʧ", "tʃ"),
        ("ᵻ", "ɪ"),
    ]
    for replacement in replacements:
        text = text.replace(replacement[0], replacement[1])
    phonemes = collapse_whitespace(text)
    return phonemes


# I am removing this due to incompatibility with several version of python
# However, if you want to use it, you can uncomment it
# and install piper-phonemize with the following command:
# pip install piper-phonemize

# import piper_phonemize
# def english_cleaners_piper(text):
#     """Pipeline for English text, including abbreviation expansion. + punctuation + stress"""
#     text = convert_to_ascii(text)
#     text = lowercase(text)
#     text = expand_abbreviations(text)
#     phonemes = "".join(piper_phonemize.phonemize_espeak(text=text, voice="en-US")[0])
#     phonemes = collapse_whitespace(phonemes)
#     return phonemes

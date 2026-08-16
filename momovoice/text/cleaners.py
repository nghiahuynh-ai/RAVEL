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


def vietnamese_cleaners(text):
    """Pipeline for Vietnamese text, normalization has been done, so this func do not executes it again"""
    text = lowercase(text)
    phonemes = vi_phonemizer.phonemize([text], strip=True, njobs=1)[0]
    # Brackets are outside the symbol vocabulary and survive the phonemizer's punctuation preservation
    phonemes = remove_brackets(phonemes)
    phonemes = collapse_whitespace(phonemes)
    return phonemes


def vietnamese_sgn_cleaners(text):
    """Pipeline for Vietnamese text, normalization has been done, so this func do not executes it again"""
    text = lowercase(text)
    def phonemize_hcm_but_v_hn(text: str) -> str:
        # Phonemize at the word level (no per-character calls).
        input_words = re.findall(r"\S+", text)
        phoneme_words = vi_sgn_phonemizer.phonemize(
            input_words, strip=True, njobs=1
        )

        # The southern eSpeak voice mis-phonemizes the plain "ôi" rhyme
        # (e.g. "nối" -> "nɔɜ" instead of "noɜj"). Override just those words
        # with the generic Vietnamese backend so the training phone inventory stays consistent.
        oi_word_indices = [idx for idx, word in enumerate(input_words) if _has_simple_oi_rhyme(word)]
        if oi_word_indices:
            oi_words = [input_words[idx] for idx in oi_word_indices]
            oi_phonemes = vi_phonemizer.phonemize(oi_words, strip=True, njobs=1)
            if isinstance(oi_phonemes, str):
                oi_phonemes = [oi_phonemes]
            for idx, oi_phoneme in zip(oi_word_indices, oi_phonemes):
                phoneme_words[idx] = oi_phoneme

        fixed_words = []
        for orig_word, ph_word in zip(input_words, phoneme_words):
            _, core_word, _ = _split_edge_punctuation(orig_word.lower())
            if core_word.startswith("tr"):
                # Preserve the orthographic tr/ch distinction while keeping the southern inventory.
                if ph_word.startswith("cr"):
                    pass
                elif ph_word.startswith("c"):
                    ph_word = "cr" + ph_word[1:]
                elif ph_word.startswith("tʃ"):
                    ph_word = "cr" + ph_word[2:]
            elif core_word.startswith("ch"):
                if ph_word.startswith("cr"):
                    ph_word = "c" + ph_word[2:]
                elif ph_word.startswith("tʃ"):
                    ph_word = "c" + ph_word[2:]
            elif core_word.startswith("r"):
                if ph_word.startswith("ɣ"):
                    ph_word = "r" + ph_word[1:]
                elif ph_word.startswith("z"):
                    ph_word = "r" + ph_word[1:]
                elif ph_word.startswith("ʐ"):
                    ph_word = "r" + ph_word[1:]
            elif core_word.startswith("gh") or (
                core_word.startswith("g")
                and (len(core_word) == 1 or core_word[1] not in _i_variants)
            ):
                if ph_word.startswith("r"):
                    ph_word = "ɣ" + ph_word[1:]
                elif ph_word.startswith("z"):
                    ph_word = "ɣ" + ph_word[1:]
                elif ph_word.startswith("ʐ"):
                    ph_word = "ɣ" + ph_word[1:]

            if core_word.startswith("v"):
                # In HCM voice, 'v' often becomes something like ʝ (or sometimes j depending on settings).
                # Replace ONLY the first onset phone.
                ph_word = ph_word.replace("ʝ", "v", 1)
                ph_word = ph_word.replace("j", "v", 1)
            fixed_words.append(ph_word.strip())

        # If the phonemizer returned more tokens (e.g., stray punctuation), keep them.
        if len(phoneme_words) > len(fixed_words):
            fixed_words.extend(ph_word.strip() for ph_word in phoneme_words[len(fixed_words):])

        return " ".join(fixed_words)
    
    phonemes = phonemize_hcm_but_v_hn(text)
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

"""Resolve mobile/code readings using original spans, labels and numeric context."""

import re
import unicodedata

import constants
from cores.reader import NumberReader


_candidate = re.compile(constants.PhoneRegular.CANDIDATE)
_mobile = re.compile(constants.PhoneRegular.MOBILE)
_label = re.compile(constants.PhoneRegular.READING_CONTEXT)
_quantity_label = re.compile(constants.PhoneRegular.QUANTITY_CONTEXT)
URL_WITH_SCHEME = re.compile(r"(?i)\b(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>]+")
_protected = [
    URL_WITH_SCHEME,
    re.compile(r"(?i)\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?::[0-9]+)?[/?#][^\s<>]*"),
    *(re.compile(pattern) for pattern in constants.WebsiteRegular.REGREX),
    *(re.compile(pattern) for pattern in constants.EmailRegular.REGREX),
]
_currency_prefix = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(unit) for unit in constants.CurrencyCharset.CURRENCY if unit != "%")
    + r"|₫) *\Z", re.IGNORECASE,
)
_quantity_suffix = re.compile(
    r" *(?:"
    + "|".join(re.escape(unit) for unit in sorted(
        set(constants.UnitCharset.UNIT) | set(constants.CurrencyCharset.CURRENCY)
        | {"đồng", "đ", "₫", "đô la", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "người", "cái", "chiếc",
           "lần", "sản phẩm", "đơn hàng"}, key=len, reverse=True,
    ))
    + r")(?!\w)", re.IGNORECASE,
)
_conversational_suffix = re.compile(r"(?i) *(?:ngày|giờ|lần|cái)\b")
_list_gap = re.compile(r"(?i)(?:\s*[,;/]\s*|\s+(?:(?:và|hoặc)\s+)?)\Z")
_math_left = re.compile(r"[+*/=:\-−–—×÷^<>≤≥≠] *\Z")
_math_right = re.compile(r" *[+*/=:\-−–—×÷^<>≤≥≠] *[\w(\[]")
_function_left = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]* *\( *\Z")


def _context(text):
    """Normalize label whitespace only; never merge numeric groups this way."""
    return re.sub(r"\s+", " ", text)


def _canonical(value):
    digits = re.sub(r"[^0-9]", "", value)
    domestic = "0" + digits[2:] if value.startswith("+84") else digits
    return ("+" if value.startswith("+84") else "") + digits if _mobile.fullmatch(domestic) else None


def _safe_list_tail(tail):
    """A contact list cannot end in another numeric fragment, unit or operator."""
    if tail and unicodedata.category(tail[0]) == "Cf":
        return False
    normalized = unicodedata.normalize("NFKC", _context(tail)).lstrip(" )]")
    return not (
        _math_right.match(normalized) or re.match(r"[.,]? *\d", normalized)
        or (_quantity_suffix.match(normalized) and not _conversational_suffix.match(normalized))
    )


def normalize_phone_numbers(text):
    protected = [match.span() for pattern in _protected for match in pattern.finditer(text)]
    candidates = [match for match in _candidate.finditer(text) if _canonical(match.group()) is not None]
    # Precompute list ends so lookahead does not rescan a long list for every number.
    list_ends = list(range(len(candidates)))
    for index in range(len(candidates) - 2, -1, -1):
        if _list_gap.fullmatch(text[candidates[index].end():candidates[index + 1].start()]):
            list_ends[index] = list_ends[index + 1]
    replacements = []
    previous_labeled = False
    previous_end = 0

    for index, match in enumerate(candidates):
        value = match.group()
        before, after = text[:match.start()], text[match.end():]
        left, right = _context(before[-250:]), _context(after[:250])
        direct_label = _label.search(left) is not None
        previous_in_list = previous_labeled and _list_gap.fullmatch(text[previous_end:match.start()]) is not None
        labeled = direct_label or previous_in_list
        next_in_list = (
            labeled and index + 1 < len(candidates)
            and _list_gap.fullmatch(text[match.end():candidates[index + 1].start()]) is not None
            and _safe_list_tail(text[candidates[list_ends[index]].end():])
        )
        previous_labeled = False

        if any(start < match.end() and match.start() < end for start, end in protected):
            continue
        # Format controls must not hide a longer number or glue spoken words to digits.
        if any(unicodedata.category(char) == "Cf" for char in before[-1:] + after[:1]):
            continue
        if (before.endswith(("@", "\\")) or after.startswith(("@", "\\"))):
            continue

        # Parentheses do not shield a numeric operand from surrounding operators.
        math_left = left.rstrip(" ([")
        math_right = right.lstrip(" )]")
        if not (direct_label or previous_in_list) and (
            _math_left.search(math_left) or _function_left.search(left)
            or re.search(r"\d\. *\Z|\d,\Z|\d +\Z|\.\Z", left)
        ):
            continue
        if not next_in_list and (
            _math_right.match(math_right) or re.match(r" +\d|\. *\d|,\d", right)
            or after.startswith("/")
        ):
            continue
        if after.startswith(".") and len(after) > 1 and after[1].isalpha():
            if not (labeled and after[1].isupper()):
                continue

        if not labeled and _quantity_label.search(left):
            continue
        if _currency_prefix.search(left):
            continue
        unit_context = unicodedata.normalize("NFKC", math_right)
        if _quantity_suffix.match(unit_context) and not (labeled and _conversational_suffix.match(unit_context)):
            continue
        if not value.startswith("+84") and not value.isdigit() and not labeled:
            continue

        replacements.append((match.start(), match.end(), NumberReader.digit(_canonical(value))))
        previous_labeled = labeled
        previous_end = match.end()

    # Apply offsets from the original text: labels and list context are never changed mid-scan.
    parts, end = [], 0
    for start, stop, spoken in replacements:
        parts.extend((text[end:start], spoken))
        end = stop
    parts.append(text[end:])
    return "".join(parts)

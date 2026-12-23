<div align="center">

# Text Normalization System - Regrex Implementation

This is Python Implementation based on Regrex & Rule-based for convert writing words to reading words, researched and developed by Dean Ng.

[![python](https://img.shields.io/badge/-Python_3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3815/)
[![regrex](https://img.shields.io/badge/-regrex_2.2.1-grey?logo=pypi&logoColor=white)](https://pypi.org/project/regex/)

</div>


## Features

- Vietnamese text normalization
- Custom OOV keyword pronunciations from `../keyword_mapping.json`
- Special character handling
- Number and currency normalization
- Date format normalization
- Support for superscript and subscript characters
- Complex text pattern recognition
- Unit and currency handling
- Roman numeral processing

## Installation


```bash
conda create --name venv python=3.8
pip install -r requirements.txt
```

3. Set up Java environment (required for VnCoreNLP):
- Install Java JDK (version 21 or compatible)
- Set JAVA_HOME environment variable to your JDK installation path

## Usage

```python
from cores.normalizer import TextNormalizer

# Initialize the normalizer with VnCoreNLP model path
text_normalizer = TextNormalizer("./exps/vncorenlp/")

# Normalize text
text = "1. Những ngân hàng đang có lãi suất cho vay bình quân cao như Liên Việt, Bản Việt, Kiên Long với lãi suất từ 8,07 $ -  8,94$..."
normalized_text = text_normalizer(text)
```

## Custom keyword pronunciations

Add OOV keywords to the repository-root `keyword_mapping.json` as JSON string pairs:

```json
{
  "kafka": "cáp ca",
  "api": "ây pi ai"
}
```

The normalizer matches keys case-insensitively and applies a custom pronunciation
before its built-in normalization rules. The file is checked for changes on every
normalization request, so additions and updates are used without restarting the
calling process. Invalid entries are ignored and do not stop text normalization.

## Phone numbers and numeric codes

Vietnamese mobile numbers are read one digit at a time, including every zero:

```text
0912345678         -> không chín một hai ba bốn năm sáu bảy tám
Mã đơn: 0912345678 -> mã đơn: không chín một hai ba bốn năm sáu bảy tám
```

Recognition requires exactly 10 ASCII digits in domestic form and one of these
three-digit prefixes:

```text
032–039
052, 055, 056, 058, 059
070, 076–079
081–089
090–094, 096–099
```

- Contiguous numbers/codes do not require a phone label.
- Grouped domestic numbers require a phone/code label such as
  `SĐT:`, `điện thoại:`, `gọi`, `liên hệ:`, `mã đơn:` or `số tài khoản:`.
  Natural variants such as `SĐT của tôi là`, `Gọi cho tôi qua số`, `Mã giảm giá:`,
  `SDT:` and `Số TK:` are supported, including repeated whitespace within labels.
  A label can carry across a list of complete valid numbers separated by commas,
  semicolons, `/`, whitespace, `và` or `hoặc`. A numeric expression or unit at the
  end of the list prevents interpreting an arithmetic operand as a list member.
  Supported groupings are `091 234 5678`, `0912 345 678` and `0912 34 56 78`,
  with consistent single spaces (including nonbreaking spaces), dots or hyphens.
- Explicit `+84` numbers are validated against the corresponding domestic number.
  `+84912345678`, `+84 912 345 678` and `+84 91 234 5678` are supported; reading
  preserves the country code: `cộng tám bốn chín một ...`.
- Quantity labels, units/currencies, arithmetic expressions (including Unicode
  operators and parentheses), decimal/fraction
  fragments, longer digit strings, URLs and emails are excluded from this rule.
  The existing normalization rules still process excluded text.
  Explicit phone/code labels take priority over ambiguous words in phrases such as
  `gọi ... ngày mai`, `gọi ... cái đã` or `mã giảm giá: ...`. Physical units and
  arithmetic remain quantity contexts even when a phone label appears earlier.
- Invisible format characters cannot delimit a shorter phone inside a longer
  number. They are handled before downstream token reading can join words to digits.
- Grouping never joins lines or table columns separated by tabs. Landlines,
  service numbers, masked numbers and obsolete mobile formats are outside this rule.

Phone recognition runs on the original input in `pre_process()`, before whitespace
and punctuation changes, and before the generic number/measurement rules. The
standalone `cores.regrex.normalize()` entry point also performs phone recognition.
These rules intentionally favor precision: unlabeled grouped numbers are not
automatically treated as phones, and context-free numeric codes that match a mobile
number are deliberately read the same way as phones.

Bare `1. 0912345678` and `- 0912345678` remain ambiguous between list markers and
numeric notation. Add a phone/code label to select a digit reading explicitly.
The audit runner `scripts/audit_phone_normalization.py` records each processing
stage using real VnCoreNLP and can compare results with `--baseline <results.json>`.

## Project Structure

```
text-normalization/
├── constants/         # Character sets and constants
├── cores/            # Core normalization logic
├── exps/             # Experiment configurations
├── logs/             # Log files
├── utils/            # Utility functions
├── example.py        # Usage examples
└── requirements.txt  # Project dependencies
```

## Reference
> NOTE: I may forgot repo that I use to reference for this repo, please create issue ticket and I will update it. Thank you very much

- [VnCoreNLP: A Vietnamese Natural Language Processing Toolkit](https://aclanthology.org/N18-5012/) (Vu et al., NAACL 2018)
- [Vinorm: A Vietnamese Text Normalizer](https://github.com/v-nhandt21/Vinorm) (Nhan et al., 2021)

## Cite
If you find this repository useful for your research, please cite:
```bibtex
@misc{deanng_2025,
    author = {Dean Nguyen},
    title = {Vietnamese Text Normalization},
    year = {2025},
    publisher = {GitHub},
    journal = {GitHub repository},
    howpublished = {\url{https://github.com/ducnt18121997/text-normalization}}
}
```

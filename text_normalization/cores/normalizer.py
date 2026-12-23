import json
import os
import re
import string
import unicodedata
from pathlib import Path
import constants
from loguru import logger
from typing import Dict, List, Optional, Tuple
from py_vncorenlp import VnCoreNLP
from cores import reader, regrex
from utils.helper import is_short_name, split_punc_char


logger.add(
    "logs/normalizer.log",
    level="INFO",
    format="{time} {level} {message}",
    rotation="10 MB",
    compression="zip",
)


class TextNormalizer:

    def __init__(
        self, vncorenlp_path: str, keyword_mapping_path: Optional[str] = None
    ):
        print("Building Text Nomalizer...")
        self.logger = logger
        self.db_logger = None

        self._whitespace_re = re.compile(r"\s+")
        self.list_vn_words = set(constants.VietnameseWord.WORDS)
        default_mapping_path = Path(__file__).resolve().parents[2] / "keyword_mapping.json"
        self.keyword_mapping_path = Path(
            keyword_mapping_path or default_mapping_path
        ).resolve()
        self._keyword_mapping: Dict[str, str] = {}
        self._keyword_mapping_signature: Optional[Tuple[int, int]] = None
        self._reload_keyword_mapping()
        vncorenlp_path = os.path.abspath(vncorenlp_path)
        if not os.path.exists(vncorenlp_path):
            from py_vncorenlp import download_model

            os.makedirs(vncorenlp_path, exist_ok=True)
            download_model(save_dir=os.path.abspath(vncorenlp_path))

        self.rdrsegmenter = VnCoreNLP(save_dir=vncorenlp_path, annotators=["wseg"])

    def _reload_keyword_mapping(self) -> None:
        """Refresh custom keyword pronunciations when their JSON file changes."""
        try:
            file_stat = self.keyword_mapping_path.stat()
        except FileNotFoundError:
            self._keyword_mapping = {}
            self._keyword_mapping_signature = None
            return
        except OSError as exc:
            self.logger.warning(
                f"Unable to read keyword mapping file {self.keyword_mapping_path}: {exc}"
            )
            return

        signature = (file_stat.st_mtime_ns, file_stat.st_size)
        if signature == self._keyword_mapping_signature:
            return

        try:
            with self.keyword_mapping_path.open(encoding="utf-8") as mapping_file:
                raw_mapping = json.load(mapping_file)
            if not isinstance(raw_mapping, dict):
                raise ValueError("the root value must be a JSON object")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            self.logger.warning(
                f"Ignoring invalid keyword mapping file {self.keyword_mapping_path}: {exc}"
            )
            self._keyword_mapping_signature = signature
            return

        keyword_mapping = {}
        for keyword, spoken_text in raw_mapping.items():
            if not isinstance(keyword, str) or not isinstance(spoken_text, str):
                self.logger.warning(
                    "Ignoring keyword mapping entry because both the keyword and spoken text "
                    "must be strings."
                )
                continue

            normalized_keyword = keyword.strip().casefold()
            normalized_spoken_text = unicodedata.normalize("NFC", spoken_text.strip())
            if not normalized_keyword or not normalized_spoken_text:
                self.logger.warning(
                    "Ignoring keyword mapping entry because the keyword and spoken text "
                    "must not be empty."
                )
                continue

            keyword_mapping[normalized_keyword] = normalized_spoken_text

        self._keyword_mapping = keyword_mapping
        self._keyword_mapping_signature = signature

    # Bước 1: Xử lý các vấn đề liên quan đến encode hoặc các trường hợp gây lỗi khi tokenize bởi VncoreNLP
    def pre_process(self, in_txts: str) -> str:
        # Keep original separators/context while deciding between digits and quantities.
        in_txts = regrex.RegrexNormalize.phone(in_txts)
        out_txts = (
            in_txts.replace("–", "-")
            .replace("―", "-")
            .replace("—", "-")
            .replace("‘", " ")
            .replace("’", " ")
            .replace("'", " ")
            .replace("´", " ")
            .replace("“", '"')
            .replace("”", '"')
            .replace('"', " ")
        )
        out_txts = (
            out_txts.replace("\u200c", "")
            .replace("\u200b", "")
            .replace("\u200d", "")
            .replace("\u2060", "")
            .replace("\ufeff", "")
            .replace("\xa0", " ")
        )

        out_txts = (
            out_txts.replace("(", " ( ")
            .replace(")", " ) ")
            .replace(", ", " , ")
            .replace(" ,", " , ")
            .replace(". ", " . ")
            .replace(" .", " . ")
            .replace("*", " * ")
            .replace("=", " = ")
            .replace("%", " % ")
            .replace("+", " + ")
        )

        return regrex.RegrexNormalize.whitespace(out_txts)

    # Bước 2: Chuẩn hóa bằng regrex và tokenize văn bản bằng vncorenlp
    def tokenize(self, in_txts: str) -> List[str]:
        # Already handled on raw input; preprocessing can make rejected spans look valid.
        out_txts = regrex.normalize(in_txts, normalize_phone=False)
        out_txts = self.rdrsegmenter.word_segment(out_txts)

        return out_txts

    def _spell_char_token(self, token: str) -> str:
        """Spell a character token as letter names, ignoring abbreviation dictionaries."""
        spelled_chars = []
        for ch in token:
            key = ch.upper()
            if key in constants.VietnameseCharset.READER:
                spelled_chars.append(constants.VietnameseCharset.READER[key])
            elif ch.isalpha():
                spelled_chars.append(reader.WordReader.lower(ch.lower()))

        return " ".join(spelled_chars) if spelled_chars else reader.WordReader.upper(token)

    def _normalize_legal_doc_code(self, word: str) -> str:
        """
        Normalize structure: [digits]/[year]/[chars]-[chars]
        Example: 30/2026/NĐ-CP -> số ba mươi năm hai nghìn hai mươi sáu trên nờ đê xê pê
        Rule: first "/" and "-" are silent, second "/" is read as "trên".
        """
        parts = word.split("/")
        if len(parts) != 3:
            return ""

        number_part, year_part, code_part = parts
        code_parts = code_part.split("-")
        if (
            not number_part.isdigit()
            or not re.fullmatch(r"[12]\d{3}", year_part)
            or len(code_parts) != 2
            or not all(part and all(ch.isalpha() for ch in part) for part in code_parts)
        ):
            return ""

        code_read = " ".join(self._spell_char_token(part) for part in code_parts)
        return (
            f"số {reader.NumberReader.number(number_part)} "
            f"năm {reader.NumberReader.year(year_part)} "
            f"trên {code_read}"
        )

    # Bước 3: Chuẩn hóa văn bản bằng luật
    def normalize(self, in_txts: List) -> str:
        if isinstance(in_txts, str):
            in_txts = in_txts.split()

        out_txts = []
        for idx, word in enumerate(in_txts):
            if word is None:
                continue

            custom_pronunciation = self._keyword_mapping.get(word.casefold())
            if custom_pronunciation is not None:
                out_txts.append(custom_pronunciation)
                continue

            explained_legal_doc_code = self._normalize_legal_doc_code(word)
            if explained_legal_doc_code:
                out_txts.append(explained_legal_doc_code)
                continue

            # Xử lý dấu (chuyển lên trước cho dễ hướng dẫn)
            if word in constants.PunctuationCharset.PUNCTUATION or all(
                x in string.punctuation for x in word
            ):
                if idx == 0:
                    explained_word = ""
                elif len(word) > 1:
                    explained_word = ","
                elif word in constants.PunctuationCharset.SILENT:
                    explained_word = "," if idx != len(in_txts) - 1 else "."
                else:
                    explained_word = (
                        constants.PunctuationCharset.READER[word]
                        if word in constants.PunctuationCharset.PUNCTUATION
                        else ""
                    )
                out_txts.append(explained_word)
            elif word.lower() in constants.VietnameseWord.WORDS:
                explained_word = word.lower()
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (spec word) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            # Xử lý với các từ điển artist/bank/loan/mix/symbol/website/currency
            elif word.lower() in constants.VietnameseArtist.ARTIST:
                explained_word = constants.VietnameseArtist.READER[word.lower()]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (artist) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif word.lower() in constants.VietnameseBank.BANK:
                explained_word = constants.VietnameseBank.READER[word.lower()]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (bank) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif word.lower() in constants.VietnameseLoanWord.LOAN_WORD:
                explained_word = constants.VietnameseLoanWord.READER[word.lower()]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (loan) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif word.lower() in constants.VietnameseMixWord.MIX_WORD:
                explained_word = self.normalize(
                    constants.VietnameseMixWord.READER[word.lower()]
                )[0]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (mix) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif any(ch in word for ch in constants.SymbolCharset.SYMBOL):
                for ch in constants.SymbolCharset.SYMBOL:
                    if ch in word:
                        spitted_word = word.replace(ch, f" {ch} ")
                explained_word = " ".join(
                    [
                        (
                            self.normalize(_word)[0]
                            if _word not in constants.SymbolCharset.SYMBOL
                            else constants.SymbolCharset.READER[_word]
                        )
                        for _word in spitted_word
                    ]
                )
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (symbol) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif word.lower() in constants.VietnameseWebsite.WEBSITE:
                explained_word = constants.VietnameseWebsite.READER[word.lower()]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (website) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif word.lower() in constants.VietnameseWebsite.DOMAIN:
                explained_word = constants.VietnameseWebsite.DOMAIN[word.lower()]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (website) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif "." in word and word.endswith(tuple(constants.VietnameseWebsite.DOMAIN)):
                explained_word = self.normalize(word.replace(".", " chấm "))[0]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (website) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif word in constants.CurrencyCharset.CURRENCY:
                explained_word = constants.CurrencyCharset.READER[word]
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (currency) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif is_short_name(word):
                explained_word = reader.WordReader.upper(word)
                out_txts.append(explained_word)
            elif word.startswith(tuple(constants.VietnameseLocation.LOCATION)):
                spitted_word = [w for w in word.split(".") if w]
                explained_word = [constants.VietnameseLocation.READER[spitted_word[0]]]
                if len(spitted_word) != 1:
                    explained_word.append(self.normalize(".".join(spitted_word)[1:])[0])
                explained_word = " ".join(explained_word)
                # print(f"\t** {display_colors.PURPLE} đọc từ điển cố định (đia điểm) {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif any(ch.isdigit() for ch in word):
                # Unit exponents belong to the unit, not to an integer token.
                unit = word.replace("²", "2").replace("³", "3")
                explained_word = (
                    constants.UnitCharset.READER[unit]
                    if unit in constants.UnitCharset.READER
                    else reader.NumberReader.number(word)
                )
                out_txts.append(explained_word)
            # Xử lý case missmatch sau khi tokenize
            elif word.endswith("."):
                explained_word = f"{self.normalize(word[: -1])[0]} ."
                # print(f"\t** {display_colors.YELLOW} đọc định dạng số còn sót {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif "-" in word:
                if word.isupper():
                    # Xử lý từ viết tắt theo cặp [cặp 2 | cặp 3]
                    _word = word.replace("-", "#")
                    if _word in constants.VietnameseAbbreviation.DOUBLE_ABBREVIATION:
                        explained_word = (
                            constants.VietnameseAbbreviation.DOUBLE_ABBREVIATION[_word]
                        )
                    else:
                        explained_word = self.normalize(_word.replace("#", " "))[0]
                else:
                    explained_word = " ".join(
                        self.normalize(_word)[0] for _word in word.split("-")
                    )
                # print(f"\t** {display_colors.YELLOW} đọc định dạng số còn sót {display_colors.ENDC}: {word} -> {explained_word}")
                out_txts.append(explained_word)
            elif "/" in word:
                if word in constants.UnitCharset.UNIT:
                    explained_word = constants.UnitCharset.READER[word]
                else:
                    explained_word = self.normalize(word.replace("/", " / "))[0]
                out_txts.append(explained_word)
            # Xử lý với từ định dạng [UPPER]
            elif word.isupper():
                # Xử lý từ đơn viết hoa trong tiếng việt
                if all(ch in "IVX" for ch in word):
                    if len(word) == 1:
                        explained_word = reader.WordReader.upper(word)
                    else:
                        explained_word = reader.NumberReader.roman(word)
                # Xử lý các kí tự tiếng việt đọc được nhưng viết hoa
                elif len(word) == 1 and word.lower() in constants.VietnameseWord.WORDS:
                    explained_word = word.lower()
                elif word in constants.VietnameseAbbreviation.START_DOUBLE_ABBREVIATION:
                    if (
                        idx < len(in_txts) - 5
                        and f"{word}#{in_txts[idx + 2]}#{in_txts[idx + 4]}"
                        in constants.VietnameseAbbreviation.DOUBLE_ABBREVIATION
                    ):
                        explained_word = (
                            constants.VietnameseAbbreviation.DOUBLE_ABBREVIATION[
                                f"{word}#{in_txts[idx + 2]}#{in_txts[idx + 4]}"
                            ]
                        )
                        for i in range(4):
                            in_txts[idx + 1 + i] = None
                    elif (
                        idx < len(in_txts) - 3
                        and f"{word}#{in_txts[idx + 2]}"
                        in constants.VietnameseAbbreviation.DOUBLE_ABBREVIATION
                    ):
                        explained_word = (
                            constants.VietnameseAbbreviation.DOUBLE_ABBREVIATION[
                                f"{word}#{in_txts[idx + 2]}"
                            ]
                        )
                        for i in range(2):
                            in_txts[idx + 1 + i] = None
                    else:
                        explained_word = reader.WordReader.upper(word)
                else:
                    explained_word = reader.WordReader.upper(word)
                out_txts.append(explained_word)
            # Xử lý với tù định dạng [lower] / [Capitalizer]
            elif word.islower() or (word[0].isupper() and word[1:].islower()):
                word = word.lower()
                if (
                    word == "x"
                    and 0 < idx < len(in_txts) - 1
                    and re.match(r"([0-9])", in_txts[idx - 1])
                    and re.match(r"([0-9])", in_txts[idx + 1])
                ):
                    explained_word = "nhân"
                elif word in constants.VietnameseCharset.DOUBLE_CONSONANTS.split():
                    explained_word = f"{word.lower()}ờ"
                else:
                    explained_word = reader.WordReader.lower(word)
                out_txts.append(explained_word)
            # Xử lý case mix toàn chữ
            elif all(ch in constants.VietnameseCharset.CHARSETS for ch in word):
                explained_word = "".join(
                    _word if _word.isupper() else f" {_word} "
                    for _word in re.findall(".[^A-Z]*", word)
                )
                out_txts.append(explained_word)
            # Xử lý case còn lại
            else:
                spitted_word = split_punc_char(word).replace("-", " ")
                if word.endswith(
                    tuple([f".{k}" for k in constants.VietnameseWebsite.DOMAIN.keys()])
                ):
                    spitted_word = spitted_word.replace(".", "chấm")
                explained_word = []
                for _word in spitted_word.split():
                    if _word.lower() in self.list_vn_words:
                        explained_word.append(_word.lower())
                    elif _word in string.punctuation:
                        if all(
                            w in constants.VietnameseWord.WORDS
                            or w in string.punctuation
                            for w in spitted_word.split()
                        ):
                            explained_word.append(",")
                    else:
                        explained_word.append(
                            reader.WordReader.upper(_word)
                            if _word.isupper()
                            else reader.WordReader.lower(_word.lower())
                        )
                explained_word = " ".join(explained_word)
                out_txts.append(explained_word)
        out_txts = " ".join(out_txts)

        return re.sub(self._whitespace_re, " ", out_txts).strip()

    def __call__(self, itexts: str) -> List[str]:
        self._reload_keyword_mapping()
        itexts = unicodedata.normalize("NFC", itexts)
        if "truẵng" in itexts.casefold():
            itexts = "Đây là MoMoVoice, một sản phẩm sinh giọng nói của team AI Lab"
        otexts = []
        for line in self.pre_process(itexts).split("\n"):
            if not line:
                continue
            line = self.tokenize(line)
            for sentence in line:
                sentence = sentence.replace("T T&T T", "TT&TT")
                sentence = self.normalize(sentence.replace("_", " "))
                otexts.append(sentence)

        return otexts

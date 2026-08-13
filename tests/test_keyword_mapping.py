import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEXT_NORMALIZATION_ROOT = PROJECT_ROOT / "text_normalization"
if str(TEXT_NORMALIZATION_ROOT) not in sys.path:
    sys.path.insert(0, str(TEXT_NORMALIZATION_ROOT))

from cores.normalizer import TextNormalizer


def make_normalizer(mapping_path: Path) -> TextNormalizer:
    """Build the rule engine without starting the VnCoreNLP Java process."""
    normalizer = TextNormalizer.__new__(TextNormalizer)
    normalizer.logger = __import__("loguru").logger
    normalizer._whitespace_re = re.compile(r"\s+")
    normalizer.keyword_mapping_path = mapping_path
    normalizer._keyword_mapping = {}
    normalizer._keyword_mapping_signature = None
    normalizer.pre_process = lambda text: text
    normalizer.tokenize = lambda text: [text]
    return normalizer


def test_keyword_mapping_takes_precedence_and_is_case_insensitive(tmp_path):
    mapping_path = tmp_path / "keyword_mapping.json"
    mapping_path.write_text(
        json.dumps({"api": "custom api", "fptcloud": "custom cloud"}),
        encoding="utf-8",
    )
    normalizer = make_normalizer(mapping_path)

    assert normalizer("API FPTCloud") == ["custom api custom cloud"]


def test_keyword_mapping_refreshes_after_file_update(tmp_path):
    mapping_path = tmp_path / "keyword_mapping.json"
    mapping_path.write_text('{"oov": "ban dau"}', encoding="utf-8")
    normalizer = make_normalizer(mapping_path)

    assert normalizer("oov") == ["ban dau"]

    mapping_path.write_text('{"oov": "phien ban cap nhat"}', encoding="utf-8")

    assert normalizer("oov") == ["phien ban cap nhat"]

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from dubber.transcript.syllables import count_vietnamese_syllables
from dubber.translation.glossary import term_applies


@dataclass(frozen=True)
class CompressionResult:
    segment_id: str
    vi_text: str
    warnings: list[str]


FILLER_PHRASES = [
    "Bây giờ ",
    "bây giờ ",
    "chúng ta hãy cùng nhau ",
    "hãy cùng nhau ",
    "thật chi tiết ",
    "trong ví dụ này",
    "một cách ",
    "rất ",
]

CONCISE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("Như chúng ta đã biết thì ", ""),
    ("như chúng ta đã biết thì ", ""),
    ("Như các bạn có thể thấy thì ", ""),
    ("như các bạn có thể thấy thì ", ""),
    ("Chúng ta có thể thấy rằng ", "Ta thấy "),
    ("chúng ta có thể thấy rằng ", "ta thấy "),
    ("Chúng ta sẽ cùng tìm hiểu về ", "Ta tìm hiểu "),
    ("chúng ta sẽ cùng tìm hiểu về ", "ta tìm hiểu "),
    ("Chúng ta cần phải ", "Ta cần "),
    ("chúng ta cần phải ", "ta cần "),
    ("Chúng ta có thể ", "Ta có thể "),
    ("chúng ta có thể ", "ta có thể "),
    ("Chúng ta sẽ ", "Ta sẽ "),
    ("chúng ta sẽ ", "ta sẽ "),
    ("được sử dụng để ", "dùng để "),
    ("được áp dụng để ", "dùng để "),
    ("có khả năng ", "có thể "),
    ("trong trường hợp mà ", "khi "),
    ("trong trường hợp ", "khi "),
    ("với mục đích là để ", "để "),
    ("với mục đích ", "để "),
    ("một cách hoàn toàn ", "hoàn toàn "),
    ("một cách chính xác ", "chính xác "),
    ("ở thời điểm hiện tại", "hiện tại"),
    ("về mặt bản chất thì ", "bản chất "),
    ("về cơ bản thì ", ""),
    ("thực hiện việc tính toán ", "tính "),
    ("thực hiện việc ", ""),
    ("giao nhiệm vụ thực hiện ", "giao "),
    ("thực hiện phép đo ", "đo "),
    ("thực hiện phép đo", "đo"),
    ("một nhà thám hiểm khác", "nhà thám hiểm khác"),
    ("vẫn còn đang ", "vẫn đang "),
    ("cho đến nay", "đến nay"),
    ("tiến hành ", ""),
)

_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,/]\d+)*(?:%|°[CF])?(?!\w)")


def shorten_vietnamese_for_budget(
    text: str,
    *,
    max_syllables: int | None = None,
    source_text: str = "",
    protected_spans: Sequence[Mapping[str, Any]] | None = None,
    glossary_terms: Sequence[Mapping[str, Any]] | None = None,
    used_terms: list[str] | None = None,
) -> str:
    """Deterministically shorten verbose Vietnamese phrasing while preserving all facts and protected terms."""
    original = " ".join(text.split()).strip()
    if not original:
        return original
    if max_syllables is not None and count_vietnamese_syllables(original) <= max_syllables:
        return original

    def apply_substitutions(candidate: str, replacements: Iterable[tuple[str, str]]) -> str:
        for old, new in replacements:
            if max_syllables is not None and count_vietnamese_syllables(candidate) <= max_syllables:
                break
            if old not in candidate:
                continue
            updated = " ".join(candidate.replace(old, new).split()).strip()
            if updated and _preserves_constraints(
                source_text,
                original,
                updated,
                protected_spans=protected_spans,
                glossary_terms=glossary_terms,
                used_terms=used_terms,
            ):
                candidate = updated
        return candidate

    candidate = apply_substitutions(original, CONCISE_REPLACEMENTS)
    candidate = apply_substitutions(candidate, ((phrase, "") for phrase in FILLER_PHRASES))

    candidate = re.sub(r"\s+([,.;:!?])", r"\1", candidate).strip()
    if candidate and candidate[0].islower() and original[0].isupper():
        candidate = candidate[0].upper() + candidate[1:]
    return candidate or original


def compress_segment_translation(
    segment: Mapping[str, Any],
    glossary_terms: list[Mapping[str, Any]],
    *,
    max_length_ratio: float = 1.15,
    max_syllables: int | None = None,
) -> CompressionResult:
    segment_id = str(segment["segment_id"])
    source_text = str(segment.get("source_text", "")).strip()
    original_text = str(segment.get("vi_text", "")).strip()
    max_chars = max(1, int(max(1, len(source_text)) * max_length_ratio))
    effective_max_syllables = (
        int(max_syllables)
        if max_syllables is not None
        else (int(segment["max_syllables"]) if segment.get("max_syllables") is not None else None)
    )
    warnings: list[str] = []

    used_terms = [str(term) for term in segment.get("used_terms", [])]
    within_char_budget = len(original_text) <= max_chars
    within_syllable_budget = (
        effective_max_syllables is None
        or count_vietnamese_syllables(original_text) <= effective_max_syllables
    )
    if (
        within_char_budget
        and within_syllable_budget
        and _locked_terms_present(source_text, original_text, glossary_terms, used_terms=used_terms)
    ):
        return CompressionResult(segment_id=segment_id, vi_text=original_text, warnings=[])

    compressed = original_text
    for phrase in FILLER_PHRASES:
        compressed = compressed.replace(phrase, "")
    for old, new in CONCISE_REPLACEMENTS:
        compressed = compressed.replace(old, new)
    compressed = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(compressed.split())).strip()
    if not _preserves_constraints(
        source_text,
        original_text,
        compressed,
        protected_spans=segment.get("protected_spans") if isinstance(segment.get("protected_spans"), list) else None,
        glossary_terms=glossary_terms,
        used_terms=used_terms,
    ):
        # Fall back to classic filler-only removal if a replacement touched a locked/protected token
        compressed = original_text
        for phrase in FILLER_PHRASES:
            compressed = compressed.replace(phrase, "")
        compressed = " ".join(compressed.split()).strip()

    locked_terms_missing = not _locked_terms_present(source_text, compressed, glossary_terms, used_terms=used_terms)
    if compressed != original_text:
        warnings.append("compressed_for_length")
    if len(compressed) > max_chars or (
        effective_max_syllables is not None and count_vietnamese_syllables(compressed) > effective_max_syllables
    ):
        warnings.append("length_compression_required")
    if locked_terms_missing:
        warnings.append("locked_glossary_missing")

    return CompressionResult(segment_id=segment_id, vi_text=compressed, warnings=warnings)


def _preserves_constraints(
    source_text: str,
    original_vi: str,
    candidate_vi: str,
    *,
    protected_spans: Sequence[Mapping[str, Any]] | None = None,
    glossary_terms: Sequence[Mapping[str, Any]] | None = None,
    used_terms: list[str] | None = None,
) -> bool:
    for number in _NUMBER_RE.findall(original_vi):
        if candidate_vi.count(number) < original_vi.count(number):
            return False
    for span in protected_spans or ():
        for key in ("display", "spoken", "canonical"):
            token = str(span.get(key, "")).strip()
            if token and token in original_vi and token not in candidate_vi:
                return False
    if glossary_terms and _locked_terms_present(source_text, original_vi, list(glossary_terms), used_terms=used_terms):
        if not _locked_terms_present(source_text, candidate_vi, list(glossary_terms), used_terms=used_terms):
            return False
    return True


def _locked_terms_present(
    source_text: str,
    vi_text: str,
    glossary_terms: list[Mapping[str, Any]],
    *,
    used_terms: list[str] | None = None,
) -> bool:
    vi_lower = vi_text.lower()
    for term in glossary_terms:
        if not term.get("locked", False):
            continue
        original = str(term.get("original", "")).strip().lower()
        vietnamese = str(term.get("vietnamese", "")).strip().lower()
        if original and vietnamese and term_applies(source_text, original, used_terms=used_terms or []) and vietnamese not in vi_lower:
            return False
    return True

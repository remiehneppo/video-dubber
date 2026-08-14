from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal


PLANNER_VERSION = "sentence-first-v2"
BoundaryType = Literal["sentence_terminal", "clause_boundary", "llm_adjudicated", "manual"]
BoundarySelector = Callable[[list[dict[str, object]], list[int], int], list[int]]

_TERMINAL_PUNCTUATION = (".", "?", "!", ";", ":", "。", "？", "！")
_CLAUSE_PUNCTUATION = (",", "—", "–")
_CONJUNCTIONS = {"and", "but", "or", "so", "because", "while", "although", "however", "therefore"}
_DANGLING_LEFT = {
    "a", "an", "the", "and", "or", "but", "of", "to", "for", "with", "by",
    "as", "that", "which", "who", "whose", "what", "when", "where", "how",
    "will", "would", "could", "should", "can", "may", "might", "must", "have", "has", "had",
    "is", "are", "was", "were", "be", "been", "being", "called", "named", "policy",
}
_DANGLING_RIGHT = {
    "of", "to", "for", "with", "by", "as", "than", "from", "is", "are", "was", "were",
}
_FORBIDDEN_PAIRS = {("this", "is"), ("policy", "is"), ("we", "have"), ("called", "modified")}


@dataclass(frozen=True)
class BoundaryDecision:
    boundary_type: BoundaryType
    word_index: int
    confidence: float
    reason: str
    requires_review: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SemanticUnit:
    semantic_unit_id: str
    word_start: int
    word_end: int
    start_ms: int
    end_ms: int
    source_text: str
    source_text_raw: str
    words: list[dict[str, object]]
    parent_segment_ids: list[str]
    source_chunk_ids: list[str]
    boundary: BoundaryDecision
    risk_flags: list[str]
    sentence_id: str
    continuation_index: int
    continuation_count: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data.update({
            "segment_id": self.semantic_unit_id,
            "duration_ms": self.end_ms - self.start_ms,
            "word_range": {"start": self.word_start, "end_exclusive": self.word_end},
            "boundary_type": self.boundary.boundary_type,
            "boundary_confidence": self.boundary.confidence,
            "boundary_reason": self.boundary.reason,
            "review_required": self.boundary.requires_review,
        })
        return data


def build_source_sentences(
    segments: list[dict[str, Any]],
    *,
    natural_pause_ms: int = 700,
    max_duration_ms: int = 6_000,
    boundary_selector: BoundarySelector | None = None,
) -> list[dict[str, object]]:
    """Plan ordered semantic units without dropping or duplicating timeline words."""
    words = _timeline_words(segments)
    if not words:
        fallback_units: list[dict[str, object]] = []
        for index, segment in enumerate(segments, start=1):
            source_text = str(segment.get("source_text", "")).strip()
            start_ms = int(segment.get("start_ms", 0))
            end_ms = int(segment.get("end_ms", start_ms))
            if not source_text or end_ms <= start_ms:
                continue
            unit_id = f"semantic_{index:06d}"
            fallback_units.append({
                "semantic_unit_id": unit_id,
                "segment_id": unit_id,
                "word_start": 0,
                "word_end": 0,
                "word_range": {"start": 0, "end_exclusive": 0},
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": end_ms - start_ms,
                "source_text": source_text,
                "source_text_raw": str(segment.get("source_text_raw", source_text)),
                "words": [],
                "parent_segment_ids": [str(segment.get("segment_id", ""))],
                "source_chunk_ids": _source_chunk_ids(segment),
                "boundary": BoundaryDecision(
                    "manual", -1, 0.0, "word_timestamps_missing", requires_review=True
                ).to_dict(),
                "boundary_type": "manual",
                "boundary_confidence": 0.0,
                "boundary_reason": "word_timestamps_missing",
                "review_required": True,
                "risk_flags": list(dict.fromkeys([
                    *list(segment.get("risk_flags", [])), "word_timestamps_missing",
                ])),
                "sentence_id": f"sentence_{index:06d}",
                "continuation_index": 1,
                "continuation_count": 1,
            })
        return fallback_units

    sentence_ranges: list[tuple[int, int, BoundaryDecision]] = []
    start = 0
    for index, word in enumerate(words):
        text = str(word["text"]).rstrip()
        if text.endswith(_TERMINAL_PUNCTUATION):
            sentence_ranges.append((start, index + 1, BoundaryDecision(
                "sentence_terminal", index, 1.0, "terminal_punctuation"
            )))
            start = index + 1
            continue
        if index + 1 >= len(words):
            continue
        pause_ms = int(words[index + 1]["start_ms"]) - int(word["end_ms"])
        if pause_ms >= natural_pause_ms and _is_safe_boundary(words, index):
            sentence_ranges.append((start, index + 1, BoundaryDecision(
                "clause_boundary", index, 0.92, f"natural_pause_{pause_ms}ms"
            )))
            start = index + 1
    if start < len(words):
        sentence_ranges.append((start, len(words), BoundaryDecision(
            "clause_boundary", len(words) - 1, 0.95, "end_of_timeline"
        )))

    units: list[SemanticUnit] = []
    for sentence_number, (sentence_start, sentence_end, final_boundary) in enumerate(sentence_ranges, start=1):
        ranges = _split_long_sentence(
            words,
            sentence_start,
            sentence_end,
            max_duration_ms=max_duration_ms,
            natural_pause_ms=natural_pause_ms,
            boundary_selector=boundary_selector,
            final_boundary=final_boundary,
        )
        sentence_id = f"sentence_{sentence_number:06d}"
        for continuation_index, (unit_start, unit_end, boundary) in enumerate(ranges, start=1):
            units.append(_semantic_unit_from_range(
                words,
                unit_start,
                unit_end,
                boundary,
                sentence_id=sentence_id,
                continuation_index=continuation_index,
                continuation_count=len(ranges),
                unit_number=len(units) + 1,
            ))
    _validate_exact_word_coverage(units, len(words))
    return [unit.to_dict() for unit in units]


def _split_long_sentence(
    words: list[dict[str, object]],
    start: int,
    end: int,
    *,
    max_duration_ms: int,
    natural_pause_ms: int,
    boundary_selector: BoundarySelector | None,
    final_boundary: BoundaryDecision,
) -> list[tuple[int, int, BoundaryDecision]]:
    if int(words[end - 1]["end_ms"]) - int(words[start]["start_ms"]) <= max_duration_ms:
        return [(start, end, final_boundary)]

    result: list[tuple[int, int, BoundaryDecision]] = []
    cursor = start
    while int(words[end - 1]["end_ms"]) - int(words[cursor]["start_ms"]) > max_duration_ms:
        valid = [
            index
            for index in range(cursor, end - 1)
            if int(words[index]["end_ms"]) - int(words[cursor]["start_ms"]) <= max_duration_ms
            and _is_clause_boundary(words, index, natural_pause_ms=natural_pause_ms)
        ]
        selected: int | None = valid[-1] if valid else None
        boundary: BoundaryDecision | None = None
        if selected is not None:
            boundary = BoundaryDecision("clause_boundary", selected, 0.9, "validated_clause_boundary")
        else:
            overlong_clauses = [
                index for index in range(cursor, end - 1)
                if _is_clause_boundary(words, index, natural_pause_ms=natural_pause_ms)
            ]
            if overlong_clauses:
                selected = overlong_clauses[0]
                boundary = BoundaryDecision(
                    "clause_boundary", selected, 0.9,
                    "validated_clause_boundary_exceeds_timing_limit", requires_review=True,
                )
        if selected is None and boundary_selector is not None:
            allowed = [index for index in range(cursor, end - 1) if _is_safe_boundary(words, index)]
            chosen = boundary_selector(words, allowed, max_duration_ms)
            if chosen and chosen == sorted(set(chosen)) and all(index in allowed for index in chosen):
                selected = chosen[0]
                if int(words[selected]["end_ms"]) - int(words[cursor]["start_ms"]) <= max_duration_ms:
                    boundary = BoundaryDecision("llm_adjudicated", selected, 0.9, "llm_selected_valid_word_index")
                else:
                    selected = None
        if selected is None or boundary is None:
            review_boundary = BoundaryDecision(
                "manual", end - 1, 0.0, "no_confident_clause_boundary", requires_review=True
            )
            return [*result, (cursor, end, review_boundary)]
        result.append((cursor, selected + 1, boundary))
        cursor = selected + 1
    result.append((cursor, end, final_boundary))
    return result


def _is_clause_boundary(words: list[dict[str, object]], index: int, *, natural_pause_ms: int) -> bool:
    if not _is_safe_boundary(words, index):
        return False
    left = str(words[index]["text"]).rstrip()
    right = _normalized_token(str(words[index + 1]["text"]))
    pause_ms = int(words[index + 1]["start_ms"]) - int(words[index]["end_ms"])
    return left.endswith(_CLAUSE_PUNCTUATION) or pause_ms >= natural_pause_ms or right in _CONJUNCTIONS


def _is_safe_boundary(words: list[dict[str, object]], index: int) -> bool:
    left_raw = str(words[index]["text"])
    right_raw = str(words[index + 1]["text"])
    left = _normalized_token(left_raw)
    right = _normalized_token(right_raw)
    if left in _DANGLING_LEFT or right in _DANGLING_RIGHT or (left, right) in _FORBIDDEN_PAIRS:
        return False
    if _identifier_continues(left_raw, right_raw):
        return False
    if _formula_token(left) and _formula_token(right):
        return False
    return True


def _identifier_continues(left: str, right: str) -> bool:
    combined = f"{left}{right}"
    return (
        left.endswith((".", "_", "/", "-"))
        or right.startswith((".", "_", "/", "-"))
        or bool(re.fullmatch(r"[A-Za-z_$][\w$]*[._/:-][\w$./:-]+", combined))
    )


def _formula_token(token: str) -> bool:
    return bool(re.fullmatch(r"(?:\d+(?:[./]\d+)?|[a-z]|pi|π|dr|dx|dy|dt|[+*/=^-])", token))


def _timeline_words(segments: list[dict[str, Any]]) -> list[dict[str, object]]:
    words: list[dict[str, object]] = []
    for segment in segments:
        segment_id = str(segment.get("segment_id", ""))
        source_chunk_ids = _source_chunk_ids(segment)
        risk_flags = list(segment.get("risk_flags", []))
        raw_words = segment.get("words")
        if not isinstance(raw_words, list):
            continue
        valid_words = [word for word in raw_words if isinstance(word, dict)]
        source_raw_tokens = str(segment.get("source_text_raw", "")).split()
        aligned_raw_tokens = source_raw_tokens if len(source_raw_tokens) == len(valid_words) else []
        for word_index, raw_word in enumerate(valid_words):
            text = str(raw_word.get("text") or raw_word.get("word") or "").strip()
            start_ms = int(raw_word.get("start_ms", 0))
            end_ms = int(raw_word.get("end_ms", 0))
            if not text or end_ms <= start_ms:
                continue
            words.append({
                **raw_word,
                "text": text,
                "raw_text": str(raw_word.get("raw_text") or (aligned_raw_tokens[word_index] if aligned_raw_tokens else text)),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "parent_segment_id": segment_id,
                "source_chunk_ids": source_chunk_ids,
                "risk_flags": risk_flags,
            })
    ordered = sorted(words, key=lambda word: (int(word["start_ms"]), int(word["end_ms"])))
    for index, word in enumerate(ordered):
        word["word_index"] = index
    return ordered


def _semantic_unit_from_range(
    words: list[dict[str, object]], start: int, end: int, boundary: BoundaryDecision, *,
    sentence_id: str, continuation_index: int, continuation_count: int, unit_number: int,
) -> SemanticUnit:
    group = words[start:end]
    parents = list(dict.fromkeys(str(word["parent_segment_id"]) for word in group))
    source_chunk_ids = list(dict.fromkeys(str(chunk) for word in group for chunk in list(word.get("source_chunk_ids", []))))
    risk_flags = list(dict.fromkeys(str(flag) for word in group for flag in list(word.get("risk_flags", []))))
    if continuation_count > 1:
        risk_flags.append("sentence_split_at_clause")
    if boundary.requires_review:
        risk_flags.append("semantic_boundary_review_required")
    clean_words: list[dict[str, object]] = []
    for source in group:
        word = dict(source)
        word.pop("parent_segment_id", None)
        word.pop("risk_flags", None)
        clean_words.append(word)
    return SemanticUnit(
        semantic_unit_id=f"semantic_{unit_number:06d}", word_start=start, word_end=end,
        start_ms=int(group[0]["start_ms"]), end_ms=int(group[-1]["end_ms"]),
        source_text=_join_words(group, "text"), source_text_raw=_join_words(group, "raw_text"),
        words=clean_words, parent_segment_ids=parents, source_chunk_ids=source_chunk_ids,
        boundary=boundary, risk_flags=list(dict.fromkeys(risk_flags)), sentence_id=sentence_id,
        continuation_index=continuation_index, continuation_count=continuation_count,
    )


def _validate_exact_word_coverage(units: list[SemanticUnit], word_count: int) -> None:
    cursor = 0
    for unit in units:
        if unit.word_start != cursor or unit.word_end <= unit.word_start:
            raise ValueError("semantic units must cover words exactly once in order")
        cursor = unit.word_end
    if cursor != word_count:
        raise ValueError("semantic units do not cover the complete word timeline")


def _normalized_token(text: str) -> str:
    return re.sub(r"^\W+|\W+$", "", text.casefold())


def _source_chunk_ids(segment: dict[str, Any]) -> list[str]:
    raw_ids = segment.get("source_chunk_ids")
    if isinstance(raw_ids, list):
        return list(dict.fromkeys(str(item) for item in raw_ids if str(item)))
    raw_id = str(segment.get("source_chunk_id", ""))
    return [raw_id] if raw_id else []


def _join_words(words: list[dict[str, object]], key: str) -> str:
    text = " ".join(str(word.get(key, word.get("text", ""))).strip() for word in words).strip()
    return re.sub(r"\s+([,.;:!?])", r"\1", text)

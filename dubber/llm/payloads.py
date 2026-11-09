from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any


def minified_json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compact_glossary_segment(segment: Mapping[str, Any]) -> dict[str, object]:
    return {
        "segment_id": str(segment.get("segment_id", "")),
        "source_text": str(segment.get("source_text", "")),
        "protected_spans": list(segment.get("protected_spans", [])),
    }


def compact_translation_target(segment: Mapping[str, Any]) -> dict[str, object]:
    payload: dict[str, object] = {
        "segment_id": str(segment.get("segment_id", "")),
        "source_text": str(segment.get("source_text", "")),
        "duration_ms": int(segment.get("duration_ms", 0)),
    }
    if segment.get("target_syllables") is not None:
        payload["target_syllables"] = int(segment["target_syllables"])
    if segment.get("max_syllables") is not None:
        payload["max_syllables"] = int(segment["max_syllables"])
    return payload


def compact_translation_context(segment: Mapping[str, Any]) -> dict[str, str]:
    return {
        "segment_id": str(segment.get("segment_id", "")),
        "source_text": str(segment.get("source_text", "")),
    }


def relevant_glossary_terms(
    terms: Sequence[Mapping[str, Any]],
    *,
    targets: Sequence[Mapping[str, Any]],
    context: Sequence[Mapping[str, Any]] = (),
    protected_spans_by_id: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[dict[str, object]]:
    target_ids = {str(item.get("segment_id", "")) for item in targets}
    all_ids = target_ids | {str(item.get("segment_id", "")) for item in context}
    target_text = "\n".join(str(item.get("source_text", "")) for item in targets)
    all_text = target_text + "\n" + "\n".join(str(item.get("source_text", "")) for item in context)
    protected = {
        str(span.get("canonical", "")).casefold()
        for segment_id, spans in (protected_spans_by_id or {}).items()
        if segment_id in target_ids
        for span in spans
        if str(span.get("canonical", "")).strip()
    }
    selected: list[dict[str, object]] = []
    for term in terms:
        original = str(term.get("original", "")).strip()
        source_ids = {str(value) for value in term.get("source_segments", [])}
        appears = bool(original and re.search(rf"(?<!\w){re.escape(original)}(?!\w)", all_text, re.IGNORECASE))
        target_bound = bool(source_ids & target_ids) or original.casefold() in protected or bool(
            original and re.search(rf"(?<!\w){re.escape(original)}(?!\w)", target_text, re.IGNORECASE)
        )
        if target_bound or appears or bool(source_ids & all_ids):
            item = {
                key: term[key]
                for key in (
                    "term_id", "original", "vietnamese", "category", "locked",
                    "source_segments",
                )
                if key in term
            }
            item["target_bound"] = target_bound
            selected.append(item)
    return sorted(
        selected,
        key=lambda item: (
            not bool(item.get("target_bound")),
            str(item.get("term_id", "")),
            str(item.get("original", "")).casefold(),
        ),
    )


def chunks(values: Sequence[Any], size: int) -> list[list[Any]]:
    return [list(values[index:index + size]) for index in range(0, len(values), size)]

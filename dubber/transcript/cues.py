from __future__ import annotations

import hashlib
from typing import Any

from dubber.transcript.sentences import build_source_sentences


def build_dubbing_cues(
    segments: list[dict[str, Any]],
    *,
    target_duration_ms: int = 4000,
    min_duration_ms: int = 1500,
    max_duration_ms: int = 6000,
) -> list[dict[str, object]]:
    """Pack complete semantic units into timing cues; never split a unit here."""
    if not 0 < min_duration_ms <= target_duration_ms <= max_duration_ms:
        raise ValueError("cue durations must satisfy 0 < min <= target <= max")
    semantic_units = (
        [dict(segment) for segment in segments]
        if all(segment.get("semantic_unit_id") for segment in segments)
        else build_source_sentences(segments, max_duration_ms=max_duration_ms)
    )
    if not semantic_units:
        return []

    groups: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []
    for unit in semantic_units:
        if not current:
            current = [unit]
            continue
        combined_duration = int(unit["end_ms"]) - int(current[0]["start_ms"])
        current_duration = int(current[-1]["end_ms"]) - int(current[0]["start_ms"])
        same_sentence = str(unit.get("sentence_id", "")) == str(current[-1].get("sentence_id", ""))
        must_keep_sentence_together = same_sentence and combined_duration <= max_duration_ms
        should_pack = combined_duration <= max_duration_ms and (
            must_keep_sentence_together
            or current_duration < min_duration_ms
            or combined_duration <= target_duration_ms
        )
        if should_pack:
            current.append(unit)
        else:
            groups.append(current)
            current = [unit]
    if current:
        groups.append(current)

    groups = _pack_short_groups(groups, max_duration_ms=max_duration_ms, min_duration_ms=min_duration_ms)
    cues = [_cue_from_units(group, max_duration_ms=max_duration_ms) for group in groups]
    _validate_cue_unit_coverage(cues, semantic_units)
    return cues


def _pack_short_groups(
    groups: list[list[dict[str, object]]], *, max_duration_ms: int, min_duration_ms: int
) -> list[list[dict[str, object]]]:
    packed = [list(group) for group in groups]
    index = 0
    while index < len(packed):
        duration = int(packed[index][-1]["end_ms"]) - int(packed[index][0]["start_ms"])
        if duration >= min_duration_ms:
            index += 1
            continue
        if index + 1 < len(packed):
            combined = int(packed[index + 1][-1]["end_ms"]) - int(packed[index][0]["start_ms"])
            if combined <= max_duration_ms:
                packed[index:index + 2] = [[*packed[index], *packed[index + 1]]]
                continue
        if index > 0:
            combined = int(packed[index][-1]["end_ms"]) - int(packed[index - 1][0]["start_ms"])
            if combined <= max_duration_ms:
                packed[index - 1:index + 1] = [[*packed[index - 1], *packed[index]]]
                index -= 1
                continue
        index += 1
    return packed


def _cue_from_units(group: list[dict[str, object]], *, max_duration_ms: int) -> dict[str, object]:
    start_ms = int(group[0]["start_ms"])
    end_ms = int(group[-1]["end_ms"])
    semantic_unit_ids = [str(unit["semantic_unit_id"]) for unit in group]
    parents = list(dict.fromkeys(
        str(parent) for unit in group for parent in list(unit.get("parent_segment_ids", []))
    ))
    source_chunk_ids = list(dict.fromkeys(
        str(chunk) for unit in group for chunk in list(unit.get("source_chunk_ids", []))
    ))
    source_text = " ".join(str(unit.get("source_text", "")).strip() for unit in group).strip()
    source_text_raw = " ".join(str(unit.get("source_text_raw", unit.get("source_text", ""))).strip() for unit in group).strip()
    duration_ms = end_ms - start_ms
    risk_flags = list(dict.fromkeys(
        str(flag) for unit in group for flag in list(unit.get("risk_flags", []))
    ))
    if duration_ms > max_duration_ms:
        risk_flags.append("cue_duration_exceeds_max_for_safe_boundary")
    identity = f"{'|'.join(semantic_unit_ids)}:{start_ms}:{end_ms}".encode("utf-8")
    sentence_ids = list(dict.fromkeys(str(unit.get("sentence_id", "")) for unit in group if unit.get("sentence_id")))
    return {
        "cue_id": f"cue_{hashlib.sha256(identity).hexdigest()[:12]}",
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": duration_ms,
        "source_text": source_text,
        "source_text_raw": source_text_raw,
        "translated_text": "",
        "semantic_unit_ids": semantic_unit_ids,
        "sentence_ids": sentence_ids,
        "boundary_confidence": min(float(unit.get("boundary_confidence", 1.0)) for unit in group),
        "boundary_types": list(dict.fromkeys(str(unit.get("boundary_type", "")) for unit in group)),
        "continuation": any(int(unit.get("continuation_count", 1)) > 1 for unit in group),
        "parent_segment_ids": parents,
        "source_chunk_ids": source_chunk_ids,
        "risk_flags": list(dict.fromkeys(risk_flags)),
    }


def _validate_cue_unit_coverage(cues: list[dict[str, object]], units: list[dict[str, object]]) -> None:
    expected = [str(unit["semantic_unit_id"]) for unit in units]
    actual = [str(unit_id) for cue in cues for unit_id in list(cue.get("semantic_unit_ids", []))]
    if actual != expected or len(actual) != len(set(actual)):
        raise ValueError("dubbing cues must cover semantic units exactly once in order")

from __future__ import annotations

import hashlib
import math
from typing import Any

from dubber.transcript.sentences import build_source_sentences
from dubber.transcript.syllables import compute_syllable_budget


def build_dubbing_cues(
    segments: list[dict[str, Any]],
    *,
    target_duration_ms: int = 4000,
    min_duration_ms: int = 1500,
    max_duration_ms: int = 6000,
    target_sps: float = 4.2,
    max_speedup_ratio: float = 1.2,
) -> list[dict[str, object]]:
    """Pack complete semantic units into timing cues using Dynamic Programming; never split a unit here."""
    if not 0 < min_duration_ms <= target_duration_ms <= max_duration_ms:
        raise ValueError("cue durations must satisfy 0 < min <= target <= max")
    semantic_units = (
        [dict(segment) for segment in segments]
        if all(segment.get("semantic_unit_id") for segment in segments)
        else build_source_sentences(segments, max_duration_ms=max_duration_ms)
    )
    if not semantic_units:
        return []

    groups = _dp_pack_semantic_units(
        semantic_units,
        target_duration_ms=target_duration_ms,
        min_duration_ms=min_duration_ms,
        max_duration_ms=max_duration_ms,
    )
    groups = _pack_short_groups(groups, max_duration_ms=max_duration_ms, min_duration_ms=min_duration_ms)
    cues: list[dict[str, object]] = []
    for index, group in enumerate(groups):
        next_start_ms = int(groups[index + 1][0]["start_ms"]) if index + 1 < len(groups) else None
        cues.append(
            _cue_from_units(
                group,
                max_duration_ms=max_duration_ms,
                next_cue_start_ms=next_start_ms,
                target_sps=target_sps,
                max_speedup_ratio=max_speedup_ratio,
            )
        )
    _validate_cue_unit_coverage(cues, semantic_units)
    return cues


def _dp_pack_semantic_units(
    semantic_units: list[dict[str, object]],
    *,
    target_duration_ms: int,
    min_duration_ms: int,
    max_duration_ms: int,
) -> list[list[dict[str, object]]]:
    n = len(semantic_units)
    if n <= 1:
        return [list(semantic_units)] if n == 1 else []

    dp = [math.inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0

    for i in range(n):
        if dp[i] == math.inf:
            continue
        start_ms = int(semantic_units[i]["start_ms"])
        for j in range(i + 1, n + 1):
            end_ms = int(semantic_units[j - 1]["end_ms"])
            combined_duration = end_ms - start_ms
            if j > i + 1 and combined_duration > max_duration_ms:
                break

            # Base quadratic deviation from target_duration_ms
            cost = ((combined_duration - target_duration_ms) / 1000.0) ** 2

            # Penalize groups shorter than min_duration_ms so short fragments merge cleanly
            if combined_duration < min_duration_ms:
                cost += ((min_duration_ms - combined_duration) / 200.0) ** 2 * 12.0

            # Penalize splitting a sentence across two cues when keeping them together fits max_duration_ms
            if j < n:
                left_sentence = str(semantic_units[j - 1].get("sentence_id", ""))
                right_sentence = str(semantic_units[j].get("sentence_id", ""))
                if left_sentence and left_sentence == right_sentence:
                    with_next_duration = int(semantic_units[j]["end_ms"]) - start_ms
                    if with_next_duration <= max_duration_ms:
                        cost += 40.0

            # Avoid greedily packing unrelated sentences past target_duration_ms unless avoiding a short cue
            if j > i + 1 and combined_duration > target_duration_ms:
                all_same_sentence = len(
                    {str(unit.get("sentence_id", "")) for unit in semantic_units[i:j]}
                ) == 1
                prev_duration = int(semantic_units[j - 2]["end_ms"]) - start_ms
                last_unit_duration = int(semantic_units[j - 1]["end_ms"]) - int(semantic_units[j - 1]["start_ms"])
                if not all_same_sentence and prev_duration >= min_duration_ms and last_unit_duration >= min_duration_ms:
                    cost += 12.0

            candidate = dp[i] + cost
            if candidate < dp[j]:
                dp[j] = candidate
                prev[j] = i

    spans: list[tuple[int, int]] = []
    cursor = n
    while cursor > 0:
        parent = prev[cursor]
        if parent < 0:
            parent = cursor - 1
        spans.append((parent, cursor))
        cursor = parent
    spans.reverse()
    return [semantic_units[start:end] for start, end in spans]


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


def _cue_from_units(
    group: list[dict[str, object]],
    *,
    max_duration_ms: int,
    next_cue_start_ms: int | None = None,
    target_sps: float = 4.2,
    max_speedup_ratio: float = 1.2,
) -> dict[str, object]:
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
    free_silence_after_ms = max(0, next_cue_start_ms - end_ms) if next_cue_start_ms is not None else 0
    budget = compute_syllable_budget(
        duration_ms,
        free_silence_after_ms,
        sps=target_sps,
        max_speedup=max_speedup_ratio,
    )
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
        "available_silence_ms": int(budget["available_silence_ms"]),
        "effective_window_ms": int(budget["effective_window_ms"]),
        "target_syllables": int(budget["target_syllables"]),
        "max_syllables": int(budget["max_syllables"]),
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

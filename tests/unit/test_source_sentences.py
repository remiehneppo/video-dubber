from __future__ import annotations

import pytest

from dubber.transcript.cues import build_dubbing_cues
from dubber.transcript.sentences import build_source_sentences


def test_source_sentences_merge_incomplete_clause_across_asr_segments() -> None:
    segments = [
        {
            "segment_id": "seg_000001",
            "source_text": "Changing those parameters will",
            "risk_flags": ["word_timestamp_repaired"],
            "words": [
                {"text": "Changing", "start_ms": 0, "end_ms": 300},
                {"text": "those", "start_ms": 320, "end_ms": 500},
                {"text": "parameters", "start_ms": 520, "end_ms": 900},
                {"text": "will", "start_ms": 920, "end_ms": 1100},
            ],
        },
        {
            "segment_id": "seg_000002",
            "source_text": "change the probabilities.",
            "risk_flags": [],
            "words": [
                {"text": "change", "start_ms": 1120, "end_ms": 1400},
                {"text": "the", "start_ms": 1420, "end_ms": 1540},
                {"text": "probabilities.", "start_ms": 1560, "end_ms": 2100},
            ],
        },
    ]

    sentences = build_source_sentences(segments)

    assert len(sentences) == 1
    assert sentences[0]["source_text"] == "Changing those parameters will change the probabilities."
    assert sentences[0]["parent_segment_ids"] == ["seg_000001", "seg_000002"]
    assert sentences[0]["start_ms"] == 0
    assert sentences[0]["end_ms"] == 2100
    cues = build_dubbing_cues(sentences, target_duration_ms=2000, min_duration_ms=1000, max_duration_ms=3000)
    assert cues[0]["parent_segment_ids"] == ["seg_000001", "seg_000002"]


def test_source_sentences_keep_incomplete_phrase_across_long_pause() -> None:
    segments = [
        {
            "segment_id": "seg_000001",
            "words": [
                {"text": "all", "start_ms": 0, "end_ms": 200},
                {"text": "of", "start_ms": 220, "end_ms": 400},
                {"text": "the", "start_ms": 1500, "end_ms": 1700},
                {"text": "parameters.", "start_ms": 1720, "end_ms": 2200},
            ],
        }
    ]

    sentences = build_source_sentences(segments, natural_pause_ms=700)

    assert [sentence["source_text"] for sentence in sentences] == ["all of the parameters."]


@pytest.mark.parametrize(
    ("left", "right"),
    [("This", "is"), ("policy", "is"), ("we", "have"), ("called", "modified")],
)
def test_sentence_first_planner_never_splits_forbidden_dependency(left: str, right: str) -> None:
    words = [
        {"text": "context,", "start_ms": 0, "end_ms": 300},
        {"text": left, "start_ms": 400, "end_ms": 700},
        {"text": right, "start_ms": 1900, "end_ms": 2200},
        {"text": "complete.", "start_ms": 2300, "end_ms": 2700},
    ]
    units = build_source_sentences(
        [{"segment_id": "seg_1", "words": words}], natural_pause_ms=700, max_duration_ms=1600
    )

    joined = " | ".join(str(unit["source_text"]) for unit in units)
    assert f"{left} | {right}" not in joined
    assert [word["word_index"] for unit in units for word in unit["words"]] == list(range(4))
    assert any("semantic_boundary_review_required" in unit["risk_flags"] for unit in units)


def test_llm_boundary_contract_rejects_invalid_indices_and_requires_review() -> None:
    words = [
        {"text": f"word{index}", "start_ms": index * 500, "end_ms": index * 500 + 300}
        for index in range(10)
    ]
    units = build_source_sentences(
        [{"segment_id": "seg_1", "words": words}],
        max_duration_ms=1600,
        boundary_selector=lambda _words, _allowed, _max: [999, 2, 2],
    )

    assert len(units) == 1
    assert units[0]["boundary_type"] == "manual"
    assert units[0]["review_required"] is True


def test_semantic_units_cover_word_timeline_exactly_once() -> None:
    words = [
        {
            "text": f"word{index}{',' if index in {6, 13} else '.' if index == 19 else ''}",
            "start_ms": index * 310,
            "end_ms": index * 310 + 220,
        }
        for index in range(20)
    ]
    units = build_source_sentences([{"segment_id": "seg_1", "words": words}], max_duration_ms=2500)

    indices = [word["word_index"] for unit in units for word in unit["words"]]
    assert indices == list(range(len(words)))
    assert all(int(left["end_ms"]) <= int(right["start_ms"]) for left, right in zip(units, units[1:]))

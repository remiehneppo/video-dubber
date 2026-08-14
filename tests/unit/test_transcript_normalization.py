from __future__ import annotations

from copy import deepcopy
import random

import pytest

from dubber.domain.profiles import load_domain_profile
from dubber.transcript.cues import build_dubbing_cues
from dubber.transcript import normalization as normalization_module
from dubber.transcript.normalization import normalize_transcript_segments


def _reference_collapse_repeated_asr_loops(
    words: list[dict[str, object]],
    *,
    min_phrase_words: int = 8,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Production detector before the indexed candidate optimization."""
    collapsed = list(words)
    edits: list[dict[str, object]] = []
    while True:
        content = [
            (index, token)
            for index, word in enumerate(collapsed)
            if (
                token := normalization_module._comparison_token(
                    str(word.get("text") or word.get("word") or "")
                )
            )
        ]
        match: tuple[int, int, int] | None = None
        for phrase_length in range(min_phrase_words, len(content) // 2 + 1):
            for start in range(0, len(content) - (2 * phrase_length) + 1):
                phrase = [token for _, token in content[start:start + phrase_length]]
                next_phrase = [
                    token
                    for _, token in content[start + phrase_length:start + (2 * phrase_length)]
                ]
                if phrase != next_phrase:
                    continue
                copies = 2
                while start + ((copies + 1) * phrase_length) <= len(content):
                    candidate = [
                        token
                        for _, token in content[
                            start + (copies * phrase_length):start + ((copies + 1) * phrase_length)
                        ]
                    ]
                    if candidate != phrase:
                        break
                    copies += 1
                match = (start, phrase_length, copies)
                break
            if match is not None:
                break
        if match is None:
            break

        start, phrase_length, copies = match
        first_end = content[start + phrase_length - 1][0]
        remove_start = content[start + phrase_length][0]
        remove_end = content[start + (copies * phrase_length) - 1][0]
        while remove_end + 1 < len(collapsed) and not normalization_module._comparison_token(
            str(collapsed[remove_end + 1].get("text") or collapsed[remove_end + 1].get("word") or "")
        ):
            remove_end += 1
        original = normalization_module._join_words(collapsed[remove_start:remove_end + 1])
        retained = normalization_module._join_words(collapsed[content[start][0]:first_end + 1])
        retained_segment_id = str(collapsed[content[start][0]].get("_segment_id", ""))
        removed_segment_ids = list(dict.fromkeys(
            str(word.get("_segment_id", ""))
            for word in collapsed[remove_start:remove_end + 1]
            if str(word.get("_segment_id", ""))
        ))
        prefix = normalization_module._join_words(collapsed[:remove_start])
        start_char = len(prefix) + (1 if prefix else 0)
        del collapsed[remove_start:remove_end + 1]
        edits.append(
            {
                "rule_id": "generic.repeated_asr_loop",
                "original": original,
                "normalized": retained,
                "start_char": start_char,
                "end_char": start_char + len(original),
                "confidence": 0.88,
                "reason": f"Removed {copies - 1} immediately repeated ASR copies of a {phrase_length}-word phrase.",
                "retained_segment_id": retained_segment_id,
                "removed_segment_ids": removed_segment_ids,
            }
        )
    return collapsed, edits


def _segments_from_tokens(tokens: list[str], split_points: tuple[int, ...] = ()) -> list[dict[str, object]]:
    boundaries = (0, *split_points, len(tokens))
    segments: list[dict[str, object]] = []
    for segment_index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        words = [
            {"text": token, "start_ms": index * 220, "end_ms": index * 220 + 160}
            for index, token in enumerate(tokens[start:end], start=start)
        ]
        if not words:
            continue
        segments.append(
            {
                "segment_id": f"seg_{segment_index:06d}",
                "source_text": " ".join(tokens[start:end]),
                "start_ms": words[0]["start_ms"],
                "end_ms": words[-1]["end_ms"],
                "duration_ms": words[-1]["end_ms"] - words[0]["start_ms"],
                "words": words,
            }
        )
    return segments


def _assert_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    segments: list[dict[str, object]],
) -> None:
    profile = load_domain_profile("general", explicit_profile="generic")
    actual = normalize_transcript_segments(deepcopy(segments), profile)
    with monkeypatch.context() as patch:
        patch.setattr(
            normalization_module,
            "_collapse_repeated_asr_loops",
            _reference_collapse_repeated_asr_loops,
        )
        expected = normalize_transcript_segments(deepcopy(segments), profile)
    assert actual == expected


@pytest.mark.parametrize(
    ("tokens", "split_points"),
    [
        ([f"exact_{index}" for index in range(8)] * 2, ()),
        ([f"long_{index}" for index in range(129)] * 2, (130,)),
        (
            ["Alpha,", "BETA", "gamma!", "Delta", "epsilon", "ZETA", "eta", "theta"]
            + ["alpha", "beta.", "GAMMA", "delta?", "EPSILON", "zeta", "ETA", "theta!"],
            (7, 13),
        ),
        (["overlap"] * 32, (9, 21)),
        (
            [f"first_{index}" for index in range(8)] * 2
            + ["separator"]
            + [f"second_{index}" for index in range(10)] * 3,
            (12, 25, 38),
        ),
        (
            [f"long_first_{index}" for index in range(10)] * 2
            + ["separator"]
            + [f"short_later_{index}" for index in range(8)] * 2,
            (13, 27),
        ),
        (["yes", "I", "really", "mean", "this", "is", "very", "important"] * 2, (8,)),
    ],
)
def test_indexed_asr_loop_detector_matches_reference_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    tokens: list[str],
    split_points: tuple[int, ...],
) -> None:
    _assert_matches_reference(monkeypatch, _segments_from_tokens(tokens, split_points))


def test_indexed_asr_loop_detector_matches_reference_generated_transcripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(20260812)
    vocabulary = [f"word_{index}" for index in range(14)]
    punctuation = ["", ",", ".", "!", "?"]
    transcripts: list[list[str]] = []
    for _ in range(40):
        tokens = [
            f"{rng.choice(vocabulary)}{rng.choice(punctuation)}"
            for _ in range(rng.randint(0, 45))
        ]
        if len(tokens) >= 8 and rng.random() < 0.7:
            phrase_length = rng.randint(8, min(14, len(tokens)))
            phrase_start = rng.randint(0, len(tokens) - phrase_length)
            phrase = tokens[phrase_start:phrase_start + phrase_length]
            insertion = rng.randint(0, len(tokens))
            copies = rng.randint(2, 4)
            tokens[insertion:insertion] = phrase * copies
        transcripts.append(tokens)

    for tokens in transcripts:
        if not tokens:
            continue
        split_points = tuple(sorted({
            rng.randint(1, len(tokens) - 1)
            for _ in range(min(3, max(0, len(tokens) - 1)))
        }))
        _assert_matches_reference(monkeypatch, _segments_from_tokens(tokens, split_points))


def test_indexed_asr_loop_detector_leaves_long_unique_transcript_unchanged(
) -> None:
    words = [
        {"text": f"unique_{index}", "start_ms": index * 20, "end_ms": index * 20 + 10}
        for index in range(4_000)
    ]

    collapsed, edits = normalization_module._collapse_repeated_asr_loops(words)

    assert collapsed == words
    assert edits == []


def test_indexed_asr_loop_detector_bounds_collision_heavy_seed_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback_calls = 0
    original_fallback = normalization_module._find_repeated_asr_loop_by_suffix_lcp

    def recording_fallback(tokens: list[str], *, min_phrase_words: int) -> tuple[int, int, int] | None:
        nonlocal fallback_calls
        fallback_calls += 1
        return original_fallback(tokens, min_phrase_words=min_phrase_words)

    monkeypatch.setattr(
        normalization_module,
        "_find_repeated_asr_loop_by_suffix_lcp",
        recording_fallback,
    )
    seed = [f"seed_{index}" for index in range(8)]
    tokens = [
        token
        for block in range(100)
        for token in [*seed, f"unique_tail_{block}"]
    ]
    repeated_phrase = [f"repeated_{index}" for index in range(200)]
    tokens.extend(repeated_phrase * 2)

    match = normalization_module._find_repeated_asr_loop(tokens, min_phrase_words=8)

    assert match == (900, 200, 2)
    assert fallback_calls == 1


def test_calculus_source_normalization_repairs_doctor_as_dr_with_provenance() -> None:
    profile = load_domain_profile("mathematics", explicit_profile="calculus")
    segments = [
        {
            "segment_id": "seg_1",
            "source_text": "Each ring has thickness doctor, a tiny change in radius.",
            "start_ms": 0,
            "end_ms": 2000,
            "duration_ms": 2000,
            "words": [
                {"text": "Each", "start_ms": 0, "end_ms": 200},
                {"text": "doctor,", "start_ms": 900, "end_ms": 1200},
            ],
        }
    ]

    normalized = normalize_transcript_segments(segments, profile)

    segment = normalized[0]
    assert segment["source_text_raw"] == "Each ring has thickness doctor, a tiny change in radius."
    assert segment["source_text"] == "Each ring has thickness dr, a tiny change in radius."
    assert segment["source_text_normalized"] == segment["source_text"]
    assert segment["normalization_edits"][0]["rule_id"] == "calculus.doctor_to_dr"
    assert segment["normalization_confidence"] == 0.92
    assert "source_normalized_calculus_notation" in segment["risk_flags"]
    assert segment["words"][1]["text"] == "dr,"
    assert segment["words"][1]["raw_text"] == "doctor,"
    assert segment["protected_spans"][0]["canonical"] == "dr"

    cue = build_dubbing_cues(
        normalized,
        target_duration_ms=1200,
        min_duration_ms=500,
        max_duration_ms=2000,
    )[0]
    assert cue["source_text"] == "Each dr,"
    assert cue["source_text_raw"] == "Each doctor,"


def test_source_normalization_does_not_rewrite_doctor_without_calculus_context() -> None:
    profile = load_domain_profile("general")
    normalized = normalize_transcript_segments(
        [{"segment_id": "seg_1", "source_text": "The doctor explains the story."}],
        profile,
    )

    assert normalized[0]["source_text"] == "The doctor explains the story."
    assert normalized[0]["normalization_edits"] == []


def test_source_normalization_collapses_repeated_asr_loop_before_cue_planning() -> None:
    profile = load_domain_profile("AI, Coding, data science, Education", explicit_profile="generic")
    phrase = "which now has had a chance to be influenced by all the other vectors in this sequence"
    words = []
    for index, token in enumerate((phrase + ", " + phrase + ", " + phrase + ".").replace(",", " ,").replace(".", " .").split()):
        words.append({"text": token, "start_ms": index * 220, "end_ms": index * 220 + 160})

    normalized = normalize_transcript_segments([
        {
            "segment_id": "seg_loop",
            "source_text": " ".join(word["text"] for word in words),
            "start_ms": 0,
            "end_ms": words[-1]["end_ms"],
            "duration_ms": words[-1]["end_ms"],
            "words": words,
        }
    ], profile)

    segment = normalized[0]
    assert segment["source_text"].lower().count("chance to be influenced") == 1
    assert "source_normalized_repetitive_asr_loop" in segment["risk_flags"]
    assert segment["normalization_edits"][0]["rule_id"] == "generic.repeated_asr_loop"
    assert max(int(word["end_ms"]) for word in segment["words"]) < 5000

    cues = build_dubbing_cues(normalized, target_duration_ms=4000, min_duration_ms=1500, max_duration_ms=6000)
    joined = " ".join(str(cue["source_text"]) for cue in cues).lower()
    assert joined.count("chance to be influenced") == 1


def test_source_normalization_collapses_repeated_asr_loop_across_segments() -> None:
    profile = load_domain_profile("AI", explicit_profile="generic")
    phrase = "which now has had a chance to be influenced by all the other vectors in this sequence"
    texts = [f"At the end, {phrase}, {phrase}, {phrase},", f"{phrase}, {phrase},"]
    cursor = 0
    segments = []
    for segment_index, text in enumerate(texts, start=1):
        words = []
        for token in text.replace(",", " ,").split():
            words.append({"text": token, "start_ms": cursor, "end_ms": cursor + 160})
            cursor += 220
        segments.append(
            {
                "segment_id": f"seg_{segment_index:06d}",
                "source_text": text,
                "start_ms": words[0]["start_ms"],
                "end_ms": words[-1]["end_ms"],
                "duration_ms": words[-1]["end_ms"] - words[0]["start_ms"],
                "words": words,
            }
        )

    normalized = normalize_transcript_segments(segments, profile)

    joined = " ".join(str(segment["source_text"]) for segment in normalized).lower()
    assert joined.count("chance to be influenced") == 1
    assert [segment["segment_id"] for segment in normalized] == ["seg_000001"]
    assert normalized[0]["end_ms"] < segments[1]["start_ms"]
    assert normalized[0]["normalization_edits"][0]["removed_segment_ids"] == [
        "seg_000001",
        "seg_000002",
    ]

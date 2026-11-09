from __future__ import annotations

from dubber.transcript.cues import build_dubbing_cues
from dubber.transcript.syllables import compute_syllable_budget, count_vietnamese_syllables


def test_count_vietnamese_syllables_handles_words_numbers_and_acronyms() -> None:
    assert count_vietnamese_syllables("Ta tính đạo hàm riêng tại điểm này.") == 8
    # Acronyms and numbers count as multiple spoken syllables
    assert count_vietnamese_syllables("Mô hình GPU với 100 tham số") >= 8
    assert count_vietnamese_syllables("env.reset") >= 3


def test_compute_syllable_budget_borrows_bounded_silence() -> None:
    budget = compute_syllable_budget(3000, 1000, sps=4.0, max_speedup=1.25, max_borrow_silence_ms=800, reserve_ms=100)
    # 3000ms + min(800, 1000 - 100) = 3800ms -> 3.8s * 4.0 = 15.2 -> 15 target syllables
    assert budget["available_silence_ms"] == 800
    assert budget["effective_window_ms"] == 3800
    assert budget["target_syllables"] == 15
    assert budget["max_syllables"] == 19


def test_dp_cue_planner_attaches_syllable_budgets_and_balances_groups() -> None:
    units = [
        {
            "semantic_unit_id": f"semantic_{idx:06d}",
            "sentence_id": f"sentence_{idx:06d}",
            "start_ms": idx * 2000,
            "end_ms": idx * 2000 + 1600,
            "source_text": f"Sentence {idx}.",
            "parent_segment_ids": ["seg_000001"],
            "source_chunk_ids": ["wchunk_000001"],
            "risk_flags": [],
        }
        for idx in range(5)
    ]
    cues = build_dubbing_cues(units, target_duration_ms=3600, min_duration_ms=1500, max_duration_ms=5800)
    assert len(cues) == 3
    for cue in cues:
        assert int(cue["effective_window_ms"]) >= int(cue["duration_ms"])
        assert int(cue["target_syllables"]) >= 4
        assert int(cue["max_syllables"]) >= int(cue["target_syllables"])

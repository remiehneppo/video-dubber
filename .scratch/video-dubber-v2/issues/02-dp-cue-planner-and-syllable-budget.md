# 02: Dynamic Programming Cue Planner & Vietnamese Syllable Budget

Status: done

## Objective
Upgrade dubbing cue construction to use Dynamic Programming over semantic units and attach isochronous Vietnamese syllable budgets to each cue.

## Scope
- `dubber/transcript/syllables.py`
- `dubber/transcript/cues.py`
- `tests/unit/test_dp_cue_planner.py`

## Requirements
1. Create `dubber/transcript/syllables.py` with:
   - `count_vietnamese_syllables(text: str) -> int`: Accurately estimates spoken Vietnamese syllables, accounting for multi-syllable numbers, acronyms, and English technical tokens.
   - `compute_syllable_budget(duration_ms: int, free_silence_after_ms: int, *, sps: float = 4.2, max_speedup: float = 1.2, max_borrow_silence_ms: int = 1200, reserve_ms: int = 120) -> dict[str, int | float]`.
2. Update `dubber/transcript/cues.py`:
   - Partition `semantic_units` into dubbing cues using Dynamic Programming (`_dp_pack_semantic_units`) so cue durations cluster around `target_duration_ms`, respect sentence unity when `combined_duration <= max_duration_ms`, and avoid short orphan tails.
   - Attach `available_silence_ms`, `effective_window_ms`, `target_syllables`, and `max_syllables` to each cue dictionary.
   - Preserve exact coverage validation (`_validate_cue_unit_coverage`).

## Acceptance Criteria
- Existing `tests/unit/test_transcript_segmentation.py` and new `tests/unit/test_dp_cue_planner.py` pass.

## Comments
- Created `dubber/transcript/syllables.py` with `count_vietnamese_syllables` and `compute_syllable_budget`.
- Upgraded `dubber/transcript/cues.py` with `_dp_pack_semantic_units` and attached syllable budget fields (`available_silence_ms`, `effective_window_ms`, `target_syllables`, `max_syllables`) to dubbing cues.
- Verified with `tests/unit/test_dp_cue_planner.py`, `tests/unit/test_dubbing_cues.py`, `tests/unit/test_source_sentences.py`, and `tests/unit/test_transcript_normalization.py` (32 passed).


# 03: Isochronous Translation & Pre-TTS Syllable Compression

Status: done

## Objective
Make translation syllable-budget-aware from the start and upgrade deterministic Vietnamese text compression so translations fit cue windows before TTS synthesis.

## Scope
- `dubber/llm/payloads.py`
- `dubber/translation/compressor.py`
- `dubber/pipeline/stages.py`
- `tests/unit/test_isochronous_translation.py`

## Requirements
1. Include `target_syllables` and `max_syllables` in `compact_translation_target()` when present on the segment, and guide the translation prompt in `dubber/pipeline/stages.py` to aim within `max_syllables` without dropping technical facts or protected spans.
2. Upgrade `dubber/translation/compressor.py`:
   - Add verbose-to-concise Vietnamese phrase replacements (e.g., `"chúng ta có thể thấy rằng "` -> `"ta thấy "`, `"được sử dụng để "` -> `"dùng để "`, etc.) alongside filler removal.
   - Support optional `max_syllables` constraint in `compress_segment_translation()` and provide a helper `shorten_vietnamese_for_budget(text: str, *, max_syllables: int | None = None, protected_spans: list[Mapping[str, Any]] | None = None, glossary_terms: list[Mapping[str, Any]] | None = None) -> str` that safely shortens Vietnamese text while preserving numbers, code tokens, protected spans, and locked glossary terms.

## Acceptance Criteria
- All existing translation tests and new `tests/unit/test_isochronous_translation.py` pass.

## Comments
- Updated `compact_translation_target` in `dubber/llm/payloads.py` to propagate `target_syllables` and `max_syllables`.
- Upgraded `dubber/translation/compressor.py` with `CONCISE_REPLACEMENTS`, `shorten_vietnamese_for_budget`, and `max_syllables` support in `compress_segment_translation`.
- Verified with `tests/unit/test_isochronous_translation.py`, `tests/unit/test_translation_compressor.py`, `tests/unit/test_llm_optimization.py`, and `tests/unit/test_pipeline_translation_context.py` (60 passed).


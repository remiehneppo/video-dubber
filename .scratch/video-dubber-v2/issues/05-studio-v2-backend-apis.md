# 05: Studio V2 Backend APIs (Waveform Peaks, Timing Edits, 1-Click Shorten & Syllable Metadata)

Status: done

## Objective
Extend the FastAPI Studio backend (`web/studio.py`) with V2 dubbing workstation endpoints and metadata while keeping all existing routes and revision locks backward-compatible.

## Scope
- `web/studio.py`
- `tests/web/test_studio_editor.py`

## Requirements
1. Extend `_editor(paths)` cue items with V2 pacing metadata:
   - `available_silence_ms`, `effective_window_ms`, `target_syllables`, `max_syllables`, `spoken_syllables`, `speech_rate_sps`.
   - Respect `start_ms` and `end_ms` overrides saved in `tts_interactive_overrides.v1.json`.
2. Extend `CueEdit` in `PUT /api/jobs/{job_id}/editor` to accept optional `start_ms: int | None = None` and `end_ms: int | None = None`:
   - Validate `0 <= start_ms < end_ms` and ensure non-overlapping monotonically ordered cue intervals across the job timeline (`HTTP 400` on invalid or overlapping timing).
3. Add `GET /api/jobs/{job_id}/editor/peaks`:
   - Compute normalized waveform peaks (`list[float]` in `[0.0, 1.0]`, default 600 buckets) from `audio/source_audio.wav` (or synthesized cue audio / fallback synthetic envelope when source audio is absent in synthetic unit-test fixtures) using NumPy and cache in `artifacts/waveform_peaks.v1.json`.
4. Add `POST /api/jobs/{job_id}/editor/shorten`:
   - Accept `{cue_id, text?, target_syllables?}` and return `{cue_id, original_text, shortened_text, original_syllables, shortened_syllables, target_syllables, max_syllables}` using `shorten_vietnamese_for_budget` while validating `protected_spans`.

## Acceptance Criteria
- New and existing tests in `tests/web/test_studio_editor.py` pass.

## Comments
- Implemented `start_ms` and `end_ms` timing override validation in `PUT /api/jobs/{job_id}/editor`.
- Added V2 syllable and window metadata (`available_silence_ms`, `effective_window_ms`, `target_syllables`, `max_syllables`, `spoken_syllables`, `speech_rate_sps`) to cue dictionaries in `_editor`.
- Implemented `GET /api/jobs/{job_id}/editor/peaks` for waveform visualization with disk caching in `artifacts/waveform_peaks.v1.json`.
- Implemented `POST /api/jobs/{job_id}/editor/shorten` for 1-click deterministic/intelligent Vietnamese shortening.
- Verified with `tests/web/test_studio_editor.py` (7 passed).


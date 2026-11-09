# 01: ASR Word-Timestamp Calibration & Acoustic Clamping

Status: done

## Objective
Prevent Whisper/OpenAI-compatible ASR word-timestamp drift across leading/trailing silences from distorting downstream cue durations and pause detection.

## Scope
- `dubber/asr/timestamps.py`
- `tests/unit/test_asr_timestamps_v2.py`

## Requirements
1. Implement `clamp_word_timestamps_to_speech(units: list[TimestampUnit], wav_path: Path | None = None, *, max_word_duration_ms: int = 1200, silence_rms_threshold: int = 120) -> tuple[list[TimestampUnit], bool]`.
2. When `wav_path` is provided and exists, inspect 10ms PCM16 RMS frames inside any word exceeding `max_word_duration_ms` and clamp `start_ms` / `end_ms` to the active speech span (retaining a small natural margin).
3. When `wav_path` is omitted, clamp extreme word durations (`> max_word_duration_ms`) using character-proportional speech duration bounds while keeping word timestamps monotonic and non-overlapping.
4. Keep `normalize_asr_timestamps()` 100% backward-compatible with existing unit tests.

## Acceptance Criteria
- Unit tests in `tests/unit/test_asr_timestamps_v2.py` verify both waveform-backed clamping and heuristic clamping on stretched boundary words.

## Comments
- Implemented `clamp_word_timestamps_to_speech` and `clamp_long_words` option in `dubber/asr/timestamps.py`.
- Verified with `tests/unit/test_asr_timestamps_v2.py` and `tests/unit/test_asr_word_chunking.py` (10 passed).


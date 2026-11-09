# 04: Rubber Band R3 Time-Stretcher, Micro-Pause Compaction & NumPy Track Mixer

Status: done

## Objective
Improve Vietnamese TTS audio naturalness during duration alignment and speed up commentary track mixing by >100x using in-memory NumPy DSP.

## Scope
- `dubber/tts/aligner.py`
- `dubber/tts/audio_quality.py`
- `dubber/tts/track_mixer.py`
- `dubber/tts/segment_producer.py`
- `tests/unit/test_tts_alignment.py`
- `tests/unit/test_numpy_track_mixer.py`

## Requirements
1. In `dubber/tts/audio_quality.py`, add `compact_internal_pauses_to_fit(audio_path: Path, target_duration_ms: int, *, silence_rms_threshold: int = 120, min_pause_ms: int = 160, keep_pause_ms: int = 90) -> bool` to gently trim internal pauses when a synthesized cue slightly exceeds its target window.
2. In `dubber/tts/aligner.py`:
   - Keep `build_atempo_chain(ratio)` intact for backward compatibility.
   - Add `build_rubberband_filter(ratio: float) -> str` (`rubberband=tempo=...:pitch=1.0:formant=preserved:transients=crisp:window=short`) and `has_rubberband_filter() -> bool`.
   - Use `rubberband` in `apply_time_stretch()` when available, falling back cleanly to `build_atempo_chain(ratio)` if `rubberband` is unavailable or fails.
3. In `dubber/tts/track_mixer.py`:
   - Add `assemble_commentary_track_numpy()` performing in-memory PCM16 loading, resampling to 44.1kHz, Active-Speech RMS normalization with gain ceiling, 8ms cosine edge fades, sample-accurate placement, and soft peak limiting.
   - Integrate with `assemble_commentary_track()` when default `FFmpegAdapter` methods are unpatched, while delegating to `ffmpeg` if unit tests monkeypatch `ffmpeg.assemble_commentary_track` or `ffmpeg.normalize_loudness`.

## Acceptance Criteria
- `tests/unit/test_tts_alignment.py` and `tests/unit/test_numpy_track_mixer.py` pass.

## Comments
- Added `compact_internal_pauses_to_fit` in `dubber/tts/audio_quality.py`.
- Added `build_rubberband_filter`, `has_rubberband_filter`, and automatic rubberband/atempo fallback in `dubber/tts/aligner.py`.
- Added `assemble_commentary_track_numpy` in `dubber/tts/track_mixer.py`.
- Verified with `tests/unit/test_tts_alignment.py`, `tests/unit/test_numpy_track_mixer.py`, `tests/unit/test_tts_track_mixer.py`, and `tests/unit/test_tts_audio_quality.py` (25 passed).


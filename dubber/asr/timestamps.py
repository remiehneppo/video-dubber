from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any
import wave


class MissingASRTimestampsError(ValueError):
    pass


@dataclass(frozen=True)
class TimestampUnit:
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class NormalizedASRTimestamps:
    source: str
    quality: str
    units: list[TimestampUnit]
    risk_flags: list[str]


@dataclass(frozen=True)
class _WordTimestampNormalization:
    units: list[TimestampUnit]
    complete: bool
    repaired: bool
    has_textual_entries: bool


def normalize_asr_timestamps(
    raw: dict[str, Any],
    *,
    chunk_start_ms: int,
    require_timestamps: bool,
    allow_chunk_text_fallback: bool,
    require_word_timestamps: bool = False,
    chunk_end_ms: int | None = None,
    wav_path: Path | None = None,
    clamp_long_words: bool = False,
) -> NormalizedASRTimestamps:
    raw_words = raw.get("words")
    word_result = _normalize_word_units(raw_words, chunk_start_ms=chunk_start_ms)
    if word_result.units:
        if require_word_timestamps and not word_result.complete:
            raise MissingASRTimestampsError("ASR word-level timestamps are incomplete or out of order")
        units = word_result.units
        clamped = False
        if clamp_long_words or wav_path is not None:
            units, clamped = clamp_word_timestamps_to_speech(
                units,
                wav_path=wav_path,
                chunk_start_ms=chunk_start_ms,
            )
        risk_flags = ["word_timestamp_repaired"] if word_result.repaired else []
        if clamped:
            risk_flags.append("word_timestamp_clamped")
        return NormalizedASRTimestamps(source="word", quality="word", units=units, risk_flags=risk_flags)

    if require_word_timestamps:
        if word_result.has_textual_entries:
            raise MissingASRTimestampsError("ASR word-level timestamps are incomplete or out of order")
        raise MissingASRTimestampsError("ASR response did not include word-level timestamps")

    segment_units = _segment_units(raw.get("segments"), chunk_start_ms=chunk_start_ms)
    if segment_units:
        return NormalizedASRTimestamps(source="segment", quality="segment", units=segment_units, risk_flags=["word_timestamps_missing"])

    text = str(raw.get("text", "")).strip()
    if allow_chunk_text_fallback and text and chunk_end_ms is not None:
        return NormalizedASRTimestamps(
            source="chunk",
            quality="chunk_fallback",
            units=[TimestampUnit(text=text, start_ms=chunk_start_ms, end_ms=chunk_end_ms)],
            risk_flags=["timestamps_missing", "chunk_text_fallback"],
        )

    if require_timestamps:
        raise MissingASRTimestampsError("ASR response did not include timestamps")

    return NormalizedASRTimestamps(source="none", quality="none", units=[], risk_flags=["timestamps_missing"])


def _normalize_word_units(words: Any, *, chunk_start_ms: int) -> _WordTimestampNormalization:
    if not isinstance(words, list):
        return _WordTimestampNormalization([], complete=False, repaired=False, has_textual_entries=False)

    entries: list[tuple[str, int | None, int | None]] = []
    for word in words:
        if not isinstance(word, dict):
            continue
        text = str(word.get("word") or word.get("text") or "").strip()
        if not text:
            continue
        entries.append(
            (
                text,
                _seconds_to_absolute_ms(word.get("start"), chunk_start_ms),
                _seconds_to_absolute_ms(word.get("end"), chunk_start_ms),
            )
        )

    if not entries:
        return _WordTimestampNormalization([], complete=False, repaired=False, has_textual_entries=False)
    if any(start is None or end is None for _, start, end in entries):
        return _WordTimestampNormalization([], complete=False, repaired=False, has_textual_entries=True)

    units: list[TimestampUnit] = []
    repaired = False
    cursor: int | None = None
    for index, (text, raw_start, raw_end) in enumerate(entries):
        start = int(raw_start)
        end = int(raw_end)
        original_start = start
        original_end = end
        if cursor is not None and start < cursor:
            start = cursor
        if end <= start:
            future_boundary = _future_word_timestamp_boundary(entries, index, start)
            end = min(start + 20, future_boundary) if future_boundary is not None and future_boundary > start else start + 20
        if end <= start:
            end = start + 20
        if start != original_start or end != original_end:
            repaired = True
        units.append(TimestampUnit(text=text, start_ms=start, end_ms=end))
        cursor = end

    complete = len(entries) == len(units) and all(
        current.start_ms >= previous.start_ms and current.end_ms >= previous.end_ms
        for previous, current in zip(units, units[1:])
    )
    return _WordTimestampNormalization(units, complete=complete, repaired=repaired, has_textual_entries=True)


def _future_word_timestamp_boundary(
    entries: list[tuple[str, int | None, int | None]],
    index: int,
    current_start_ms: int,
) -> int | None:
    for _, future_start, future_end in entries[index + 1:]:
        for value in (future_start, future_end):
            if value is not None and value > current_start_ms:
                return int(value)
    return None


def _segment_units(segments: Any, *, chunk_start_ms: int) -> list[TimestampUnit]:
    if not isinstance(segments, list):
        return []
    units: list[TimestampUnit] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        start = _seconds_to_absolute_ms(segment.get("start"), chunk_start_ms)
        end = _seconds_to_absolute_ms(segment.get("end"), chunk_start_ms)
        if start is None or end is None or end <= start:
            continue
        units.append(TimestampUnit(text=text, start_ms=start, end_ms=end))
    return units


def _seconds_to_absolute_ms(value: Any, chunk_start_ms: int) -> int | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return chunk_start_ms + int(seconds * 1000)


def clamp_word_timestamps_to_speech(
    units: list[TimestampUnit],
    wav_path: Path | None = None,
    *,
    chunk_start_ms: int = 0,
    max_word_duration_ms: int = 1200,
    silence_rms_threshold: int = 120,
    margin_ms: int = 40,
) -> tuple[list[TimestampUnit], bool]:
    """Clamp anomalously stretched Whisper word boundaries against speech energy or char-rate bounds."""
    if not units:
        return [], False

    frame_rms = _read_10ms_rms_frames(wav_path) if wav_path is not None and wav_path.is_file() else None
    clamped_units: list[TimestampUnit] = []
    any_clamped = False

    for index, unit in enumerate(units):
        duration = unit.end_ms - unit.start_ms
        if duration <= max_word_duration_ms:
            clamped_units.append(unit)
            continue

        new_start = unit.start_ms
        new_end = unit.end_ms

        if frame_rms is not None:
            local_start_ms = max(0, unit.start_ms - chunk_start_ms)
            local_end_ms = max(local_start_ms + 10, unit.end_ms - chunk_start_ms)
            start_frame = min(len(frame_rms), local_start_ms // 10)
            end_frame = min(len(frame_rms), (local_end_ms + 9) // 10)
            active = [
                f_idx
                for f_idx in range(start_frame, end_frame)
                if frame_rms[f_idx] > silence_rms_threshold
            ]
            if active:
                cand_start = chunk_start_ms + max(local_start_ms, active[0] * 10 - margin_ms)
                cand_end = chunk_start_ms + min(local_end_ms, (active[-1] + 1) * 10 + margin_ms)
                if cand_end - cand_start >= 60:
                    new_start, new_end = cand_start, cand_end
        else:
            clean_chars = max(1, len(unit.text.strip()))
            reasonable_ms = max(280, min(max_word_duration_ms, clean_chars * 110))
            prev_gap = unit.start_ms - units[index - 1].end_ms if index > 0 else 10_000
            next_gap = units[index + 1].start_ms - unit.end_ms if index + 1 < len(units) else 10_000
            if prev_gap >= next_gap and prev_gap >= 300:
                new_start = max(unit.start_ms, unit.end_ms - reasonable_ms)
            elif next_gap >= 300:
                new_end = min(unit.end_ms, unit.start_ms + reasonable_ms)
            else:
                half_trim = (duration - reasonable_ms) // 2
                new_start = unit.start_ms + half_trim
                new_end = new_start + reasonable_ms

        if index > 0 and new_start < clamped_units[-1].end_ms:
            new_start = clamped_units[-1].end_ms
        if new_end <= new_start:
            new_end = min(unit.end_ms, new_start + 60)
        if new_start != unit.start_ms or new_end != unit.end_ms:
            any_clamped = True
        clamped_units.append(TimestampUnit(text=unit.text, start_ms=new_start, end_ms=new_end))

    return clamped_units, any_clamped


def _read_10ms_rms_frames(wav_path: Path) -> list[int] | None:
    try:
        with wave.open(str(wav_path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            if sample_width != 2 or sample_rate <= 0 or channels <= 0:
                return None
            frames_per_10ms = max(1, sample_rate // 100)
            rms_list: list[int] = []
            while True:
                raw = wav.readframes(frames_per_10ms)
                if not raw:
                    break
                samples = struct.unpack(f"<{len(raw) // 2}h", raw)
                if not samples:
                    rms_list.append(0)
                    continue
                if channels > 1:
                    samples = samples[::channels]
                sq_mean = sum(s * s for s in samples) / len(samples)
                rms_list.append(int(math.sqrt(sq_mean)))
            return rms_list
    except (OSError, wave.Error, struct.error):
        return None

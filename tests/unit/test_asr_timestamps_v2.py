from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

from dubber.asr.timestamps import (
    TimestampUnit,
    clamp_word_timestamps_to_speech,
    normalize_asr_timestamps,
)


def _write_test_wav(path: Path, segments_ms: list[tuple[int, float]], sample_rate: int = 16000) -> None:
    frames: list[int] = []
    for duration_ms, amplitude in segments_ms:
        count = int(sample_rate * duration_ms / 1000)
        for idx in range(count):
            sample = int(amplitude * math.sin(2.0 * math.pi * 440.0 * idx / sample_rate))
            frames.append(max(-32768, min(32767, sample)))
    raw = struct.pack(f"<{len(frames)}h", *frames)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def test_clamp_word_timestamps_with_wav_energy(tmp_path: Path) -> None:
    wav_path = tmp_path / "chunk.wav"
    # 1200ms leading silence, 400ms active speech, 400ms trailing silence
    _write_test_wav(wav_path, [(1200, 0.0), (400, 8000.0), (400, 0.0)])
    units = [
        TimestampUnit(text="Hello", start_ms=0, end_ms=1600),
        TimestampUnit(text="world.", start_ms=1620, end_ms=1950),
    ]
    clamped, changed = clamp_word_timestamps_to_speech(units, wav_path=wav_path, margin_ms=30)
    assert changed is True
    assert clamped[0].start_ms >= 1150
    assert clamped[0].end_ms <= 1650
    assert clamped[1] == units[1]


def test_clamp_word_timestamps_heuristic_without_wav() -> None:
    units = [
        TimestampUnit(text="Now", start_ms=0, end_ms=2500),
        TimestampUnit(text="we", start_ms=2550, end_ms=2750),
        TimestampUnit(text="compute.", start_ms=2800, end_ms=5200),
    ]
    clamped, changed = clamp_word_timestamps_to_speech(units, max_word_duration_ms=1200)
    assert changed is True
    # Leading stretched word "Now" clamped near its end
    assert clamped[0].start_ms > 1500
    assert clamped[0].end_ms == 2500
    # Trailing stretched word "compute." clamped near its start
    assert clamped[2].start_ms == 2800
    assert clamped[2].end_ms < 4000


def test_normalize_asr_timestamps_records_clamped_flag() -> None:
    raw = {
        "words": [
            {"word": "First", "start": 0.0, "end": 2.4},
            {"word": "second", "start": 2.5, "end": 2.9},
        ]
    }
    normalized = normalize_asr_timestamps(
        raw,
        chunk_start_ms=1000,
        require_timestamps=True,
        allow_chunk_text_fallback=False,
        clamp_long_words=True,
    )
    assert "word_timestamp_clamped" in normalized.risk_flags
    assert normalized.units[0].end_ms - normalized.units[0].start_ms <= 1200

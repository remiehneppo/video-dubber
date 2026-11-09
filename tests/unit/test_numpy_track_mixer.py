from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

from dubber.core.paths import WorkspacePaths
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.tts.audio_quality import analyze_tts_wav, compact_internal_pauses_to_fit
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.track_mixer import assemble_commentary_track, assemble_commentary_track_numpy


def _write_speech_with_internal_pause(path: Path, sample_rate: int = 16000) -> None:
    frames: list[int] = []
    # 400ms speech + 400ms silence + 400ms speech = 1200ms total
    for duration_ms, amp in ((400, 6000), (400, 0), (400, 6000)):
        count = int(sample_rate * duration_ms / 1000)
        for i in range(count):
            val = int(amp * math.sin(2.0 * math.pi * 300.0 * i / sample_rate))
            frames.append(val)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(frames)}h", *frames))


def test_compact_internal_pauses_to_fit_reduces_duration_without_speedup(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech_pause.wav"
    _write_speech_with_internal_pause(wav_path)
    before = analyze_tts_wav(wav_path)
    assert before.duration_ms == 1200

    changed = compact_internal_pauses_to_fit(wav_path, target_duration_ms=950, min_pause_ms=160, keep_pause_ms=100)
    assert changed is True
    after = analyze_tts_wav(wav_path)
    assert 880 <= after.duration_ms <= 980


def test_assemble_commentary_track_numpy_mixes_and_normalizes_fast(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_np")
    c1 = paths.tts_dir / "c1.wav"
    c2 = paths.tts_dir / "c2.wav"
    synthesize_tone_wav(c1, 200)
    synthesize_tone_wav(c2, 300)

    out = paths.tts_dir / "mix_np.wav"
    assemble_commentary_track(
        paths=paths,
        ffmpeg=FFmpegAdapter(),
        tts_segments=[
            {"segment_id": "c1", "audio_path": "tts/c1.wav", "target_start_ms": 0},
            {"segment_id": "c2", "audio_path": "tts/c2.wav", "target_start_ms": 500},
        ],
        output_audio=out,
        engine="numpy",
    )
    assert out.is_file()
    with wave.open(str(out), "rb") as wf:
        assert wf.getframerate() == 44100
        dur_ms = wf.getnframes() * 1000 / wf.getframerate()
        assert 780 <= dur_ms <= 820


def test_assemble_commentary_track_numpy_resamples_22050_to_44100(tmp_path: Path) -> None:
    wav_22k = tmp_path / "cue_22k.wav"
    sr = 22050
    n = sr // 2  # 500ms
    samples = [int(4000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)]
    with wave.open(str(wav_22k), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    out = tmp_path / "out_44k.wav"
    assemble_commentary_track_numpy([(wav_22k, 100)], out, sample_rate=44100)
    with wave.open(str(out), "rb") as wf:
        assert wf.getframerate() == 44100
        dur_ms = wf.getnframes() * 1000 / wf.getframerate()
        assert 590 <= dur_ms <= 610

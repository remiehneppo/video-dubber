from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from dubber.core.paths import WorkspacePaths
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.track_mixer import assemble_commentary_track


def test_assemble_commentary_track_delays_and_mixes_segments(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_test")
    ffmpeg = FFmpegAdapter()
    first = paths.tts_dir / "seg_000001.wav"
    second = paths.tts_dir / "seg_000002.wav"
    synthesize_tone_wav(first, 120)
    synthesize_tone_wav(second, 180)

    output = paths.tts_dir / "mix.wav"
    assemble_commentary_track(
        paths=paths,
        ffmpeg=ffmpeg,
        tts_segments=[
            {"segment_id": "seg_000001", "audio_path": "tts/seg_000001.wav", "target_start_ms": 0},
            {"segment_id": "seg_000002", "audio_path": "tts/seg_000002.wav", "target_start_ms": 300},
        ],
        output_audio=output,
    )

    assert output.exists()
    with wave.open(str(output), "rb") as wav:
        assert wav.getframerate() == 44100
        duration_sec = wav.getnframes() / wav.getframerate()
    assert 0.45 <= duration_sec <= 0.55


def test_assemble_commentary_track_fits_overlap_within_max_speedup(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_test")
    ffmpeg = FFmpegAdapter()
    first = paths.tts_dir / "seg_000001.wav"
    second = paths.tts_dir / "seg_000002.wav"
    synthesize_tone_wav(first, 120)
    synthesize_tone_wav(second, 120)

    output = paths.tts_dir / "mix.wav"
    assemble_commentary_track(
        paths=paths,
        ffmpeg=ffmpeg,
        tts_segments=[
            {"segment_id": "seg_000001", "audio_path": "tts/seg_000001.wav", "target_start_ms": 0},
            {"segment_id": "seg_000002", "audio_path": "tts/seg_000002.wav", "target_start_ms": 100},
        ],
        output_audio=output,
        max_speedup_ratio=1.3,
    )

    assert (paths.tts_dir / "seg_000001.fit.wav").exists()
    with wave.open(str(output), "rb") as wav:
        duration_sec = wav.getnframes() / wav.getframerate()
    assert 0.20 <= duration_sec <= 0.25


def test_assemble_commentary_track_rejects_overlap_above_max_speedup(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_test")
    ffmpeg = FFmpegAdapter()
    first = paths.tts_dir / "seg_000001.wav"
    second = paths.tts_dir / "seg_000002.wav"
    synthesize_tone_wav(first, 120)
    synthesize_tone_wav(second, 120)

    output = paths.tts_dir / "mix.wav"
    with pytest.raises(ValueError, match="seg_000001.*tts_segment_exceeds_max_speedup"):
        assemble_commentary_track(
            paths=paths,
            ffmpeg=ffmpeg,
            tts_segments=[
                {"segment_id": "seg_000001", "audio_path": "tts/seg_000001.wav", "target_start_ms": 0},
                {"segment_id": "seg_000002", "audio_path": "tts/seg_000002.wav", "target_start_ms": 50},
            ],
            output_audio=output,
            max_speedup_ratio=1.3,
        )

    assert not output.exists()


@pytest.mark.parametrize("duration_ms", [50, 110])
@pytest.mark.parametrize("sample_rate", [22050, 44100])
def test_large_assembly_preserves_gaps_overlaps_and_sample_rate(
    tmp_path: Path, duration_ms: int, sample_rate: int
) -> None:
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", 1000) * round(duration_ms * sample_rate / 1000))
    output = tmp_path / "mix.wav"
    FFmpegAdapter().assemble_commentary_track(
        [(source, index * 100) for index in reversed(range(35))], output
    )
    with wave.open(str(output), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 44100)
        assert abs(wav.getnframes() - round((3400 + duration_ms) * 44.1)) <= 2
        for time_ms, expected in [
            (20, 1000), (75, 0 if duration_ms == 50 else 1000),
            (105, 1000 if duration_ms == 50 else 2000),
            (3205, 1000 if duration_ms == 50 else 2000),
        ]:
            wav.setpos(round(time_ms * 44.1))
            assert abs(struct.unpack("<h", wav.readframes(1))[0] - expected) <= 2


def test_normalization_failure_is_not_cached(tmp_path: Path, monkeypatch) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_test")
    source = paths.tts_dir / "cue.wav"
    synthesize_tone_wav(source, 100)
    adapter = FFmpegAdapter()
    normalize = adapter.normalize_loudness

    def interrupted_normalization(input_audio: Path, output_audio: Path) -> None:
        output_audio.write_bytes(b"partial wav")
        raise RuntimeError("interrupted normalization")

    monkeypatch.setattr(adapter, "normalize_loudness", interrupted_normalization)
    segments = [{"segment_id": "cue", "audio_path": "tts/cue.wav", "target_start_ms": 0}]
    output = paths.tts_dir / "mix.wav"
    with pytest.raises(RuntimeError, match="interrupted normalization"):
        assemble_commentary_track(paths=paths, ffmpeg=adapter, tts_segments=segments, output_audio=output)
    assert not (paths.tts_dir / "cue.loudnorm.wav").exists()
    monkeypatch.setattr(adapter, "normalize_loudness", normalize)
    assemble_commentary_track(paths=paths, ffmpeg=adapter, tts_segments=segments, output_audio=output)
    with wave.open(str(output), "rb") as wav:
        assert wav.getnframes() == 4410
        assert any(wav.readframes(wav.getnframes()))

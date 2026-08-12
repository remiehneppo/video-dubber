from __future__ import annotations

import math
import wave
from pathlib import Path

import pytest

from dubber.audio.silero_vad import (
    _read_mono_16k_float32,
    _run_model,
    ensure_silero_model,
    post_process_speech_intervals,
)
from dubber.audio.vad import VadConfig, detect_segments


def test_detect_segments_finds_two_speech_islands(tmp_path: Path) -> None:
    wav_path = tmp_path / "two_islands.wav"
    _write_wav(
        wav_path,
        [
            ("silence", 200),
            ("tone", 500),
            ("silence", 700),
            ("tone", 600),
            ("silence", 200),
        ],
    )

    segments = detect_segments(
        wav_path,
        VadConfig(
            frame_ms=50,
            threshold_ratio=0.2,
            min_speech_duration_ms=200,
            target_min_chunk_ms=0,
            preferred_max_chunk_ms=2000,
            hard_max_chunk_ms=2000,
            silence_merge_threshold_ms=200,
        ),
    )

    assert [segment.segment_id for segment in segments] == ["seg_000001", "seg_000002"]
    assert segments[0].start_ms == 200
    assert segments[0].end_ms == 700
    assert segments[1].start_ms == 1400
    assert segments[1].end_ms == 2000
    assert all(segment.split_reason == "vad_energy" for segment in segments)


def test_detect_segments_merges_short_silence_gap(tmp_path: Path) -> None:
    wav_path = tmp_path / "merged.wav"
    _write_wav(
        wav_path,
        [
            ("tone", 300),
            ("silence", 100),
            ("tone", 300),
        ],
    )

    segments = detect_segments(
        wav_path,
        VadConfig(
            frame_ms=50,
            threshold_ratio=0.2,
            min_speech_duration_ms=100,
            target_min_chunk_ms=0,
            preferred_max_chunk_ms=2000,
            hard_max_chunk_ms=2000,
            silence_merge_threshold_ms=150,
        ),
    )

    assert len(segments) == 1
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 700


def test_detect_segments_applies_context_padding_and_merges_segments(tmp_path: Path) -> None:
    wav_path = tmp_path / "padded.wav"
    _write_wav(
        wav_path,
        [
            ("tone", 200),
            ("silence", 200),
            ("tone", 200),
        ],
    )

    segments = detect_segments(
        wav_path,
        VadConfig(
            frame_ms=50,
            threshold_ratio=0.2,
            min_speech_duration_ms=100,
            target_min_chunk_ms=0,
            preferred_max_chunk_ms=2000,
            hard_max_chunk_ms=2000,
            silence_merge_threshold_ms=100,
            context_padding_ms=150,
        ),
    )

    assert len(segments) == 1
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 600


def test_detect_segments_splits_long_interval(tmp_path: Path) -> None:
    wav_path = tmp_path / "long.wav"
    _write_wav(wav_path, [("tone", 1200)])

    segments = detect_segments(
        wav_path,
        VadConfig(
            frame_ms=100,
            threshold_ratio=0.2,
            min_speech_duration_ms=100,
            target_min_chunk_ms=400,
            preferred_max_chunk_ms=500,
            hard_max_chunk_ms=500,
            silence_merge_threshold_ms=100,
            soft_split_allowed=True,
        ),
    )

    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [
        (0, 500),
        (500, 1000),
        (1000, 1200),
    ]
    assert segments[0].split_reason == "vad_hard_split"


def test_detect_segments_falls_back_to_full_audio_when_no_speech(tmp_path: Path) -> None:
    wav_path = tmp_path / "silence.wav"
    _write_wav(wav_path, [("silence", 600)])

    segments = detect_segments(wav_path, VadConfig(frame_ms=100, threshold_ratio=0.2))

    assert len(segments) == 1
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 600
    assert segments[0].risk_flags == ["no_speech_detected"]


def test_asr_context_chunks_merge_until_target_minimum(tmp_path: Path) -> None:
    wav_path = tmp_path / "target_min_chunks.wav"
    _write_wav(
        wav_path,
        [
            ("tone", 1000),
            ("silence", 3000),
            ("tone", 1000),
            ("silence", 3000),
            ("tone", 1000),
        ],
    )

    segments = detect_segments(
        wav_path,
        VadConfig(
            mode="asr_context_chunks",
            frame_ms=100,
            threshold_ratio=0.2,
            min_speech_duration_ms=500,
            target_min_chunk_ms=5000,
            preferred_max_chunk_ms=9000,
            hard_max_chunk_ms=12000,
            silence_merge_threshold_ms=500,
            context_padding_ms=0,
        ),
    )

    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [(0, 5000), (8000, 9000)]
    assert segments[0].split_reason == "vad_context_merge"


def test_asr_context_chunks_split_at_silence_before_hard_max(tmp_path: Path) -> None:
    wav_path = tmp_path / "silence_split.wav"
    _write_wav(
        wav_path,
        [
            ("tone", 4000),
            ("silence", 1000),
            ("tone", 4000),
            ("silence", 1000),
            ("tone", 4000),
        ],
    )

    segments = detect_segments(
        wav_path,
        VadConfig(
            mode="asr_context_chunks",
            frame_ms=100,
            threshold_ratio=0.2,
            min_speech_duration_ms=500,
            target_min_chunk_ms=4000,
            preferred_max_chunk_ms=7000,
            hard_max_chunk_ms=9500,
            silence_merge_threshold_ms=5000,
            context_padding_ms=0,
        ),
    )

    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [(0, 5000), (5000, 10000), (10000, 14000)]
    assert segments[0].split_reason == "vad_silence_split"
    assert "hard_split" not in segments[0].risk_flags


def test_silero_run_model_includes_context_buffer() -> None:
    np = pytest.importorskip("numpy")

    class Input:
        def __init__(self, name: str, shape: list[object]) -> None:
            self.name = name
            self.shape = shape

    class FakeSession:
        def __init__(self) -> None:
            self.input_shapes: list[tuple[int, ...]] = []

        def get_inputs(self) -> list[Input]:
            return [Input("input", [None, None]), Input("state", [2, None, 128]), Input("sr", [])]

        def run(self, output_names, inputs):
            self.input_shapes.append(inputs["input"].shape)
            return [inputs["input"][:, -1:].mean(axis=1, keepdims=True), inputs["state"]]

    fake_session = FakeSession()
    _run_model(fake_session, np.arange(1024, dtype=np.float32), np)

    assert fake_session.input_shapes == [(1, 576), (1, 576)]


def test_silero_audio_reader_streams_wav_in_bounded_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    wav_path = tmp_path / "streamed.wav"
    _write_wav(wav_path, [("tone", 2000)], sample_rate=44_100)
    with wave.open(str(wav_path), "rb") as wav:
        source = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    positions = np.arange(32_000, dtype=np.float64) * 44_100 / 16_000
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, len(source) - 1)
    fractions = (positions - left).astype(np.float32)
    expected = source[left] * (1.0 - fractions) + source[right] * fractions
    read_sizes: list[int] = []
    original_readframes = wave.Wave_read.readframes

    def tracked_readframes(reader: wave.Wave_read, frame_count: int) -> bytes:
        read_sizes.append(frame_count)
        return original_readframes(reader, frame_count)

    monkeypatch.setattr(wave.Wave_read, "readframes", tracked_readframes)

    chunks, duration_ms = _read_mono_16k_float32(wav_path, np)
    samples = np.concatenate(list(chunks))

    assert duration_ms == 2000
    assert len(samples) == 32_000
    np.testing.assert_allclose(samples, expected, rtol=0, atol=1e-7)
    assert read_sizes
    assert max(read_sizes) <= 65_536


def test_silero_model_downloads_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "models" / "silero_vad.onnx"
    requested = {}

    def fake_urlretrieve(url: str, filename: str) -> tuple[str, object]:
        requested["url"] = url
        Path(filename).write_bytes(b"onnx")
        return filename, None

    monkeypatch.setattr("dubber.audio.silero_vad.urlretrieve", fake_urlretrieve)

    ensure_silero_model(
        model_path,
        model_url="https://example.test/silero_vad.onnx",
        auto_download=True,
    )

    assert requested["url"] == "https://example.test/silero_vad.onnx"
    assert model_path.read_bytes() == b"onnx"


def test_silero_model_missing_without_auto_download_fails(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="silero_vad_unavailable"):
        ensure_silero_model(
            tmp_path / "missing.onnx",
            model_url="https://example.test/silero_vad.onnx",
            auto_download=False,
        )


def test_silero_vad_requires_available_runtime_or_model(tmp_path: Path) -> None:
    wav_path = tmp_path / "audio.wav"
    _write_wav(wav_path, [("tone", 300)])

    with pytest.raises(RuntimeError, match="silero_vad_unavailable"):
        detect_segments(
            wav_path,
            VadConfig(
                mode="silero_vad",
                silero_model_path=tmp_path / "missing.onnx",
                silero_auto_download=False,
            ),
        )


def test_silero_post_processing_never_emits_segment_over_hard_max() -> None:
    segments = post_process_speech_intervals(
        [(100, 240), (500, 1200), (1350, 5200)],
        audio_duration_ms=6000,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_padding_ms=200,
        target_min_chunk_ms=0,
        preferred_max_chunk_ms=2000,
        hard_max_chunk_ms=2000,
        merge_gap_ms=300,
    )

    assert max(segment.end_ms - segment.start_ms for segment in segments) <= 2000
    assert all("segment_over_hard_max" not in segment.risk_flags for segment in segments)


def test_silero_post_processing_merges_short_padded_islands_for_asr_context() -> None:
    segments = post_process_speech_intervals(
        [(1000, 2200), (3600, 4700), (8000, 9300)],
        audio_duration_ms=12000,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_padding_ms=300,
        target_min_chunk_ms=5000,
        preferred_max_chunk_ms=7000,
        hard_max_chunk_ms=7000,
        merge_gap_ms=300,
    )

    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [(700, 5000), (7700, 9600)]


def test_silero_forces_hard_split_when_continuous_speech_has_no_safe_pause() -> None:
    segments = post_process_speech_intervals(
        [(0, 10_000)],
        audio_duration_ms=10_000,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_padding_ms=0,
        target_min_chunk_ms=2_000,
        preferred_max_chunk_ms=3_000,
        hard_max_chunk_ms=5_000,
        merge_gap_ms=300,
    )

    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [
        (0, 5_000),
        (5_000, 10_000),
    ]
    assert segments[0].split_reason == "vad_silero_hard_split"
    assert segments[0].risk_flags == ["hard_split"]
    assert segments[1].risk_flags == []


def _write_wav(path: Path, chunks: list[tuple[str, int]], sample_rate: int = 1000) -> None:
    frames = bytearray()
    for kind, duration_ms in chunks:
        sample_count = int(sample_rate * duration_ms / 1000)
        for index in range(sample_count):
            if kind == "tone":
                value = int(10000 * math.sin(2 * math.pi * 10 * index / sample_rate))
            else:
                value = 0
            frames.extend(value.to_bytes(2, "little", signed=True))

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))

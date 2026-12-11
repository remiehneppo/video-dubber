from __future__ import annotations

import atexit
import math
import os
from pathlib import Path
import struct
import subprocess
import threading
import time
import tracemalloc
import types
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from dubber.audio.silero_vad import detect_silero_segments
from dubber.audio.vad import VadConfig
from dubber.core import job_index
from dubber.core.io import write_json_atomic
from dubber.core.job_metadata import normalize_search_text
from dubber.core.memory import reclaim_memory
from dubber.core.models import DubberConfig, JobState, SubtitleConfig
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.stages import _render_mixing
from dubber.providers import llama_cpp_server
from dubber.providers.factory import ProviderBundle
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.providers.llama_cpp_server import LlamaCppServerLLMProvider, LlamaCppServerManager
from dubber.tts.aligner import apply_time_stretch
from dubber.tts.audio_quality import (
    analyze_tts_wav,
    compact_excessive_internal_silence,
    compact_internal_pauses_to_fit,
    trim_edge_silence,
)
from dubber.tts.track_mixer import assemble_commentary_track_numpy
from web.app import WebRuntimeGovernor, _cleanup_stale_uploads, _run_governed, create_app


def _write_pcm16_wav(path: Path, samples: list[int] | bytes, *, sample_rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(samples, bytes):
        raw = samples
    else:
        raw = struct.pack(f"<{len(samples)}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def test_reclaim_memory_is_safe() -> None:
    result = reclaim_memory()
    assert isinstance(result, bool)


def test_audio_quality_vectorized_parity_and_bounded_memory(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sr = 44100
    parts = [
        np.zeros(int(sr * 1.5), dtype="<i2"),
        (np.sin(2 * np.pi * 440 * np.linspace(0, 3.0, sr * 3, endpoint=False)) * 12000).astype("<i2"),
        np.zeros(int(sr * 3.0), dtype="<i2"),
        (np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr * 1, endpoint=False)) * 12000).astype("<i2"),
        np.zeros(int(sr * 1.5), dtype="<i2"),
    ]
    wav_path = tmp_path / "clip_10s.wav"
    _write_pcm16_wav(wav_path, np.concatenate(parts).tobytes(), sample_rate=sr)

    tracemalloc.start()
    try:
        report = analyze_tts_wav(wav_path)
        assert report.duration_ms == 10_000
        assert report.leading_silence_ms == 1500
        assert report.trailing_silence_ms == 1500
        assert report.max_internal_silence_ms == 3000
        assert set(report.warnings) == {
            "tts_audio_leading_silence",
            "tts_audio_trailing_silence",
            "tts_audio_internal_silence",
        }
        assert trim_edge_silence(wav_path) is True
        assert compact_excessive_internal_silence(wav_path) is True
        assert compact_internal_pauses_to_fit(wav_path, target_duration_ms=4200) is True
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 10 * 1024 * 1024


def test_streaming_track_mixer_bounded_memory_and_soft_limiting(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sr = 44100
    t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
    pcm = (np.sin(2 * np.pi * 440 * t) * 20000).astype("<i2")
    seg_wav = tmp_path / "seg.wav"
    _write_pcm16_wav(seg_wav, pcm.tobytes(), sample_rate=sr)

    # 5-minute track (30 segments spaced by 10s) plus an overlapping pair at t=0 for soft limiting
    segments = [(seg_wav, 0), (seg_wav, 0)] + [(seg_wav, i * 10_000) for i in range(1, 30)]
    out_wav = tmp_path / "mix_5m.wav"

    tracemalloc.start()
    try:
        assemble_commentary_track_numpy(segments, out_wav, sample_rate=sr)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 30 * 1024 * 1024
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == sr
        dur_ms = wf.getnframes() * 1000 / wf.getframerate()
        assert 293_900 <= dur_ms <= 294_100


def test_silero_vad_configures_bounded_onnx_session_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")
    wav_path = tmp_path / "vad.wav"
    samples = [int(5000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(1600)]
    _write_pcm16_wav(wav_path, samples, sample_rate=16000)
    model_path = tmp_path / "silero.onnx"
    model_path.write_bytes(b"fake-onnx")

    captured: dict[str, object] = {}

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads = 0
            self.inter_op_num_threads = 0
            self.execution_mode = None
            self.enable_cpu_mem_arena = True
            self.enable_mem_pattern = True

    class FakeInput:
        def __init__(self, name: str, shape: list[object]) -> None:
            self.name = name
            self.shape = shape

    class FakeSession:
        def __init__(self, path: str, *, sess_options=None, providers=None) -> None:
            captured["sess_options"] = sess_options
            captured["providers"] = providers

        def get_inputs(self):
            return [FakeInput("input", [1, None]), FakeInput("state", [2, 1, 128]), FakeInput("sr", [])]

        def run(self, _out, inputs):
            return [np.array([[0.9]], dtype=np.float32), inputs["state"]]

    fake_ort = types.SimpleNamespace(
        SessionOptions=FakeSessionOptions,
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL="ORT_SEQUENTIAL"),
        InferenceSession=FakeSession,
    )
    monkeypatch.setitem(__import__("sys").modules, "onnxruntime", fake_ort)

    segments = detect_silero_segments(
        wav_path,
        VadConfig(mode="silero_vad", silero_model_path=model_path, silero_auto_download=False),
    )
    assert segments
    opts = captured["sess_options"]
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False


def test_llama_cpp_manager_unregisters_atexit_and_provider_bundle_releases_unused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr("dubber.providers.llama_cpp_server.resolve_llama_server_binary", lambda *_: "/usr/bin/llama-server")
    monkeypatch.setattr("dubber.providers.llama_cpp_server._find_free_port", lambda *_: 45124)

    class FakeProc:
        def __init__(self) -> None:
            self.closed = False

        def poll(self):
            return 0 if self.closed else None

        def terminate(self) -> None:
            self.closed = True

        def wait(self, timeout: int | None = None) -> int:
            self.closed = True
            return 0

        def kill(self) -> None:
            self.closed = True

    class FakeClient:
        def __init__(self, **_kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            pass

        def get(self, _url: str) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr("dubber.providers.llama_cpp_server.subprocess.Popen", lambda *_a, **_kw: FakeProc())
    monkeypatch.setattr("dubber.providers.llama_cpp_server.httpx.Client", FakeClient)

    before_callbacks = atexit._ncallbacks()
    manager1 = LlamaCppServerManager(gguf_path=gguf)
    manager1.ensure_started()
    assert len(llama_cpp_server._ACTIVE_MANAGERS) == 1
    after_first_callbacks = atexit._ncallbacks()
    assert after_first_callbacks <= before_callbacks + 1
    manager1.close()
    assert len(llama_cpp_server._ACTIVE_MANAGERS) == 0

    manager2 = LlamaCppServerManager(gguf_path=gguf)
    manager2.ensure_started()
    assert atexit._ncallbacks() == after_first_callbacks
    manager2.close()
    assert len(llama_cpp_server._ACTIVE_MANAGERS) == 0

    # ProviderBundle.release_resources_not_used_by closes translation-only manager while preserving kept ones
    closed_names: list[str] = []

    class FakeResource:
        def __init__(self, name: str) -> None:
            self.name = name
            self.closed = False

        def close(self) -> None:
            if not self.closed:
                self.closed = True
                closed_names.append(self.name)

    tr_mgr = FakeResource("translation_mgr")
    shared_mgr = FakeResource("shared_mgr")
    tr_provider = LlamaCppServerLLMProvider(model="tr", manager=tr_mgr)  # type: ignore[arg-type]
    gate_provider = LlamaCppServerLLMProvider(model="gate", manager=shared_mgr)  # type: ignore[arg-type]
    bundle = ProviderBundle(
        asr=object(),
        llm=object(),
        tts=object(),
        role_llms={"translation": tr_provider, "tts_semantic_gate": gate_provider},
        _managed_resources=(tr_mgr, shared_mgr),
    )
    bundle.release_resources_not_used_by({"tts_rephrase", "tts_semantic_gate"})
    assert closed_names == ["translation_mgr"]
    bundle.close()
    assert closed_names == ["translation_mgr", "shared_mgr"]


def test_job_index_cache_eviction_heuristic_summary_and_normalize_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [
        "Giải tích & Đại số tuyến tính — Đạo hàm",
        "Định lý Stokes trong R^3",
        "Gradient Descent & Backpropagation (Lecture 01)",
        "   multiple   spaces\tand\nnewlines!  ",
    ]
    for sample in samples:
        assert normalize_search_text(sample)

    ws = tmp_path / "workspace"
    job_index.clear_search_caches()
    monkeypatch.setattr(job_index, "_MAX_CACHE_ENTRIES", 4)
    monkeypatch.setattr(job_index, "_MAX_CACHE_BYTES", 50_000)

    job_dirs: list[Path] = []
    for i in range(6):
        jdir = ws / f"job_{i}"
        (jdir / "artifacts").mkdir(parents=True)
        write_json_atomic(
            jdir / "job_state.json",
            JobState.create(jdir.name, Path("input/v.mp4"), video_title=f"Video {i}").to_dict(),
        )
        write_json_atomic(
            jdir / "artifacts" / "dubbing_cues.v3.json",
            {
                "schema_version": "3.0",
                "cues": [
                    {
                        "cue_id": f"cue_{k}",
                        "start_ms": k * 1000,
                        "end_ms": (k + 1) * 1000,
                        "source_text": f"Segment {k} text " + ("x" * 200),
                        "display_text": f"Đoạn {k} " + ("y" * 200),
                    }
                    for k in range(30)
                ],
            },
        )
        job_dirs.append(jdir)

    # load_job_heuristic_summary must NOT populate _INDEX_CACHE
    summary, _ = job_index.load_job_heuristic_summary(job_dirs[0])
    assert summary and "Đoạn 0" in summary
    assert len(job_index._INDEX_CACHE) == 0

    for jdir in job_dirs:
        job_index.load_or_refresh_search_index(jdir, write_disk=False)

    assert len(job_index._INDEX_CACHE) <= 4
    assert job_index._INDEX_CACHE_BYTES <= 50_000


def test_web_jobs_listing_leaves_index_cache_empty_and_governor_bounds_parallelism(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    jdir = ws / "job_list_1"
    (jdir / "artifacts").mkdir(parents=True)
    write_json_atomic(jdir / "job_state.json", JobState.create("job_list_1", Path("input/v.mp4")).to_dict())
    write_json_atomic(
        jdir / "artifacts" / "dubbing_cues.v3.json",
        {"schema_version": "3.0", "cues": [{"cue_id": "c1", "start_ms": 0, "end_ms": 1000, "source_text": "Hello", "display_text": "Xin chào"}]},
    )

    job_index.clear_search_caches()
    client = TestClient(create_app(ws, auto_hydrate=False))
    resp = client.get("/api/jobs")
    assert resp.status_code == 200
    assert len(job_index._INDEX_CACHE) == 0

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("runtime:\n  max_parallel_jobs: 1\n", encoding="utf-8")
    governor = WebRuntimeGovernor(cfg)
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    def task() -> None:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.03)
        with lock:
            in_flight -= 1

    threads = [threading.Thread(target=_run_governed, args=(governor, task)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1


def test_studio_peaks_reads_real_wav_amplitudes(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    paths = WorkspacePaths.create(ws, "job_peaks")
    write_json_atomic(paths.job_state_file, JobState.create("job_peaks", Path("input/v.mp4")).to_dict())
    write_json_atomic(
        paths.artifact_path("dubbing_cues.v3.json"),
        {"schema_version": "3.0", "cues": [{"cue_id": "c1", "start_ms": 0, "end_ms": 2000, "source_text": "Hi", "display_text": "Chào"}]},
    )
    sr = 16000
    # First 1s loud (~16384 = 0.5 peak), second 1s silent (0.0 peak)
    loud = [int(16384 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(sr)]
    silent = [0] * sr
    _write_pcm16_wav(paths.audio_dir / "original.wav", loud + silent, sample_rate=sr)

    client = TestClient(create_app(ws, auto_hydrate=False))
    resp = client.get("/api/jobs/job_peaks/editor/peaks?buckets=100")
    assert resp.status_code == 200
    peaks = resp.json()["peaks"]
    assert len(peaks) == 100
    assert max(peaks[:45]) >= 0.45
    assert max(peaks[55:]) == 0.0


def test_streaming_track_mixer_continuity_across_chunk_and_empty_tail(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    sr = 16000
    chunk_samples = sr * 10
    # 11s continuous signal: loud spike near t=1s (>0.891) in chunk 0, steady 0.4 amplitude crossing 10s boundary
    total = sr * 11
    t = np.linspace(0, 11.0, total, endpoint=False, dtype=np.float32)
    wave_samples = 0.4 * np.sin(2 * np.pi * 220 * t)
    wave_samples[sr : sr + 2000] = 0.95 * np.sin(2 * np.pi * 220 * t[sr : sr + 2000])
    pcm = (wave_samples * 32767.0).astype("<i2")

    long_wav = tmp_path / "long.wav"
    _write_pcm16_wav(long_wav, pcm.tobytes(), sample_rate=sr)
    out_wav = tmp_path / "continuous.wav"
    assemble_commentary_track_numpy([(long_wav, 0)], out_wav, sample_rate=sr, normalize_rms=False, fade_ms=0)
    with wave.open(str(out_wav), "rb") as wf:
        decoded = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32767.0
    # Continuity across the 10s chunk boundary: step matches adjacent sample slope, no gain jump
    step_at_boundary = abs(float(decoded[chunk_samples] - decoded[chunk_samples - 1]))
    step_before = abs(float(decoded[chunk_samples - 1] - decoded[chunk_samples - 2]))
    assert abs(step_at_boundary - step_before) < 0.01

    # Empty trailing segment must NOT produce up to 10s of trailing silence
    short_wav = tmp_path / "short_1s.wav"
    empty_wav = tmp_path / "empty.wav"
    _write_pcm16_wav(short_wav, pcm[:sr].tobytes(), sample_rate=sr)
    _write_pcm16_wav(empty_wav, b"", sample_rate=sr)
    tail_out = tmp_path / "tail.wav"
    assemble_commentary_track_numpy([(short_wav, 0), (empty_wav, 15_000)], tail_out, sample_rate=sr, normalize_rms=False)
    with wave.open(str(tail_out), "rb") as wf:
        dur_ms = wf.getnframes() * 1000 / wf.getframerate()
    assert 950 <= dur_ms <= 1050


def test_ffmpeg_thread_flags_cap_decoders_filters_and_encoders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(list(cmd))
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"out")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("VIDEO_DUBBER_FFMPEG_THREADS", "2")
    monkeypatch.setattr("dubber.providers.ffmpeg.subprocess.run", fake_run)
    monkeypatch.setattr("dubber.tts.aligner.subprocess.run", fake_run)

    adapter = FFmpegAdapter()
    adapter.burn_in_subtitles(tmp_path / "in.mp4", tmp_path / "sub.ass", tmp_path / "out.mp4")
    adapter.mix_commentary_audio(tmp_path / "orig.wav", tmp_path / "tts.wav", tmp_path / "mix.wav")
    apply_time_stretch(tmp_path / "in.wav", tmp_path / "stretched.wav", 1.2, prefer_rubberband=False)

    burn_cmd, mix_cmd, stretch_cmd = calls
    assert "-filter_threads" in burn_cmd and burn_cmd[burn_cmd.index("-filter_threads") + 1] == "2"
    crf_idx = burn_cmd.index("-crf")
    assert "-threads" in burn_cmd[crf_idx:]

    assert "-filter_complex_threads" in mix_cmd
    i_indices = [idx for idx, tok in enumerate(mix_cmd) if tok == "-i"]
    assert len(i_indices) == 2
    for idx in i_indices:
        assert mix_cmd[idx - 2 : idx] == ["-threads", "2"]
    assert mix_cmd[-3:-1] == ["-threads", "2"]

    assert "-filter_threads" in stretch_cmd and stretch_cmd[stretch_cmd.index("-filter_threads") + 1] == "1"
    assert stretch_cmd[-3:-1] == ["-threads", "1"]


def test_governor_non_blocking_executor_and_stale_upload_cleanup(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("runtime:\n  max_parallel_jobs: 1\n", encoding="utf-8")
    governor = WebRuntimeGovernor(cfg, inline=False)
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    def slow_task() -> None:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(0.04)
        with lock:
            in_flight -= 1

    t0 = time.monotonic()
    futures = [governor.submit(slow_task) for _ in range(4)]
    submit_elapsed = time.monotonic() - t0
    assert submit_elapsed < 0.04
    for fut in futures:
        fut.result(timeout=5)
    governor.shutdown(wait=True)
    assert peak == 1

    ws = tmp_path / "ws"
    uploads = ws / "_uploads"
    uploads.mkdir(parents=True)
    stale_part = uploads / "stale.part"
    stale_orphan = uploads / "job_1_video.mp4"
    fresh_part = uploads / "fresh.part"
    fresh_upload = uploads / "job_2_video.mp4"
    for p in (stale_part, stale_orphan, fresh_part, fresh_upload):
        p.write_bytes(b"data")
    old_ts = time.time() - 90_000
    os.utime(stale_part, (old_ts, old_ts))
    os.utime(stale_orphan, (old_ts, old_ts))

    assert _cleanup_stale_uploads(ws) == 2
    assert not stale_part.exists()
    assert not stale_orphan.exists()
    assert fresh_part.exists()
    assert fresh_upload.exists()


def test_render_mixing_removes_muxed_video_when_burn_in_fails(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_mux_cleanup")
    write_json_atomic(paths.job_state_file, JobState.create("job_mux_cleanup", Path("input/v.mp4")).to_dict())
    write_json_atomic(paths.artifact_path("spoken_cues.v1.json"), {"cues": []})
    store = CheckpointStore.load(paths.job_state_file)
    copied_input = paths.input_dir / "v.mp4"
    copied_input.write_bytes(b"mp4")
    tts_audio = paths.tts_dir / "mix.wav"
    tts_audio.write_bytes(b"wav")
    mux_path = paths.output_dir / "v_vi.mux.mp4"

    class FailingBurnInFFmpeg:
        def mix_commentary_audio(self, _orig, _tts, out, **_kwargs) -> None:
            out.write_bytes(b"mix")

        def mux_video_audio(self, _vid, _aud, out) -> None:
            out.write_bytes(b"mux")

        def probe(self, _vid):
            return {"streams": [{"codec_type": "video", "width": 1280, "height": 720}]}

        def burn_in_subtitles(self, _vid, _ass, _out) -> None:
            raise RuntimeError("boom during burn_in")

    ctx = types.SimpleNamespace(
        store=store,
        paths=paths,
        ffmpeg=FailingBurnInFFmpeg(),
        config=DubberConfig(subtitles=SubtitleConfig(enabled=True)),
        artifact_json=lambda name: __import__("dubber.core.io", fromlist=["read_json"]).read_json(paths.artifact_path(name)),
    )
    with pytest.raises(RuntimeError, match="boom during burn_in"):
        _render_mixing(ctx, copied_input, tts_audio, 1000)  # type: ignore[arg-type]
    assert not mux_path.exists()

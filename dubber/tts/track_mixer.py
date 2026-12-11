from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import tempfile
from tempfile import TemporaryDirectory
from typing import Any
import wave

from dubber.core.memory import reclaim_memory
from dubber.core.paths import WorkspacePaths
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.tts.aligner import apply_time_stretch

logger = logging.getLogger(__name__)

_SOFT_LIMIT_CEILING = 0.891
_SOFT_LIMIT_KNEE = 0.75
_SOFT_LIMIT_HEADROOM = _SOFT_LIMIT_CEILING - _SOFT_LIMIT_KNEE


def assemble_commentary_track(
    *,
    paths: WorkspacePaths,
    ffmpeg: FFmpegAdapter,
    tts_segments: list[dict[str, Any]],
    output_audio: Path,
    max_speedup_ratio: float = 1.3,
    engine: str = "auto",
) -> None:
    if not tts_segments:
        raise ValueError("tts_segments must not be empty")

    ordered_segments = sorted(
        tts_segments,
        key=lambda segment: (int(segment["target_start_ms"]), str(segment.get("segment_id", segment["audio_path"]))),
    )

    is_unpatched_ffmpeg = (
        getattr(ffmpeg.normalize_loudness, "__func__", None) is FFmpegAdapter.normalize_loudness
        and getattr(ffmpeg.assemble_commentary_track, "__func__", None) is FFmpegAdapter.assemble_commentary_track
    )
    use_numpy = (engine == "numpy") or (engine == "auto" and is_unpatched_ffmpeg)

    inputs: list[tuple[Path, int]] = []
    for index, segment in enumerate(ordered_segments):
        audio_path = paths.resolve_relative(segment["audio_path"])
        start_ms = int(segment["target_start_ms"])
        audio_duration_ms = ffmpeg.duration_ms(audio_path)
        next_start_ms = (
            int(ordered_segments[index + 1]["target_start_ms"]) if index + 1 < len(ordered_segments) else None
        )
        mixed_audio_path = audio_path
        if next_start_ms is not None:
            slot_ms = max(1, next_start_ms - start_ms)
            if audio_duration_ms > slot_ms:
                stretch_ratio = audio_duration_ms / slot_ms
                if stretch_ratio > max_speedup_ratio:
                    raise ValueError(
                        f"{segment['segment_id']}: tts_segment_exceeds_max_speedup "
                        f"audio_duration_ms={audio_duration_ms} slot_ms={slot_ms} "
                        f"ratio={stretch_ratio:.3f} max_speedup_ratio={max_speedup_ratio:.3f} "
                        f"audio_path={audio_path}"
                    )
                mixed_audio_path = paths.tts_dir / f"{segment['segment_id']}.fit.wav"
                apply_time_stretch(audio_path, mixed_audio_path, stretch_ratio)
                logger.warning(
                    "stage tts commentary time_stretched segment=%s audio_duration_ms=%s slot_ms=%s stretch_ratio=%.3f start_ms=%s next_start_ms=%s audio=%s fitted_audio=%s",
                    segment["segment_id"],
                    audio_duration_ms,
                    slot_ms,
                    stretch_ratio,
                    start_ms,
                    next_start_ms,
                    audio_path,
                    mixed_audio_path,
                )
        if use_numpy:
            inputs.append((mixed_audio_path, start_ms))
            continue
        normalized_audio_path = _loudness_normalized_path(mixed_audio_path)
        if (
            not normalized_audio_path.exists()
            or normalized_audio_path.stat().st_size == 0
            or normalized_audio_path.stat().st_mtime < mixed_audio_path.stat().st_mtime
        ):
            with TemporaryDirectory(dir=normalized_audio_path.parent) as directory:
                temporary_audio = Path(directory) / normalized_audio_path.name
                ffmpeg.normalize_loudness(mixed_audio_path, temporary_audio)
                temporary_audio.replace(normalized_audio_path)
        inputs.append((normalized_audio_path, start_ms))
    if use_numpy:
        assemble_commentary_track_numpy(inputs, output_audio)
    else:
        ffmpeg.assemble_commentary_track(inputs, output_audio)


def _prepare_segment_audio(
    wav_path: Path,
    *,
    sample_rate: int,
    normalize_rms: bool,
    target_rms: float,
    max_gain: float,
    fade_ramp: Any,
    np: Any,
) -> Any:
    mono = _read_pcm16_resampled_float32(wav_path, target_sr=sample_rate, np=np)
    if mono.size == 0:
        return mono
    if normalize_rms:
        active = mono[np.abs(mono) > 0.012]
        if active.size > 0:
            rms = float(np.sqrt(np.mean(active * active)))
            gain = min(max_gain, target_rms / max(1e-5, rms))
            mono *= gain
    if fade_ramp is not None and mono.size > 2 * fade_ramp.size:
        fade_samples = fade_ramp.size
        mono[:fade_samples] *= fade_ramp
        mono[-fade_samples:] *= fade_ramp[::-1]
    return mono


def assemble_commentary_track_numpy(
    segments: list[tuple[Path, int]],
    output_audio: Path,
    *,
    sample_rate: int = 44100,
    normalize_rms: bool = True,
    target_rms_dbfs: float = -18.0,
    max_gain_db: float = 12.0,
    fade_ms: int = 8,
) -> None:
    """Streaming chunk-based NumPy DSP track assembler with active-speech RMS normalization and cosine fades."""
    if not segments:
        raise ValueError("segments must not be empty")
    import numpy as np

    ordered = sorted(
        ((max(0, round(int(start_ms) * sample_rate / 1000)), wav_path) for wav_path, start_ms in segments),
        key=lambda item: (item[0], str(item[1])),
    )
    target_rms = float(10.0 ** (target_rms_dbfs / 20.0))
    max_gain = float(10.0 ** (max_gain_db / 20.0))
    fade_samples = max(0, int(sample_rate * fade_ms / 1000))
    fade_ramp = (
        0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
        if fade_samples > 0
        else None
    )

    chunk_samples = max(1, sample_rate * 10)
    chunk_buf = np.empty(chunk_samples, dtype=np.float32)
    zero_pcm = bytes(chunk_samples * 2)

    output_audio.parent.mkdir(parents=True, exist_ok=True)
    active: list[tuple[Any, int, int]] = []
    seg_idx = 0
    chunk_start = 0
    total_written = 0

    with wave.open(str(output_audio), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        def _load_next_segment() -> tuple[int, Any]:
            nonlocal seg_idx
            s0, wav_path = ordered[seg_idx]
            seg_idx += 1
            mono = _prepare_segment_audio(
                wav_path,
                sample_rate=sample_rate,
                normalize_rms=normalize_rms,
                target_rms=target_rms,
                max_gain=max_gain,
                fade_ramp=fade_ramp,
                np=np,
            )
            return s0, mono

        while seg_idx < len(ordered) or active:
            if not active:
                while seg_idx < len(ordered):
                    s0, mono = _load_next_segment()
                    if mono.size > 0:
                        if s0 > chunk_start:
                            gap = s0 - chunk_start
                            while gap > 0:
                                step = min(chunk_samples, gap)
                                wf.writeframes(zero_pcm if step == chunk_samples else zero_pcm[:step * 2])
                                total_written += step
                                gap -= step
                            chunk_start = s0
                        active.append((mono, s0, s0 + mono.size))
                        break
                if not active:
                    break

            chunk_end = chunk_start + chunk_samples
            while seg_idx < len(ordered) and ordered[seg_idx][0] < chunk_end:
                s0, mono = _load_next_segment()
                if mono.size > 0:
                    active.append((mono, s0, s0 + mono.size))

            max_active_end = max(s1 for _, _, s1 in active)
            if max_active_end < chunk_end:
                chunk_end = max_active_end

            cur_len = chunk_end - chunk_start
            if cur_len <= 0:
                break
            buf = chunk_buf[:cur_len]
            buf.fill(0.0)

            next_active: list[tuple[Any, int, int]] = []
            for mono, s0, s1 in active:
                ov_start = max(chunk_start, s0)
                ov_end = min(chunk_end, s1)
                if ov_end > ov_start:
                    buf[ov_start - chunk_start:ov_end - chunk_start] += mono[ov_start - s0:ov_end - s0]
                if s1 > chunk_end:
                    next_active.append((mono, s0, s1))
            active = next_active

            if float(np.max(np.abs(buf))) > _SOFT_LIMIT_KNEE:
                abs_buf = np.abs(buf)
                over = abs_buf > _SOFT_LIMIT_KNEE
                if np.any(over):
                    excess = (abs_buf[over] - _SOFT_LIMIT_KNEE) / _SOFT_LIMIT_HEADROOM
                    np.tanh(excess, out=excess)
                    excess *= _SOFT_LIMIT_HEADROOM
                    excess += _SOFT_LIMIT_KNEE
                    buf[over] = np.copysign(excess, buf[over])

            buf *= 32767.0
            np.rint(buf, out=buf)
            np.clip(buf, -32768.0, 32767.0, out=buf)
            wf.writeframes(buf.astype("<i2").tobytes())

            total_written += cur_len
            chunk_start = chunk_end

        if total_written == 0:
            wf.writeframes(b"\x00\x00")

    if total_written > sample_rate * 60:
        reclaim_memory()


def _read_pcm16_resampled_float32(wav_path: Path, *, target_sr: int, np) -> Any:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes) if sampwidth == 2 and src_sr > 0 and nframes > 0 and src_sr == target_sr else b""
    if sampwidth != 2 or src_sr <= 0 or nframes <= 0:
        return np.empty(0, dtype=np.float32)
    if src_sr != target_sr:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-filter_threads",
                    "1",
                    "-threads",
                    "1",
                    "-y",
                    "-i",
                    str(wav_path),
                    "-ar",
                    str(target_sr),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    "-threads",
                    "1",
                    str(tmp_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with wave.open(str(tmp_path), "rb") as wf_res:
                raw = wf_res.readframes(wf_res.getnframes())
                channels = 1
        finally:
            tmp_path.unlink(missing_ok=True)
    pcm = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return pcm.astype(np.float32) / 32768.0


def _loudness_normalized_path(audio_path: Path) -> Path:
    return audio_path.with_name(f"{audio_path.stem}.loudnorm.wav")

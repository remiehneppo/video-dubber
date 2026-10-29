from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dubber.core.paths import WorkspacePaths
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.tts.aligner import apply_time_stretch

logger = logging.getLogger(__name__)


def assemble_commentary_track(
    *,
    paths: WorkspacePaths,
    ffmpeg: FFmpegAdapter,
    tts_segments: list[dict[str, Any]],
    output_audio: Path,
    max_speedup_ratio: float = 1.3,
) -> None:
    if not tts_segments:
        raise ValueError("tts_segments must not be empty")

    ordered_segments = sorted(
        tts_segments,
        key=lambda segment: (int(segment["target_start_ms"]), str(segment.get("segment_id", segment["audio_path"]))),
    )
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
    ffmpeg.assemble_commentary_track(inputs, output_audio)


def _loudness_normalized_path(audio_path: Path) -> Path:
    return audio_path.with_name(f"{audio_path.stem}.loudnorm.wav")

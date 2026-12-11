from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dubber.mixing.ducking import build_commentary_filter


def ffmpeg_threads(default_cap: int = 4) -> str:
    """Return a bounded FFmpeg thread count string to prevent multi-process CPU/RAM contention."""
    raw = os.environ.get("VIDEO_DUBBER_FFMPEG_THREADS", "").strip()
    if raw:
        try:
            value = int(raw)
            if value >= 1:
                return str(value)
        except ValueError:
            pass
    cpu_count = os.cpu_count() or 2
    return str(max(1, min(default_cap, cpu_count // 2)))


class FFmpegAdapter:
    def probe(self, input_path: Path) -> dict[str, Any]:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(input_path),
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        return json.loads(result.stdout)

    def has_audio_stream(self, input_path: Path) -> bool:
        metadata = self.probe(input_path)
        return any(stream.get("codec_type") == "audio" for stream in metadata.get("streams", []))

    def duration_ms(self, input_path: Path) -> int:
        metadata = self.probe(input_path)
        duration = metadata.get("format", {}).get("duration", "0")
        return max(0, int(float(duration) * 1000))

    def extract_audio(self, input_video: Path, output_wav: Path) -> None:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        threads = ffmpeg_threads()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-filter_threads",
                threads,
                "-threads",
                threads,
                "-y",
                "-i",
                str(input_video),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                "-threads",
                threads,
                str(output_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def extract_audio_segment(self, input_audio: Path, output_wav: Path, *, start_ms: int, duration_ms: int) -> None:
        if start_ms < 0:
            raise ValueError("start_ms must be non-negative")
        if duration_ms <= 0:
            raise ValueError("duration_ms must be positive")
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-filter_threads",
                "1",
                "-threads",
                "1",
                "-y",
                "-ss",
                f"{start_ms / 1000:.3f}",
                "-i",
                str(input_audio),
                "-t",
                f"{duration_ms / 1000:.3f}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-threads",
                "1",
                str(output_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def mix_commentary_audio(
        self,
        original_audio: Path,
        tts_audio: Path,
        output_audio: Path,
        *,
        original_ducking_db: float = -22.0,
        tts_boost_db: float = 8.0,
        final_loudness_normalization: bool = True,
    ) -> None:
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        threads = ffmpeg_threads()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-filter_complex_threads",
                threads,
                "-y",
                "-threads",
                threads,
                "-i",
                str(original_audio),
                "-threads",
                threads,
                "-i",
                str(tts_audio),
                "-filter_complex",
                build_commentary_filter(
                    original_ducking_db=original_ducking_db,
                    tts_boost_db=tts_boost_db,
                    final_loudness_normalization=final_loudness_normalization,
                ),
                "-map",
                "[out]",
                "-c:a",
                "pcm_s16le",
                "-threads",
                threads,
                str(output_audio),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def normalize_loudness(self, input_audio: Path, output_audio: Path) -> None:
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-filter_threads",
                "1",
                "-threads",
                "1",
                "-y",
                "-i",
                str(input_audio),
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ac",
                "1",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                "-threads",
                "1",
                str(output_audio),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def assemble_commentary_track(self, segments: list[tuple[Path, int]], output_audio: Path) -> None:
        if not segments:
            raise ValueError("segments must not be empty")
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        if len(segments) > 32:
            # Rebase bounded groups to avoid opening every cue at once or padding every cue to video time.
            ordered = sorted(segments, key=lambda segment: segment[1])
            with TemporaryDirectory(dir=output_audio.parent) as directory:
                groups: list[tuple[Path, int]] = []
                for offset in range(0, len(ordered), 32):
                    group = ordered[offset:offset + 32]
                    start_ms = group[0][1]
                    group_audio = Path(directory) / f"group_{offset}.wav"
                    self.assemble_commentary_track(
                        [(path, start - start_ms) for path, start in group], group_audio
                    )
                    groups.append((group_audio, start_ms))
                self.assemble_commentary_track(groups, output_audio)
            return
        threads = ffmpeg_threads()
        command: list[str] = ["ffmpeg", "-nostdin", "-filter_complex_threads", threads, "-y"]
        for audio_path, _ in segments:
            command.extend(["-threads", "1", "-i", str(audio_path)])
        filter_parts: list[str] = []
        delayed_labels: list[str] = []
        for index, (_, start_ms) in enumerate(segments):
            label = f"seg{index}"
            filter_parts.append(f"[{index}:a]asetpts=PTS-STARTPTS,adelay={start_ms}|{start_ms}[{label}]")
            delayed_labels.append(f"[{label}]")
        filter_parts.append(
            f"{''.join(delayed_labels)}amix=inputs={len(segments)}:duration=longest:dropout_transition=0:normalize=0[mixed]"
        )
        command.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[mixed]",
                "-ac",
                "1",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                "-threads",
                threads,
                str(output_audio),
            ]
        )
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


    def mux_video_audio(self, input_video: Path, input_audio: Path, output_video: Path) -> None:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        threads = ffmpeg_threads()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-threads",
                threads,
                "-i",
                str(input_video),
                "-threads",
                "1",
                "-i",
                str(input_audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-threads",
                threads,
                "-shortest",
                str(output_video),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def burn_in_subtitles(self, input_video: Path, subtitle_ass: Path, output_video: Path) -> None:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        threads = ffmpeg_threads()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-filter_threads",
                threads,
                "-threads",
                threads,
                "-y",
                "-i",
                str(input_video),
                "-vf",
                f"ass={_escape_filter_path(subtitle_ass)}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-threads",
                threads,
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(output_video),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _escape_filter_path(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(":", "\\:")

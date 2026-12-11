from __future__ import annotations

from functools import lru_cache
import shutil
import subprocess
from pathlib import Path


def build_atempo_chain(ratio: float) -> str:
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    factors: list[float] = []
    remaining = ratio
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={factor:.6f}" for factor in factors)


def build_rubberband_filter(ratio: float) -> str:
    """Build a formant-preserving Rubber Band filter expression for natural Vietnamese speech stretching."""
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    return f"rubberband=tempo={ratio:.6f}:pitch=1.0:formant=preserved:transients=crisp:window=short"


@lru_cache(maxsize=1)
def has_rubberband_filter() -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            check=True,
            text=True,
            capture_output=True,
        )
        return " rubberband " in res.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def apply_time_stretch(
    input_wav: Path,
    output_wav: Path,
    ratio: float,
    *,
    prefer_rubberband: bool = True,
) -> None:
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    if abs(ratio - 1.0) < 0.001:
        shutil.copy2(input_wav, output_wav)
        return

    if prefer_rubberband and 0.25 <= ratio <= 4.0 and has_rubberband_filter():
        result = subprocess.run(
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
                str(input_wav),
                "-filter:a",
                build_rubberband_filter(ratio),
                "-c:a",
                "pcm_s16le",
                "-threads",
                "1",
                str(output_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0 and output_wav.is_file() and output_wav.stat().st_size > 44:
            return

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
            str(input_wav),
            "-filter:a",
            build_atempo_chain(ratio),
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

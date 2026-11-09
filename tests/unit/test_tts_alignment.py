from __future__ import annotations

from pathlib import Path
import wave

from dubber.tts.aligner import (
    apply_time_stretch,
    build_atempo_chain,
    build_rubberband_filter,
    has_rubberband_filter,
)
from dubber.tts.mock import synthesize_tone_wav


def test_build_atempo_chain_keeps_single_supported_ratio() -> None:
    assert build_atempo_chain(1.25) == "atempo=1.250000"


def test_build_atempo_chain_splits_large_speedup_into_supported_filters() -> None:
    assert build_atempo_chain(3.0) == "atempo=2.000000,atempo=1.500000"


def test_build_atempo_chain_splits_large_slowdown_into_supported_filters() -> None:
    assert build_atempo_chain(0.25) == "atempo=0.500000,atempo=0.500000"


def test_build_atempo_chain_rejects_non_positive_ratio() -> None:
    try:
        build_atempo_chain(0)
    except ValueError as exc:
        assert "ratio must be positive" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_build_rubberband_filter_preserves_formant() -> None:
    expr = build_rubberband_filter(1.18)
    assert "rubberband=tempo=1.180000" in expr
    assert "formant=preserved" in expr


def test_apply_time_stretch_with_rubberband_and_fallback(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    out_rb = tmp_path / "out_rb.wav"
    out_atempo = tmp_path / "out_atempo.wav"
    synthesize_tone_wav(src, 240)
    apply_time_stretch(src, out_rb, 1.2, prefer_rubberband=True)
    apply_time_stretch(src, out_atempo, 1.2, prefer_rubberband=False)
    assert has_rubberband_filter() in {True, False}
    for out in (out_rb, out_atempo):
        with wave.open(str(out), "rb") as wf:
            dur_ms = wf.getnframes() * 1000 / wf.getframerate()
            assert 180 <= dur_ms <= 220

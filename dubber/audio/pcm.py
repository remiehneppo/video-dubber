from __future__ import annotations

from array import array
import math
import sys
from typing import Any

try:
    import numpy as _np  # type: ignore[import-not-found]
except ModuleNotFoundError:
    _np = None


def decode_pcm16_le(raw: bytes) -> Any:
    """Decode raw 16-bit little-endian PCM bytes into a NumPy array or stdlib array('h')."""
    if _np is not None:
        return _np.frombuffer(raw, dtype="<i2")
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def pcm_rms(samples: Any) -> float:
    """Compute root-mean-square amplitude for decoded PCM16 samples without unbounded copies."""
    if len(samples) == 0:
        return 0.0
    if _np is not None and isinstance(samples, _np.ndarray):
        float_samples = samples.astype(_np.float64)
        _np.square(float_samples, out=float_samples)
        result = float(_np.sqrt(_np.mean(float_samples)))
        del float_samples
        return result
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))

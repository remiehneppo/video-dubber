from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-zÀ-ỹ0-9]+(?:\.[A-Za-z0-9]+)*", re.UNICODE)
_DIGIT_GROUP_RE = re.compile(r"\d+")
_VIETNAMESE_VOWEL_GROUP_RE = re.compile(
    r"[aăâeêiíoôơuưyàằầèềìòồờùừỳảẳẩẻểỉỏổởủửỷãẵẫẽễĩõỗỡũữỹạặậẹệịọộợụựỵ]+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SyllableBudget:
    available_silence_ms: int
    effective_window_ms: int
    target_syllables: int
    max_syllables: int
    target_sps: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)


def count_vietnamese_syllables(text: str) -> int:
    """Estimate spoken syllable count for Vietnamese dubbing scripts (including numbers & acronyms)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        return 0
    total = 0
    for token in tokens:
        if "." in token:
            parts = [part for part in token.split(".") if part]
            total += sum(_token_syllables(part) for part in parts) + max(0, len(parts) - 1)
        else:
            total += _token_syllables(token)
    return max(1, total)


def _token_syllables(token: str) -> int:
    if not token:
        return 0
    if token.isdigit():
        # Each digit in spoken Vietnamese is ~1 syllable, plus unit words ("mươi", "trăm") for multi-digit numbers
        length = len(token.lstrip("0") or "0")
        return 1 if length == 1 else min(8, length + (1 if length >= 3 else 0))
    if _DIGIT_GROUP_RE.search(token):
        alpha_parts = _DIGIT_GROUP_RE.sub(" ", token).split()
        digit_parts = _DIGIT_GROUP_RE.findall(token)
        return sum(_token_syllables(p) for p in alpha_parts) + sum(_token_syllables(d) for d in digit_parts)
    if token.isupper() and len(token) <= 5 and not _VIETNAMESE_VOWEL_GROUP_RE.fullmatch(token):
        # Acronyms like "API", "GPU", "RL", "CNN" are pronounced letter-by-letter
        return len(token)
    vowel_groups = _VIETNAMESE_VOWEL_GROUP_RE.findall(token)
    if len(vowel_groups) <= 1:
        return 1
    # Multi-syllable loanwords / technical terms (e.g. "gradient", "transformer", "backpropagation")
    return min(6, len(vowel_groups))


def compute_syllable_budget(
    duration_ms: int,
    free_silence_after_ms: int = 0,
    *,
    sps: float = 4.2,
    max_speedup: float = 1.2,
    max_borrow_silence_ms: int = 1200,
    reserve_ms: int = 120,
) -> SyllableBudget:
    """Compute available window and Vietnamese syllable budgets for an isochronous dubbing cue."""
    safe_duration_ms = max(1, int(duration_ms))
    usable_silence_ms = max(0, min(int(max_borrow_silence_ms), int(free_silence_after_ms) - max(0, int(reserve_ms))))
    effective_window_ms = safe_duration_ms + usable_silence_ms
    window_sec = effective_window_ms / 1000.0
    target_syllables = max(1, round(window_sec * max(1.0, float(sps))))
    max_syllables = max(target_syllables, math.floor(window_sec * max(1.0, float(sps)) * max(1.0, float(max_speedup))))
    return SyllableBudget(
        available_silence_ms=int(usable_silence_ms),
        effective_window_ms=int(effective_window_ms),
        target_syllables=int(target_syllables),
        max_syllables=int(max_syllables),
        target_sps=round(float(sps), 2),
    )

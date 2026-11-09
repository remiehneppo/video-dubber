from __future__ import annotations

from dubber.llm.payloads import compact_translation_target
from dubber.transcript.syllables import count_vietnamese_syllables
from dubber.translation.compressor import (
    compress_segment_translation,
    shorten_vietnamese_for_budget,
)


def test_compact_translation_target_includes_syllable_budgets_when_present() -> None:
    plain = compact_translation_target({"segment_id": "s1", "source_text": "Hello", "duration_ms": 1500})
    assert plain == {"segment_id": "s1", "source_text": "Hello", "duration_ms": 1500}

    with_budget = compact_translation_target(
        {
            "segment_id": "s2",
            "source_text": "Compute gradient.",
            "duration_ms": 2500,
            "target_syllables": 11,
            "max_syllables": 13,
        }
    )
    assert with_budget["target_syllables"] == 11
    assert with_budget["max_syllables"] == 13


def test_shorten_vietnamese_for_budget_reduces_syllables_and_preserves_protected_spans() -> None:
    verbose = (
        "Như chúng ta đã biết thì chúng ta có thể thấy rằng thuật toán PyTorch 2.0 "
        "được sử dụng để thực hiện việc tính toán đạo hàm một cách hoàn toàn tự động."
    )
    shortened = shorten_vietnamese_for_budget(
        verbose,
        max_syllables=18,
        protected_spans=[{"canonical": "PyTorch", "display": "PyTorch", "spoken": "PyTorch"}],
    )
    assert "PyTorch 2.0" in shortened
    assert "đạo hàm" in shortened
    assert count_vietnamese_syllables(shortened) < count_vietnamese_syllables(verbose)
    assert count_vietnamese_syllables(shortened) <= 20


def test_compress_segment_translation_respects_max_syllables_constraint() -> None:
    segment = {
        "segment_id": "cue_001",
        "source_text": "We use gradient descent to optimize the loss.",
        "vi_text": "Bây giờ chúng ta sẽ cùng tìm hiểu về cách thuật toán được sử dụng để tối ưu hàm mất mát.",
        "max_syllables": 14,
    }
    res = compress_segment_translation(
        segment,
        [{"original": "loss", "vietnamese": "hàm mất mát", "locked": True}],
        max_length_ratio=5.0,
    )
    assert "hàm mất mát" in res.vi_text
    assert "compressed_for_length" in res.warnings
    assert count_vietnamese_syllables(res.vi_text) <= 14

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

from dubber.domain.profiles import protected_translation_errors
from dubber.translation.glossary import term_applies


class TranslationValidationError(ValueError):
    pass


@dataclass(frozen=True)
class TranslationValidationReport:
    warnings: list[dict[str, Any]]

    @property
    def warning_count(self) -> int:
        return len(self.warnings)


@dataclass(frozen=True)
class SemanticValidationReport:
    semantic_unit_id: str
    valid: bool
    errors: list[str]
    warnings: list[str]
    risk_reasons: list[str]
    gate_required: bool
    gate_provenance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_unit_id": self.semantic_unit_id,
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "risk_reasons": self.risk_reasons,
            "gate_required": self.gate_required,
            "gate_provenance": self.gate_provenance,
        }


_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,/]\d+)*(?:%|°[CF])?(?!\w)")
_CODE_RE = re.compile(r"\b(?:[A-Za-z_$][\w$]*[._:/-][\w$._:/-]+|[A-Z]{2,}[A-Z0-9_-]*)\b")
_SEMANTIC_SOURCE_RISK_FLAGS = {
    "chunk_text_fallback",
    "hard_split",
    "semantic_boundary_review_required",
    "sentence_split_at_clause",
    "source_normalized_repetitive_asr_loop",
    "timestamps_missing",
    "word_timestamps_missing",
}


def validate_semantic_unit(
    source: Mapping[str, Any],
    translated: Mapping[str, Any],
    glossary_terms: list[Mapping[str, Any]],
    *,
    protected_spans: list[Mapping[str, Any]] | None = None,
) -> SemanticValidationReport:
    semantic_unit_id = str(source.get("semantic_unit_id") or source.get("segment_id") or "")
    source_text = str(source.get("source_text", ""))
    target_text = str(translated.get("display_text") or translated.get("vi_text") or "").strip()
    errors: list[str] = []
    warnings: list[str] = []
    if not target_text:
        errors.append("empty_translation")
    for label, pattern in (("number", _NUMBER_RE), ("code", _CODE_RE)):
        source_tokens = pattern.findall(source_text)
        target_tokens = pattern.findall(target_text)
        for token in source_tokens:
            if target_tokens.count(token) < source_tokens.count(token):
                errors.append(f"missing_{label}:{token}")
    errors.extend(protected_translation_errors(source_text, target_text, list(protected_spans or [])))
    missing_terms = _missing_locked_glossary_terms(
        semantic_unit_id,
        source_text,
        target_text,
        glossary_terms,
        used_terms=[str(term) for term in translated.get("used_terms", [])],
    )
    errors.extend(f"missing_glossary_term:{term}" for term in missing_terms)
    compression_ratio = len(target_text) / max(1, len(source_text.strip()))
    duration_ms = max(1, int(source.get("duration_ms", 1)))
    density_ratio = len(source_text.split()) * 300 / duration_ms
    risk_reasons = list(dict.fromkeys([
        *(
            str(flag)
            for flag in source.get("risk_flags", [])
            if str(flag) in _SEMANTIC_SOURCE_RISK_FLAGS
        ),
        *("technical_content" for _ in [0] if _NUMBER_RE.search(source_text) or _CODE_RE.search(source_text)),
        *("low_boundary_confidence" for _ in [0] if float(source.get("boundary_confidence", 1.0)) < 0.9),
        *("strong_compression" for _ in [0] if target_text and compression_ratio < 0.65),
        *("high_speech_density" for _ in [0] if density_ratio > 1.2),
    ]))
    gate_required = bool(risk_reasons or errors or source.get("boundary_type") in {"llm_adjudicated", "manual"})
    return SemanticValidationReport(
        semantic_unit_id=semantic_unit_id,
        valid=not errors,
        errors=list(dict.fromkeys(errors)),
        warnings=warnings,
        risk_reasons=risk_reasons,
        gate_required=gate_required,
    )


def validate_translations(
    source_segments: list[Mapping[str, Any]],
    translated_segments: list[Mapping[str, Any]],
    glossary_terms: list[Mapping[str, Any]],
    *,
    max_length_ratio: float = 1.15,
    protected_spans_by_segment: Mapping[str, list[Mapping[str, Any]]] | None = None,
) -> TranslationValidationReport:
    source_ids = [str(segment["segment_id"]) for segment in source_segments]
    translated_ids = [str(segment["segment_id"]) for segment in translated_segments]
    if source_ids != translated_ids:
        raise TranslationValidationError("translated segment ids do not match source segment ids")

    warnings: list[dict[str, Any]] = []
    source_by_id = {str(segment["segment_id"]): segment for segment in source_segments}
    for translated in translated_segments:
        segment_id = str(translated["segment_id"])
        vi_text = str(translated.get("vi_text", "")).strip()
        source_text = str(source_by_id[segment_id].get("source_text", ""))
        if not source_text.strip():
            if vi_text:
                warnings.append(
                    {
                        "segment_id": segment_id,
                        "warning": "empty_source_segment_translated",
                        "length_ratio": 0.0,
                        "max_length_ratio": max_length_ratio,
                    }
                )
            continue
        if not vi_text:
            raise TranslationValidationError(f"vi_text is empty for {segment_id}")

        ratio = _text_length_ratio(source_text, vi_text)
        if ratio > max_length_ratio:
            warnings.append(
                {
                    "segment_id": segment_id,
                    "warning": "length_ratio_exceeded",
                    "length_ratio": ratio,
                    "max_length_ratio": max_length_ratio,
                }
            )

        protected_errors = protected_translation_errors(
            source_text,
            vi_text,
            list((protected_spans_by_segment or {}).get(segment_id, [])),
        )
        if protected_errors:
            warnings.append(
                {
                    "segment_id": segment_id,
                    "warning": "translation_protected_span_violation",
                    "errors": protected_errors,
                }
            )

        missing_terms = _missing_locked_glossary_terms(
            segment_id,
            source_text,
            vi_text,
            glossary_terms,
            used_terms=[str(term) for term in translated.get("used_terms", [])],
        )
        for original in missing_terms:
            warnings.append({
                "segment_id": segment_id,
                "warning": "locked_glossary_term_missing",
                "original": original,
            })

    return TranslationValidationReport(warnings=warnings)


def _text_length_ratio(source_text: str, vi_text: str) -> float:
    source_len = max(1, len(source_text.strip()))
    return len(vi_text.strip()) / source_len


def _missing_locked_glossary_terms(
    segment_id: str,
    source_text: str,
    vi_text: str,
    glossary_terms: list[Mapping[str, Any]],
    *,
    used_terms: list[str],
) -> list[str]:
    vi_lower = vi_text.lower()
    missing: list[str] = []
    for term in glossary_terms:
        if not bool(term.get("locked", False)):
            continue
        original = str(term.get("original", "")).strip()
        vietnamese = str(term.get("vietnamese", "")).strip()
        if not original or not vietnamese:
            continue
        if term_applies(source_text, original, used_terms=used_terms) and vietnamese.lower() not in vi_lower:
            missing.append(original)
    return missing

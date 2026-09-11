from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

from dubber.llm.payloads import minified_json
from dubber.llm.request_executor import LLMRequestExecutor


def _rephrase_response_schema(*, max_chars: int | None = None) -> dict[str, Any]:
    text_schema: dict[str, Any] = {"type": "string", "minLength": 1}
    if max_chars is not None:
        text_schema["maxLength"] = max_chars
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"text": text_schema},
        "required": ["text"],
    }


_EQUIVALENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "equivalent": {"type": "boolean"},
        "missing_facts": {"type": "array", "uniqueItems": True, "items": {"type": "string"}},
        "changed_facts": {"type": "array", "uniqueItems": True, "items": {"type": "string"}},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["equivalent", "missing_facts", "changed_facts", "confidence"],
}


@dataclass(frozen=True)
class EquivalenceResult:
    equivalent: bool
    missing_facts: list[str]
    changed_facts: list[str]
    confidence: float

    @property
    def accepted(self) -> bool:
        return self.equivalent and not self.missing_facts and not self.changed_facts and self.confidence >= 0.90

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_NUMBER_RE = re.compile(r"(?<!\w)[+-]?\d+(?:[.,/]\d+)*(?:%|°[CF])?(?!\w)")
_CODE_RE = re.compile(r"\b(?:[A-Za-z_$][\w$]*[._:/-][\w$._:/-]+|[A-Z]{2,}[A-Z0-9_-]*)\b")


def rephrase_preservation_errors(original_text: str, candidate_text: str) -> list[str]:
    errors: list[str] = []
    for label, pattern in (("number", _NUMBER_RE), ("code", _CODE_RE)):
        original = pattern.findall(original_text)
        candidate = pattern.findall(candidate_text)
        for token in original:
            if candidate.count(token) < original.count(token):
                errors.append(f"missing_{label}:{token}")
    return list(dict.fromkeys(errors))


async def rephrase_tts_text(
    llm_provider: object,
    *,
    text: str,
    target_duration_ms: int,
    current_duration_ms: int,
    segment_id: str,
    protected_spans: list[dict[str, object]] | None = None,
    max_chars: int | None = None,
    required_compression_ratio: float | None = None,
    request_executor: LLMRequestExecutor | None = None,
) -> str:
    system_prompt = (
        "You shorten Vietnamese dubbing text for TTS timing. "
        "Preserve the original meaning, technical terms, names, formulas, symbols, numbers, units, and domain terminology. "
        "Every protected span is binding: preserve its technical concept and use its spoken form; never use a forbidden rendering. "
        "Make the text shorter and easier to speak naturally in Vietnamese; remove redundancy, not information. "
        "Do not add new facts, commentary, greetings, markdown, or explanations. "
        "If no safe shorter wording exists, use the original text unchanged."
    )
    user_prompt = minified_json(
        {
            "segment_id": segment_id,
            "target_duration_ms": target_duration_ms,
            "current_duration_ms": current_duration_ms,
            "max_chars": max_chars,
            "required_compression_ratio": required_compression_ratio,
            "goal": "Shorten naturally while preserving all essential technical meaning.",
            "text": text,
            "protected_spans": protected_spans or [],
        },
    )
    response_schema = _rephrase_response_schema(max_chars=max_chars)
    if request_executor is not None:
        result = await request_executor.execute(
            "tts_rephrase",
            system_prompt,
            user_prompt,
            response_schema,
            response_name="tts_rephrase_output",
            response_description="Shortened Vietnamese text for TTS timing.",
            unit_ids=[segment_id],
        )
    elif hasattr(llm_provider, "complete_structured_json"):
        result = await llm_provider.complete_structured_json(
            system_prompt,
            user_prompt,
            response_schema,
            response_name="tts_rephrase_output",
            response_description="Shortened Vietnamese text for TTS timing.",
        )
    elif hasattr(llm_provider, "complete_json"):
        result = await llm_provider.complete_json(system_prompt, user_prompt, schema=response_schema)
    else:
        raise AttributeError("LLM provider does not support structured JSON completion")
    rephrased = str(result.get("text", "")).strip()
    if not rephrased:
        raise ValueError(f"{segment_id}: tts_rephrase_empty")
    return rephrased


async def judge_tts_equivalence(
    llm_provider: object,
    *,
    original_text: str,
    candidate_text: str,
    segment_id: str,
    request_executor: LLMRequestExecutor | None = None,
) -> EquivalenceResult:
    system_prompt = (
        "Judge whether a shortened Vietnamese TTS candidate preserves every fact and relationship in the original. "
        "Be strict about negation, numbers, code, names, technical terms, conditions, and clause relationships. "
        "equivalent may be true only when nothing is missing or changed."
    )
    user_prompt = minified_json({
        "segment_id": segment_id,
        "original_text": original_text,
        "candidate_text": candidate_text,
        "minimum_confidence": 0.90,
    })
    if request_executor is not None:
        result = await request_executor.execute(
            "tts_semantic_gate",
            system_prompt,
            user_prompt,
            _EQUIVALENCE_SCHEMA,
            response_name="tts_equivalence_output",
            response_description="Semantic equivalence decision for a TTS rephrase.",
            unit_ids=[segment_id],
        )
    elif hasattr(llm_provider, "complete_structured_json"):
        result = await llm_provider.complete_structured_json(
            system_prompt,
            user_prompt,
            _EQUIVALENCE_SCHEMA,
            response_name="tts_equivalence_output",
            response_description="Semantic equivalence decision for a TTS rephrase.",
        )
    elif hasattr(llm_provider, "complete_json"):
        result = await llm_provider.complete_json(system_prompt, user_prompt, schema=_EQUIVALENCE_SCHEMA)
    else:
        raise AttributeError("LLM provider does not support structured JSON completion")
    return EquivalenceResult(
        equivalent=bool(result.get("equivalent", False)),
        missing_facts=[str(item) for item in result.get("missing_facts", [])],
        changed_facts=[str(item) for item in result.get("changed_facts", [])],
        confidence=float(result.get("confidence", 0.0)),
    )

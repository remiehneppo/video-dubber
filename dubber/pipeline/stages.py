from __future__ import annotations

from dubber.providers.tts_openai_compatible import OpenAICompatibleTTSProvider, speech_catalog
from dubber.tts.speech import inference_text, audio_settings, resolve_speech
from dubber.core.job_control import JobPaused

from copy import deepcopy

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path

from dubber.asr.timestamps import NormalizedASRTimestamps, TimestampUnit, normalize_asr_timestamps
from dubber.asr.word_chunk_payloads import build_asr_word_chunk_payloads
from dubber.audio.vad import VadConfig as AudioVadConfig, detect_segments
from dubber.core.enums import JobStatus, JobTitleSource, LLMRole, StageName, StageStatus, TranslationMode
from dubber.core.concurrency import TaskCompletion, run_bounded
from dubber.core.io import read_json, write_json_atomic
from dubber.core.job_index import load_or_refresh_search_index
from dubber.core.job_metadata import is_generic_video_name, sync_job_title_file
from dubber.domain.profiles import (
    DomainProfile,
    ProtectedSpan,
    detect_protected_spans,
    glossary_terms_from_spans,
    load_domain_profile,
    normalize_spoken_text,
    protected_spans_prompt,
    protected_translation_errors,
)
from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
from dubber.llm.payloads import (
    chunks,
    compact_glossary_segment,
    compact_translation_context,
    compact_translation_target,
    minified_json,
    relevant_glossary_terms,
)
from dubber.llm.request_executor import LLMRequestBudgetError
from dubber.llm.schema import schema_errors
from dubber.orchestrator.stage_artifacts import StageArtifacts
from dubber.pipeline.job_summary import generate_llm_job_summary
from dubber.pipeline.stage_context import StageContext
from dubber.providers.factory import llm_for_role
from dubber.providers.llm_openai_compatible import LLMStructuredOutputError
from dubber.providers.retry import ProviderRequestError
from dubber.subtitles.ass import build_spoken_subtitle_cues, render_ass
from dubber.tts.interactive_review import (
    TTSReviewDecision,
    TTSReviewRequest,
    is_manual_tts_review_error,
    load_tts_interactive_overrides,
    save_tts_interactive_override,
    semantic_acceptance_attempt,
)
from dubber.tts.segment_producer import (
    accept_semantic_tts_attempt,
    produce_mock_tts_segment,
    realign_mock_segment,
    produce_provider_tts_segment,
)
from dubber.tts.track_mixer import assemble_commentary_track
from dubber.transcript.segmentation import build_transcript_segments
from dubber.transcript.cues import build_dubbing_cues
from dubber.transcript.syllables import compute_syllable_budget
from dubber.transcript.normalization import (
    attach_source_normalization_suggestions,
    build_word_timeline,
    find_source_normalization_candidates,
    normalize_transcript_segments,
)
from dubber.transcript.sentences import PLANNER_VERSION, _TERMINAL_PUNCTUATION, build_source_sentences
from dubber.transcript.timeline import build_speech_timeline
from dubber.translation.backends import TranslationBlockRequest
from dubber.translation.block_builder import TranslationContextBlock, build_translation_context_blocks
from dubber.translation.compressor import compress_segment_translation
from dubber.translation.glossary import normalize_glossary_terms
from dubber.translation.helpers import (
    TranslationProtectedSpanManualReviewRequired,
    review_override_has_translation_text as _review_override_has_translation_text,
    translation_error_review_item as _translation_error_review_item,
    translation_instruction as _translation_instruction,
    translation_item_from_review_override as _translation_item_from_review_override,
    translation_spoken_text_errors as _translation_spoken_text_errors,
    translation_spoken_text_review_item as _translation_spoken_text_review_item,
    translation_system_prompt as _translation_system_prompt,
)
from dubber.translation.response_contract import (
    TRANSLATION_PAYLOAD_VERSION,
    TRANSLATION_PROMPT_VERSION,
    TRANSLATION_RESPONSE_CONTRACT_VERSION,
    TranslationResponseContractError,
    canonicalize_translation_response,
    translation_response_schema as _translation_response_schema,
)
from dubber.translation.validator import validate_semantic_unit, validate_translations

logger = logging.getLogger(__name__)
SEMANTIC_POLICY_VERSION = "meaning-preserving-v1"

_HIGH_RISK_CUE_FLAGS = frozenset({
    "chunk_text_fallback",
    "cue_duration_exceeds_max_for_safe_boundary",
    "hard_split",
    "no_speech_detected",
    "segment_over_hard_max",
    "timestamps_missing",
    "source_normalized_repetitive_asr_loop",
    "word_timestamps_missing",
    "semantic_boundary_review_required",
    "semantic_validation_failed",
    "sentence_split_at_clause",
})
_BOUNDARY_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _glossary_system_prompt(domain: str, profile: DomainProfile | None = None) -> str:
    profile_text = (
        f"Domain profile {profile.artifact_id}: {profile.prompt_summary}\n"
        if profile is not None and profile.profile_id != "generic"
        else ""
    )
    return (
        f"You extract a compact locked glossary for a {domain} educational video transcript block.\n"
        f"{profile_text}"
        "Select only terms that materially affect translation consistency: domain terms, proper nouns, abbreviations, formulas, symbols, and repeated key phrases.\n"
        "Do not include generic filler words or ordinary phrases unless they have a domain-specific meaning.\n"
        "For Vietnamese, use concise natural terminology suitable for spoken educational commentary.\n"
        "Preserve names, formulas, symbols, units, and conventional notation exactly when translation would be harmful.\n"
        "Each term must cite source_segments from the provided segment_id values.\n"
        "Use confidence to reflect certainty; prefer fewer high-value terms over a long noisy glossary."
    )


def _glossary_instruction() -> str:
    return (
        "Extract only high-value glossary terms. Keep vietnamese concise; leave notes empty unless a "
        "translation choice needs clarification."
    )


def _translation_blocks(ctx: StageContext, segments: list[dict[str, object]]) -> list[TranslationContextBlock]:
    config = ctx.config.translation
    return build_translation_context_blocks(
        segments,
        min_context_words=config.min_context_words,
        max_context_words=config.max_context_words,
        context_overlap_words=config.context_overlap_words,
        target_segment_count=config.target_segment_count,
    )


def _glossary_response_schema(*, source_segment_ids: list[str] | None = None) -> dict[str, object]:
    source_segment_schema: dict[str, object] = {"type": "string"}
    if source_segment_ids is not None:
        source_segment_schema["enum"] = list(source_segment_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "terms": {
                "type": "array",
                "uniqueItems": True,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "term_id": {"type": "string"},
                        "original": {"type": "string", "minLength": 1},
                        "vietnamese": {"type": "string"},
                        "category": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "source_segments": {
                            "type": "array",
                            "uniqueItems": True,
                            "items": source_segment_schema,
                        },
                        "notes": {"type": "string"},
                    },
                    "required": [
                        "term_id",
                        "original",
                        "vietnamese",
                        "category",
                        "confidence",
                        "source_segments",
                        "notes",
                    ],
                },
            }
        },
        "required": ["terms"],
    }


def _normalize_glossary_term(
    term: object,
    *,
    block_index: int,
    term_index: int,
    block_segment_ids: list[str],
    glossary_review: bool,
) -> dict[str, object] | None:
    fallback_id = f"term_{block_index:02d}_{term_index:04d}"
    if isinstance(term, str):
        original = term.strip()
        if not original:
            return None
        return {
            "term_id": fallback_id,
            "original": original,
            "vietnamese": "",
            "category": "term",
            "confidence": 0.5,
            "locked": not glossary_review,
            "source_segments": block_segment_ids,
            "notes": "LLM returned this glossary item as a string instead of an object.",
        }
    if not isinstance(term, dict):
        logger.warning(
            "stage glossary term skipped block=%s index=%s reason=invalid_type type=%s",
            block_index,
            term_index,
            type(term).__name__,
        )
        return None
    original = str(term.get("original", "")).strip()
    if not original:
        logger.warning("stage glossary term skipped block=%s index=%s reason=empty_original", block_index, term_index)
        return None
    source_segments = term.get("source_segments", block_segment_ids)
    if not isinstance(source_segments, list):
        source_segments = block_segment_ids
    return {
        "term_id": term.get("term_id", fallback_id),
        "original": original,
        "vietnamese": term.get("vietnamese", ""),
        "category": term.get("category", "term"),
        "confidence": term.get("confidence", 1.0),
        "locked": not glossary_review,
        "source_segments": source_segments,
        "notes": term.get("notes", ""),
    }


def _fallback_glossary_terms_from_text(
    content: str,
    *,
    block_index: int,
    block_segment_ids: list[str],
    glossary_review: bool,
) -> list[dict[str, object]]:
    terms: list[dict[str, object]] = []
    for line in content.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        is_bullet = candidate.startswith(("*", "-"))
        candidate = candidate.lstrip("-* ").strip()
        if not is_bullet and not candidate.startswith("**"):
            continue
        if candidate.startswith("**") and "**" in candidate[2:]:
            candidate = candidate[2:]
            original, _, notes = candidate.partition("**")
            original = original.strip(" :.-")
            notes = notes.lstrip(" :.-")
        elif ":" in candidate:
            original, _, notes = candidate.partition(":")
            original = original.strip(" *`.-")
            notes = notes.strip()
        else:
            continue
        if not original or len(original) > 120:
            continue
        terms.append(
            {
                "term_id": f"term_{block_index:02d}_{len(terms) + 1:04d}",
                "original": original,
                "vietnamese": "",
                "category": "term",
                "confidence": 0.4,
                "locked": not glossary_review,
                "source_segments": block_segment_ids,
                "notes": notes[:500],
            }
        )
    logger.warning("stage glossary recovered terms from non-json llm output block=%s terms=%s", block_index, len(terms))
    return terms


def _boundary_response_schema(*, allowed_word_indices: list[int] | None = None) -> dict[str, object]:
    word_index_schema: dict[str, object] = {"type": "integer"}
    if allowed_word_indices is not None:
        word_index_schema["enum"] = list(allowed_word_indices)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "word_indices": {
                "type": "array",
                "uniqueItems": True,
                "items": word_index_schema,
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["word_indices", "confidence"],
    }


def _semantic_gate_response_schema() -> dict[str, object]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "equivalent": {"type": "boolean"},
            "missing_facts": {"type": "array", "items": {"type": "string"}},
            "changed_facts": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["equivalent", "missing_facts", "changed_facts", "confidence"],
    }


def _semantic_gate_batch_response_schema(
    *, semantic_unit_ids: list[str] | None = None
) -> dict[str, object]:
    decision = deepcopy(_semantic_gate_response_schema())
    properties = dict(decision["properties"])
    semantic_unit_id_schema: dict[str, object] = {"type": "string"}
    if semantic_unit_ids is not None:
        semantic_unit_id_schema["enum"] = list(semantic_unit_ids)
    properties = {"semantic_unit_id": semantic_unit_id_schema, **properties}
    decision["properties"] = properties
    decision["required"] = ["semantic_unit_id", *list(decision["required"])]
    decisions_schema: dict[str, object] = {
        "type": "array",
        "uniqueItems": True,
        "items": decision,
    }
    if semantic_unit_ids is not None:
        decisions_schema["minItems"] = len(semantic_unit_ids)
        decisions_schema["maxItems"] = len(semantic_unit_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"decisions": decisions_schema},
        "required": ["decisions"],
    }


def _semantic_gate_payload(item: dict[str, object]) -> dict[str, object]:
    source = item["source"]
    translated = item["translated"]
    assert isinstance(source, dict) and isinstance(translated, dict)
    return {
        "semantic_unit_id": str(source["segment_id"]),
        "source_text": str(source.get("source_text", "")),
        "translated_text": str(translated.get("display_text", "")),
    }


def _normalize_semantic_gate_decision(result: dict[str, object]) -> dict[str, object]:
    missing = [str(item) for item in result.get("missing_facts", [])]
    changed = [str(item) for item in result.get("changed_facts", [])]
    confidence = float(result.get("confidence", 0.0))
    equivalent = bool(result.get("equivalent", False))
    return {
        "equivalent": equivalent,
        "missing_facts": missing,
        "changed_facts": changed,
        "confidence": confidence,
        "accepted": equivalent and not missing and not changed and confidence >= 0.90,
        "judge": "llm",
    }


def _run_translation_semantic_gate_batch(
    ctx: StageContext,
    items: list[dict[str, object]],
) -> tuple[dict[str, dict[str, object]], list[str]]:
    requested_ids = [str(item["source"]["segment_id"]) for item in items]  # type: ignore[index]
    result = asyncio.run(ctx.require_concurrency().run_llm_role("semantic_gate", lambda: _request_structured_json(
        ctx.require_llm_executor(),
        (
            "Judge whether each Vietnamese translation preserves all meaning in its English semantic unit. "
            "Be strict about numbers, negation, code, technical terms, conditions, and clause relationships."
        ),
        minified_json({
            "minimum_confidence": 0.90,
            "units": [_semantic_gate_payload(item) for item in items],
        }),
        _semantic_gate_batch_response_schema(semantic_unit_ids=requested_ids),
        response_name="translation_semantic_gate_batch_output",
        response_description="Semantic equivalence decisions keyed by semantic unit ID.",
        flow="semantic_gate",
        unit_ids=requested_ids,
    )))
    raw = result.get("decisions", [])
    counts: dict[str, int] = {}
    decisions: dict[str, dict[str, object]] = {}
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            unit_id = str(item.get("semantic_unit_id", ""))
            counts[unit_id] = counts.get(unit_id, 0) + 1
            if unit_id in requested_ids:
                decisions[unit_id] = _normalize_semantic_gate_decision(item)
    fallback_ids = [
        unit_id
        for unit_id in requested_ids
        if counts.get(unit_id, 0) != 1
    ]
    for unit_id in fallback_ids:
        decisions.pop(unit_id, None)
    return decisions, fallback_ids


def _run_translation_semantic_gate(
    ctx: StageContext,
    source: dict[str, object],
    translated: dict[str, object],
) -> dict[str, object]:
    result = asyncio.run(ctx.require_concurrency().run_llm_role("semantic_gate", lambda: _request_structured_json(
        ctx.require_llm_executor(),
        (
            "Judge whether the Vietnamese translation preserves all meaning in the English semantic unit. "
            "Be strict about numbers, negation, code, technical terms, conditions, and clause relationships."
        ),
        minified_json({
            "semantic_unit_id": source["segment_id"],
            "source_text": source.get("source_text", ""),
            "translated_text": translated.get("display_text", ""),
            "minimum_confidence": 0.90,
        }),
        _semantic_gate_response_schema(),
        response_name="translation_semantic_gate_output",
        response_description="Semantic equivalence decision for one translated semantic unit.",
        flow="semantic_gate",
        unit_ids=[str(source["segment_id"])],
    )))
    return _normalize_semantic_gate_decision(result)


def _retry_semantic_unit_translation(
    ctx: StageContext,
    *,
    domain: str,
    profile: DomainProfile,
    source: dict[str, object],
    glossary_terms: list[dict[str, object]],
    protected_spans: list[ProtectedSpan],
) -> dict[str, object]:
    unit_id = str(source["segment_id"])
    result = asyncio.run(ctx.require_concurrency().run_llm_role("semantic_retry", lambda: _request_structured_json(
        ctx.require_llm_executor(),
        _translation_system_prompt(
            domain,
            profile,
            retry_instruction=(
                "Semantic retry: the prior translation failed equivalence review. "
                "Restore every fact, number, technical term, condition, and clause relationship."
            ),
            generate_spoken_text=ctx.config.translation.generate_spoken_text,
        ),
        minified_json({
            "instruction": _translation_instruction(
                generate_spoken_text=ctx.config.translation.generate_spoken_text
            ),
            "domain": domain,
            "domain_profile": profile.artifact_id,
            "target_segments": [compact_translation_target(source)],
            "context_before": [],
            "context_after": [],
            "protected_spans": {unit_id: protected_spans_prompt(protected_spans)},
            "glossary": glossary_terms,
        }),
        _translation_response_schema(
            target_segment_ids=[unit_id],
            generate_spoken_text=ctx.config.translation.generate_spoken_text,
        ),
        response_name="translation_semantic_retry_output",
        response_description="Corrected translation for one semantic unit.",
        flow="semantic_retry",
        unit_ids=[unit_id],
    )))
    items = [item for item in result.get("segments", []) if str(item.get("segment_id", "")) == unit_id]
    if len(items) != 1:
        raise ValueError(f"{unit_id}: semantic retry must return exactly one matching semantic_unit_id")
    item = items[0]
    display_text = str(item.get("display_text") or item.get("vi_text") or "").strip()
    errors = protected_translation_errors(str(source.get("source_text", "")), display_text, protected_spans)
    if not display_text or errors:
        raise ValueError(f"{unit_id}: semantic retry invalid: {'; '.join(errors) or 'empty translation'}")
    candidate: dict[str, object] = {
        "segment_id": unit_id,
        "semantic_unit_id": unit_id,
        "source_text": source.get("source_text", ""),
        "vi_text": display_text,
        "display_text": display_text,
        "spoken_text": str(item.get("spoken_text") or ""),
        "protected_spans": [span.to_dict() for span in protected_spans],
        "used_terms": list(item.get("used_terms", [])),
        "length_ratio": float(item.get("length_ratio", 1.0)),
        "translation_warnings": list(item.get("translation_warnings", [])),
    }
    if not ctx.config.translation.generate_spoken_text:
        candidate["spoken_text"] = normalize_spoken_text(display_text, protected_spans)
    return candidate


def _boundary_selector(ctx: StageContext) -> Callable[[list[dict[str, object]], list[int], int], list[int]] | None:
    if (
        ctx.provider_mode != "openai_compatible"
        or not hasattr(llm_for_role(ctx.require_provider_bundle(), LLMRole.BOUNDARY.value), "complete_structured_json")
    ):
        return None

    def select(words: list[dict[str, object]], allowed: list[int], max_duration_ms: int) -> list[int]:
        if not allowed:
            return []
        min_allowed = min(allowed)
        max_allowed = max(allowed)
        start_idx = min_allowed
        while start_idx > 0 and min_allowed - start_idx < 50:
            if str(words[start_idx - 1].get("text", "")).rstrip().endswith(_TERMINAL_PUNCTUATION):
                break
            start_idx -= 1
        end_idx = max_allowed + 1
        while end_idx < len(words) and end_idx - max_allowed < 50:
            if str(words[end_idx - 1].get("text", "")).rstrip().endswith(_TERMINAL_PUNCTUATION):
                break
            end_idx += 1
        sub_words = words[start_idx:end_idx]
        payload = {
            "instruction": "Choose only clause-ending word indices. Preserve every word and do not split a dependency, code identifier, or formula.",
            "max_duration_ms": max_duration_ms,
            "allowed_word_indices": allowed,
            "words": [
                {
                    "word_index": int(word.get("word_index", start_idx + index)),
                    "text": str(word.get("text", "")),
                    "start_ms": word.get("start_ms"),
                    "end_ms": word.get("end_ms"),
                }
                for index, word in enumerate(sub_words)
            ],
        }
        try:
            result = asyncio.run(ctx.require_concurrency().run_llm_role("boundary", lambda: _request_structured_json(
                ctx.require_llm_executor(),
                "Select a grammatically complete clause boundary for sentence-first dubbing.",
                minified_json(payload),
                _boundary_response_schema(allowed_word_indices=allowed),
                response_name="semantic_boundary_output",
                response_description="Validated word indices for a semantic clause boundary.",
                flow="boundary",
            )))
        except (LLMStructuredOutputError, ProviderRequestError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            logger.warning("LLM boundary selection failed: %s; falling back to heuristic", exc)
            return []
        indices = result.get("word_indices", [])
        confidence = float(result.get("confidence", 0.0))
        if not isinstance(indices, list) or confidence < 0.90:
            return []
        parsed = [int(index) for index in indices if not isinstance(index, bool)]
        return parsed if parsed == sorted(set(parsed)) and all(index in allowed for index in parsed) else []

    return select

def _source_normalization_suggestion_schema(
    *, candidate_ids: list[str] | None = None, segment_ids: list[str] | None = None
) -> dict[str, object]:
    candidate_id_schema: dict[str, object] = {"type": "string"}
    segment_id_schema: dict[str, object] = {"type": "string"}
    if candidate_ids is not None:
        candidate_id_schema["enum"] = list(candidate_ids)
    if segment_ids is not None:
        segment_id_schema["enum"] = list(segment_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "suggestions": {
                "type": "array",
                "uniqueItems": True,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "segment_id": segment_id_schema,
                        "candidate_id": candidate_id_schema,
                        "original": {"type": "string", "minLength": 1},
                        "suggested_normalized": {"type": "string", "minLength": 1},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "reason": {"type": "string"},
                    },
                    "required": [
                        "segment_id",
                        "candidate_id",
                        "original",
                        "suggested_normalized",
                        "confidence",
                        "reason",
                    ],
                },
            }
        },
        "required": ["suggestions"],
    }


def _request_structured_json(
    provider: object,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, object],
    *,
    response_name: str,
    response_description: str,
    flow: str = "translation",
    unit_ids: list[str] | None = None,
) -> Awaitable[dict[str, object]]:
    if hasattr(provider, "execute"):
        return provider.execute(
            flow,
            system_prompt,
            user_prompt,
            schema,
            response_name=response_name,
            response_description=response_description,
            unit_ids=unit_ids,
        )
    if hasattr(provider, "complete_structured_json"):
        return provider.complete_structured_json(
            system_prompt,
            user_prompt,
            schema=schema,
            response_name=response_name,
            response_description=response_description,
        )
    if hasattr(provider, "complete_json"):
        return provider.complete_json(system_prompt, user_prompt, schema=schema)
    raise AttributeError("LLM provider does not support structured JSON completion")


def _effective_domain(ctx: StageContext) -> str:
    return (ctx.config.project.domain or "general").strip() or "general"


def _effective_domain_profile(ctx: StageContext) -> DomainProfile:
    return load_domain_profile(_effective_domain(ctx), explicit_profile=ctx.config.project.domain_profile)


def _protected_spans_for_segments(segments: list[dict[str, object]], profile: DomainProfile) -> dict[str, list[ProtectedSpan]]:
    return {
        str(segment["segment_id"]): detect_protected_spans(str(segment.get("source_text", "")), profile)
        for segment in segments
    }


def _segment_with_protected_spans(segment: dict[str, object], spans: list[ProtectedSpan]) -> dict[str, object]:
    if not spans:
        return segment
    return {**segment, "protected_spans": protected_spans_prompt(spans)}


def _merge_glossary_terms(existing: list[dict[str, object]], new_terms: list[dict[str, object]]) -> list[dict[str, object]]:
    return normalize_glossary_terms([*existing, *new_terms])


def _source_normalization_suggestions(ctx: StageContext, segments: list[dict[str, object]], profile: DomainProfile) -> list[dict[str, object]]:
    if ctx.provider_mode != "openai_compatible" or not ctx.config.source_normalization.llm_adjudication:
        return []
    candidates = find_source_normalization_candidates(segments, profile)
    if not candidates:
        return []
    concurrency = ctx.require_concurrency()
    def request_candidates(items: list[dict[str, object]]) -> list[object]:
        try:
            result = asyncio.run(
                concurrency.run_llm_role(
                    "source_normalization",
                    lambda: _request_structured_json(
                        ctx.require_llm_executor(),
                        (
                            "You review ASR source-normalization candidates for technical educational transcripts.\n"
                            "You only suggest possible source normalization fixes. Do not translate. Do not rewrite unrelated text.\n"
                            "The deterministic domain profile and user review remain authoritative; your output will be reviewed before TTS."
                        ),
                        minified_json({
                            "instruction": (
                                "Suggest corrections only for candidates that may be ASR mistakes. "
                                "Use suggested_normalized only for the exact technical source form."
                            ),
                            "domain": _effective_domain(ctx),
                            "domain_profile": profile.artifact_id,
                            "domain_profile_summary": profile.prompt_summary,
                            "candidates": items,
                        }),
                        _source_normalization_suggestion_schema(
                            candidate_ids=[str(item["candidate_id"]) for item in items],
                            segment_ids=[str(item["segment_id"]) for item in items],
                        ),
                        response_name="source_normalization_suggestions",
                        response_description="Source normalization suggestions that require deterministic validation and human review.",
                        flow="source_normalization",
                        unit_ids=[str(item["candidate_id"]) for item in items],
                    )
                )
            )
        except LLMRequestBudgetError:
            if len(items) == 1:
                logger.warning("source normalization candidate exceeds LLM budget candidate_id=%s", items[0]["candidate_id"])
                return []
            midpoint = len(items) // 2
            return [*request_candidates(items[:midpoint]), *request_candidates(items[midpoint:])]
        suggestions = result.get("suggestions", [])
        return suggestions if isinstance(suggestions, list) else []

    raw_suggestions = request_candidates(candidates)
    if not isinstance(raw_suggestions, list):
        return []
    candidate_ids = {str(candidate["candidate_id"]) for candidate in candidates}
    segment_ids = {str(candidate["segment_id"]) for candidate in candidates}
    suggestions: list[dict[str, object]] = []
    for item in raw_suggestions:
        if not isinstance(item, dict):
            continue
        if str(item.get("candidate_id", "")) not in candidate_ids:
            continue
        if str(item.get("segment_id", "")) not in segment_ids:
            continue
        suggestions.append(dict(item))
    return suggestions


def _refresh_search_index_best_effort(job_dir: Path) -> None:
    try:
        load_or_refresh_search_index(job_dir, write_disk=True)
    except Exception as exc:
        logger.debug("search index refresh skipped: %s", exc)


def run_job_init(ctx: StageContext, copied_input: Path) -> None:
    logger.info("stage job_init started input=%s", copied_input)
    ctx.store.mark_stage(StageName.JOB_INIT, StageStatus.RUNNING)
    ctx.store.save()
    metadata_path = ctx.paths.input_dir / "input_metadata.v1.json"
    probe_data = ctx.ffmpeg.probe(copied_input)
    if ctx.store.state.video_title:
        probe_data["video_title"] = ctx.store.state.video_title
    if ctx.store.state.source_type:
        probe_data["source_type"] = ctx.store.state.source_type
    if ctx.store.state.source_channel:
        probe_data["source_channel"] = ctx.store.state.source_channel
    if ctx.store.state.source_url:
        probe_data["source_url"] = ctx.store.state.source_url
    if ctx.store.state.youtube_id:
        probe_data["youtube_id"] = ctx.store.state.youtube_id
    write_json_atomic(metadata_path, probe_data)
    StageArtifacts(ctx.paths, ctx.store, ctx.manifest).publish_file(
        stage=StageName.JOB_INIT,
        name="input_metadata",
        path=metadata_path,
    )
    logger.info("stage job_init completed artifact=%s", ctx.paths.to_relative(metadata_path))


def run_audio_extract(ctx: StageContext, copied_input: Path) -> int:
    logger.info("stage audio_extract started")
    ctx.store.mark_stage(StageName.AUDIO_EXTRACT, StageStatus.RUNNING)
    ctx.store.save()
    original_wav = ctx.paths.audio_dir / "original.wav"
    ctx.ffmpeg.extract_audio(copied_input, original_wav)
    vocals_wav = ctx.paths.audio_dir / "vocals.wav"
    vocals_wav.unlink(missing_ok=True)
    try:
        os.link(original_wav, vocals_wav)
    except OSError:
        shutil.copy2(original_wav, vocals_wav)
    duration_ms = ctx.ffmpeg.duration_ms(copied_input)
    StageArtifacts(ctx.paths, ctx.store, ctx.manifest).publish_json(
        stage=StageName.AUDIO_EXTRACT,
        name="audio_analysis",
        filename="audio_analysis.v1.json",
        payload={
            "schema_version": "1.0",
            "audio_duration_ms": duration_ms,
            "sample_rate": 44100,
            "channels": 1,
            "source_separation_used": False,
            "source_separation_reason": "mock_vertical_slice",
        },
    )
    logger.info("stage audio_extract completed duration_ms=%s artifact=%s", duration_ms, ctx.paths.to_relative(original_wav))
    return duration_ms


def run_vad(ctx: StageContext) -> None:
    logger.info("stage vad started mode=%s frame_ms=%s threshold_ratio=%s min_speech_duration_ms=%s preferred_max_chunk_ms=%s hard_max_chunk_ms=%s silence_merge_threshold_ms=%s context_padding_ms=%s", ctx.config.vad.mode, ctx.config.vad.frame_ms, ctx.config.vad.threshold_ratio, ctx.config.vad.min_speech_duration_ms, ctx.config.vad.preferred_max_chunk_ms, ctx.config.vad.hard_max_chunk_ms, ctx.config.vad.silence_merge_threshold_ms, ctx.config.vad.context_padding_ms)
    ctx.store.mark_stage(StageName.VAD, StageStatus.RUNNING)
    ctx.store.save()
    vad = ctx.config.vad
    segments = detect_segments(
        ctx.paths.audio_dir / "vocals.wav",
        AudioVadConfig(
            mode=vad.mode,
            frame_ms=vad.frame_ms,
            threshold_ratio=vad.threshold_ratio,
            min_speech_duration_ms=vad.min_speech_duration_ms,
            target_min_chunk_ms=vad.target_min_chunk_ms,
            preferred_max_chunk_ms=vad.preferred_max_chunk_ms,
            hard_max_chunk_ms=vad.hard_max_chunk_ms,
            silence_merge_threshold_ms=vad.silence_merge_threshold_ms,
            context_padding_ms=vad.context_padding_ms,
            soft_split_allowed=vad.soft_split_allowed,
            silero_model_path=vad.silero_model_path,
            silero_model_url=vad.silero_model_url,
            silero_auto_download=vad.silero_auto_download,
            silero_threshold=vad.silero_threshold,
            min_silence_duration_ms=vad.min_silence_duration_ms,
            speech_padding_ms=vad.speech_padding_ms,
            merge_gap_ms=vad.merge_gap_ms,
        ),
    )
    StageArtifacts(ctx.paths, ctx.store, ctx.manifest).publish_json(
        stage=StageName.VAD,
        name="segments",
        filename="segments.v1.json",
        payload={
            "schema_version": "1.0",
            "job_id": ctx.paths.root.name,
            "source_audio": "audio/vocals.wav",
            "segments": [segment.to_dict() for segment in segments],
        },
    )

    logger.info("stage vad completed segments=%s artifact=artifacts/segments.v1.json", len(segments))


def run_asr(ctx: StageContext) -> None:
    if ctx.provider_mode == "openai_compatible" and not ctx.config.asr_service.require_word_timestamps:
        raise ValueError(
            "production ASR requires word-level timestamps; set asr_service.require_word_timestamps=true"
        )
    segments = ctx.artifact_json("segments.v1.json")["segments"]
    publisher = StageArtifacts(ctx.paths, ctx.store, ctx.manifest)
    checkpoint_path = ctx.paths.artifact_path("asr_segments.v1.json")
    segment_ids = [str(segment["segment_id"]) for segment in segments]
    segment_store = SegmentCheckpointStore.load_or_create(
        checkpoint_path, stage=StageName.ASR.value, segment_ids=segment_ids
    )
    segment_store.invalidate_missing_artifacts(ctx.paths.root)
    segment_store.save()
    ctx.store.mark_stage(
        StageName.ASR,
        StageStatus.RUNNING,
        done=segment_store.done_count,
        total=len(segments),
    )
    ctx.store.save()
    source_audio = ctx.paths.audio_dir / "vocals.wav"
    provider_bundle = ctx.require_provider_bundle() if ctx.provider_mode == "openai_compatible" else None

    if ctx.provider_mode == "openai_compatible":
        for segment in segments:
            segment_id = str(segment["segment_id"])
            raw_path = ctx.paths.raw_dir / "asr" / f"{segment_id}.json"
            if segment_store.segments[segment_id].status != StageStatus.COMPLETED or not raw_path.exists():
                continue
            try:
                normalize_asr_timestamps(
                    read_json(raw_path),
                    chunk_start_ms=int(segment["start_ms"]),
                    chunk_end_ms=int(segment["end_ms"]),
                    require_timestamps=ctx.config.asr_service.require_timestamps,
                    require_word_timestamps=ctx.config.asr_service.require_word_timestamps,
                    allow_chunk_text_fallback=ctx.config.asr_service.allow_chunk_text_fallback,
                )
            except (OSError, ValueError, TypeError) as exc:
                segment_store.mark(segment_id, StageStatus.FAILED, error=str(exc))
        segment_store.save()

    pending = [
        (index, segment)
        for index, segment in enumerate(segments, start=1)
        if segment_store.segments[str(segment["segment_id"])].status != StageStatus.COMPLETED
        or not (ctx.paths.raw_dir / "asr" / f"{segment['segment_id']}.json").exists()
    ]

    if ctx.provider_mode == "openai_compatible":
        assert provider_bundle is not None
        concurrency = ctx.require_concurrency()

        def transcribe(item: tuple[int, dict[str, object]]) -> Path:
            _, segment = item
            segment_id = str(segment["segment_id"])
            raw_path = ctx.paths.raw_dir / "asr" / f"{segment_id}.json"
            clip_path = ctx.paths.audio_dir / "asr" / f"{segment_id}.wav"
            start_ms = int(segment["start_ms"])
            end_ms = int(segment["end_ms"])
            try:
                ctx.ffmpeg.extract_audio_segment(
                    source_audio,
                    clip_path,
                    start_ms=start_ms,
                    duration_ms=end_ms - start_ms,
                )
                result = asyncio.run(
                    concurrency.run_asr(lambda: provider_bundle.asr.transcribe(clip_path, language="en"))
                )
            finally:
                clip_path.unlink(missing_ok=True)
            raw_payload = dict(result.raw)
            if result.confidence is not None:
                raw_payload.setdefault("confidence", result.confidence)
            write_json_atomic(raw_path, raw_payload)
            normalize_asr_timestamps(
                raw_payload,
                chunk_start_ms=start_ms,
                chunk_end_ms=end_ms,
                require_timestamps=ctx.config.asr_service.require_timestamps,
                require_word_timestamps=ctx.config.asr_service.require_word_timestamps,
                allow_chunk_text_fallback=ctx.config.asr_service.allow_chunk_text_fallback,
            )
            return raw_path

        def save_completion(completion: TaskCompletion[tuple[int, dict[str, object]], Path]) -> None:
            index, segment = completion.item
            segment_id = str(segment["segment_id"])
            if completion.error is not None:
                segment_store.mark(segment_id, StageStatus.FAILED, error=str(completion.error))
            else:
                assert completion.result is not None
                segment_store.mark(
                    segment_id,
                    StageStatus.COMPLETED,
                    artifact=ctx.paths.to_relative(completion.result),
                )
                logger.info(
                    "stage asr segment completed segment=%s index=%s/%s progress=%.1f%% eta_ms=0",
                    segment_id,
                    index,
                    len(segments),
                    (segment_store.done_count / len(segments)) * 100 if segments else 100.0,
                )
            segment_store.save()
            ctx.store.mark_stage(
                StageName.ASR,
                StageStatus.RUNNING,
                done=segment_store.done_count,
                total=len(segments),
            )
            ctx.store.save()

        logger.info("stage asr provider concurrency=%s pending=%s", concurrency.asr_limit, len(pending))
        run_bounded(pending, transcribe, max_workers=concurrency.asr_limit, on_completion=save_completion, check_pause=ctx.check_pause)
        asr_clip_dir = ctx.paths.audio_dir / "asr"
        if asr_clip_dir.is_dir():
            try:
                asr_clip_dir.rmdir()
            except OSError:
                pass
    else:
        for index, segment in pending:
            ctx.check_pause()
            segment_id = str(segment["segment_id"])
            raw_path = ctx.paths.raw_dir / "asr" / f"{segment_id}.json"
            text = f"Mock transcript segment {index} for vertical slice."
            write_json_atomic(raw_path, {"text": text, "confidence": 1.0})
            segment_store.mark(segment_id, StageStatus.COMPLETED, artifact=ctx.paths.to_relative(raw_path))
            segment_store.save()
            ctx.store.mark_stage(
                StageName.ASR,
                StageStatus.RUNNING,
                done=segment_store.done_count,
                total=len(segments),
            )
            ctx.store.save()

    asr_chunks: list[dict[str, object]] = []
    for segment in segments:
        segment_id = str(segment["segment_id"])
        raw_path = ctx.paths.raw_dir / "asr" / f"{segment_id}.json"
        raw = read_json(raw_path)
        confidence = float(raw.get("confidence", 1.0))
        if ctx.provider_mode == "openai_compatible":
            normalized = normalize_asr_timestamps(
                raw,
                chunk_start_ms=int(segment["start_ms"]),
                chunk_end_ms=int(segment["end_ms"]),
                require_timestamps=ctx.config.asr_service.require_timestamps,
                require_word_timestamps=ctx.config.asr_service.require_word_timestamps,
                allow_chunk_text_fallback=ctx.config.asr_service.allow_chunk_text_fallback,
            )
        else:
            text = str(raw.get("text", ""))
            normalized = NormalizedASRTimestamps(
                source="mock",
                quality="mock",
                units=[TimestampUnit(text=text, start_ms=int(segment["start_ms"]), end_ms=int(segment["end_ms"]))],
                risk_flags=[],
            )
        asr_chunks.append(
            {
                "chunk_id": segment_id,
                "raw_response_path": ctx.paths.to_relative(raw_path),
                "timestamps": normalized,
                "confidence": confidence,
                "vad_split_reason": str(segment.get("split_reason", "")),
                "vad_risk_flags": list(segment.get("risk_flags", [])),
                "silence_before_ms": int(segment.get("silence_before_ms", 0)),
                "silence_after_ms": int(segment.get("silence_after_ms", 0)),
            }
        )

    if ctx.config.asr_chunking.enabled:
        audio_duration_ms = max((int(segment["end_ms"]) for segment in segments), default=0)
        word_chunk_payloads = build_asr_word_chunk_payloads(
            asr_chunks,
            audio_duration_ms=audio_duration_ms,
            config=ctx.config.asr_chunking,
        )
        publisher.publish_json(
            stage=StageName.ASR,
            name="asr_word_chunks",
            filename="asr_word_chunks.v1.json",
            payload={
                "schema_version": "1.0",
                "source": "asr_segments.v1",
                "chunks": word_chunk_payloads["chunks"],
            },
            done=len(segments),
            total=len(segments),
        )
        asr_chunks = word_chunk_payloads["asr_chunks"]

    profile = _effective_domain_profile(ctx)
    transcript_segments = normalize_transcript_segments(
        build_transcript_segments(asr_chunks, ctx.config.transcript_segmentation),
        profile,
    )
    transcript_segments = attach_source_normalization_suggestions(
        transcript_segments,
        _source_normalization_suggestions(ctx, transcript_segments, profile),
    )
    publisher.publish_file(
        stage=StageName.ASR,
        name="asr_segments",
        path=segment_store.path,
        status=StageStatus.RUNNING,
    )
    publisher.publish_json(
        stage=StageName.ASR,
        name="transcript",
        filename="transcript.v1.json",
        payload={
            "schema_version": "1.0",
            "provider": {
                "type": ctx.provider_mode,
                "model": "provider-asr" if ctx.provider_mode == "openai_compatible" else "mock-asr",
            },
            "segments": transcript_segments,
        },
        done=len(segments),
        total=len(segments),
    )
    publisher.publish_json(
        stage=StageName.ASR,
        name="word_timeline",
        filename="word_timeline.v1.json",
        payload={
            "schema_version": "1.0",
            "source": "transcript.v1",
            "words": build_word_timeline(transcript_segments),
        },
        done=len(segments),
        total=len(segments),
    )
    publisher.publish_json(
        stage=StageName.ASR,
        name="source_normalization",
        filename="source_normalization.v1.json",
        payload={
            "schema_version": "1.0",
            "domain_profile": profile.artifact_id,
            "segments": [
                {
                    "segment_id": segment["segment_id"],
                    "source_text_raw": segment.get("source_text_raw", segment.get("source_text", "")),
                    "source_text_normalized": segment.get("source_text_normalized", segment.get("source_text", "")),
                    "normalization_edits": segment.get("normalization_edits", []),
                    "normalization_suggestions": segment.get("normalization_suggestions", []),
                    "normalization_confidence": segment.get("normalization_confidence", 1.0),
                    "protected_spans": segment.get("protected_spans", []),
                    "risk_flags": segment.get("risk_flags", []),
                }
                for segment in transcript_segments
            ],
        },
        done=len(segments),
        total=len(segments),
    )
    _refresh_search_index_best_effort(ctx.paths.root)


def run_glossary(ctx: StageContext, *, glossary_review: bool) -> bool:
    domain = _effective_domain(ctx)
    profile = _effective_domain_profile(ctx)
    publisher = StageArtifacts(ctx.paths, ctx.store, ctx.manifest)
    transcript = ctx.artifact_json("transcript.v1.json")
    blocks = _translation_blocks(ctx, transcript["segments"])
    block_ids = [f"block_{index:06d}" for index in range(1, max(1, len(blocks)) + 1)]
    checkpoint = SegmentCheckpointStore.load_or_create(
        ctx.paths.artifact_path("glossary_blocks.v1.json"),
        stage=StageName.GLOSSARY.value,
        segment_ids=block_ids,
    )
    checkpoint.invalidate_missing_artifacts(ctx.paths.root)
    checkpoint.save()
    ctx.store.mark_stage(
        StageName.GLOSSARY,
        StageStatus.RUNNING,
        done=checkpoint.done_count,
        total=checkpoint.total_count,
    )
    ctx.store.save()
    source_segments = [str(segment["segment_id"]) for segment in transcript["segments"]]
    transcript_span_map = _protected_spans_for_segments(transcript["segments"], profile)
    protected_glossary_terms = glossary_terms_from_spans(
        [span for spans in transcript_span_map.values() for span in spans],
        source_segments=source_segments,
        locked=True,
    )
    terms: list[dict[str, object]] = []

    if ctx.provider_mode == "openai_compatible":
        concurrency = ctx.require_concurrency()
        block_terms_by_id: dict[str, list[dict[str, object]]] = {}
        pending_blocks: list[tuple[int, TranslationContextBlock]] = []
        for block_index, block in enumerate(blocks, start=1):
            block_id = block_ids[block_index - 1]
            raw_path = ctx.paths.raw_dir / "glossary" / f"{block_id}.json"
            if checkpoint.segments[block_id].status == StageStatus.COMPLETED and raw_path.exists():
                block_terms_by_id[block_id] = list(read_json(raw_path).get("terms", []))
            else:
                pending_blocks.append((block_index, block))

        def extract_terms(item: tuple[int, TranslationContextBlock]) -> tuple[Path, list[dict[str, object]]]:
            block_index, block = item
            block_id = block_ids[block_index - 1]
            raw_path = ctx.paths.raw_dir / "glossary" / f"{block_id}.json"
            block_segments = block.all_segments
            block_segment_ids = [str(segment["segment_id"]) for segment in block_segments]
            def request_segments(items: list[dict[str, object]]) -> list[object]:
                item_ids = [str(segment["segment_id"]) for segment in items]
                prompt_segments = [
                    _segment_with_protected_spans(
                        dict(segment), transcript_span_map.get(str(segment["segment_id"]), [])
                    )
                    for segment in items
                ]
                if ctx.config.llm_optimization.enabled:
                    prompt_segments = [compact_glossary_segment(segment) for segment in prompt_segments]
                try:
                    result = asyncio.run(
                    concurrency.run_llm_role(
                        "glossary",
                        lambda: _request_structured_json(
                            ctx.require_llm_executor(),
                            _glossary_system_prompt(domain, profile),
                            minified_json(
                                {
                                    "instruction": _glossary_instruction(),
                                    "domain": domain,
                                    "domain_profile": profile.artifact_id,
                                    "domain_profile_summary": profile.prompt_summary,
                                    "protected_spans": {
                                        segment_id: protected_spans_prompt(transcript_span_map.get(segment_id, []))
                                        for segment_id in item_ids
                                    },
                                    "segments": prompt_segments,
                                },
                            ),
                            _glossary_response_schema(source_segment_ids=item_ids),
                            response_name="glossary_output",
                            response_description="Glossary terms extracted from the transcript.",
                            flow="glossary",
                            unit_ids=item_ids,
                        )
                    )
                    )
                    raw = result.get("terms", [])
                    return raw if isinstance(raw, list) else []
                except LLMRequestBudgetError:
                    if len(items) == 1:
                        raise
                    midpoint = len(items) // 2
                    return [*request_segments(items[:midpoint]), *request_segments(items[midpoint:])]
                except LLMStructuredOutputError as exc:
                    return _fallback_glossary_terms_from_text(
                        exc.content,
                        block_index=block_index,
                        block_segment_ids=item_ids or source_segments,
                        glossary_review=glossary_review,
                    )

            raw_terms = request_segments([dict(segment) for segment in block_segments])
            if not isinstance(raw_terms, list):
                raw_terms = []
            block_terms: list[dict[str, object]] = []
            for term_index, term in enumerate(raw_terms, start=1):
                normalized = _normalize_glossary_term(
                    term,
                    block_index=block_index,
                    term_index=term_index,
                    block_segment_ids=block_segment_ids or source_segments,
                    glossary_review=glossary_review,
                )
                if normalized is not None:
                    block_terms.append(normalized)
            write_json_atomic(raw_path, {"schema_version": "1.0", "terms": block_terms})
            return raw_path, block_terms

        def save_completion(
            completion: TaskCompletion[tuple[int, TranslationContextBlock], tuple[Path, list[dict[str, object]]]]
        ) -> None:
            block_index, _ = completion.item
            block_id = block_ids[block_index - 1]
            if completion.error is not None:
                checkpoint.mark(block_id, StageStatus.FAILED, error=str(completion.error))
            else:
                assert completion.result is not None
                raw_path, block_terms = completion.result
                block_terms_by_id[block_id] = block_terms
                checkpoint.mark(block_id, StageStatus.COMPLETED, artifact=ctx.paths.to_relative(raw_path))
            checkpoint.save()
            ctx.store.mark_stage(
                StageName.GLOSSARY,
                StageStatus.RUNNING,
                done=checkpoint.done_count,
                total=checkpoint.total_count,
            )
            ctx.store.save()

        logger.info(
            "stage glossary provider concurrency=%s pending=%s",
            concurrency.limit_for_role("glossary"),
            len(pending_blocks),
        )
        try:
            run_bounded(
                pending_blocks,
                extract_terms,
                max_workers=concurrency.limit_for_role("glossary"),
                on_completion=save_completion,
                check_pause=ctx.check_pause,
            )
        except LLMRequestBudgetError:
            glossary_path = ctx.paths.artifact_path("glossary.draft.json")
            write_json_atomic(
                glossary_path,
                {
                    "schema_version": "1.0",
                    "domain": domain,
                    "domain_profile": profile.artifact_id,
                    "status": "draft",
                    "review_reason": "llm_request_budget_exceeded",
                    "terms": protected_glossary_terms,
                },
            )
            publisher.publish_file(
                stage=StageName.GLOSSARY,
                name="glossary_draft",
                path=glossary_path,
                status=StageStatus.WAITING_REVIEW,
            )
            return True
        for block_id in block_ids:
            terms = _merge_glossary_terms(terms, block_terms_by_id.get(block_id, []))
        terms = _merge_glossary_terms(protected_glossary_terms, terms)
    else:
        block_id = block_ids[0]
        raw_path = ctx.paths.raw_dir / "glossary" / f"{block_id}.json"
        terms = [{
            "term_id": "term_0001",
            "original": "vertical slice",
            "vietnamese": "lát cắt dọc",
            "category": "phrase",
            "locked": not glossary_review,
            "source_segments": source_segments,
            "notes": "Mock glossary entry.",
        }]
        terms = _merge_glossary_terms(protected_glossary_terms, terms)
        if checkpoint.segments[block_id].status != StageStatus.COMPLETED or not raw_path.exists():
            write_json_atomic(raw_path, {"schema_version": "1.0", "terms": terms})
            checkpoint.mark(block_id, StageStatus.COMPLETED, artifact=ctx.paths.to_relative(raw_path))
            checkpoint.save()

    publisher.publish_file(
        stage=StageName.GLOSSARY,
        name="glossary_blocks",
        path=checkpoint.path,
        status=StageStatus.RUNNING,
        done=checkpoint.done_count,
        total=checkpoint.total_count,
    )
    filename = "glossary.draft.json" if glossary_review else "glossary.locked.json"
    glossary_path = ctx.paths.artifact_path(filename)
    write_json_atomic(
        glossary_path,
        {
            "schema_version": "1.0",
            "domain": domain,
            "domain_profile": profile.artifact_id,
            "status": "draft" if glossary_review else "locked",
            "terms": terms,
        },
    )
    if ctx.provider_mode == "openai_compatible" and ctx.config.translation.auto_job_summary:
        try:
            summary_payload = generate_llm_job_summary(
                ctx.paths.root,
                ctx.require_llm_executor(),
                domain=domain,
                video_title=ctx.store.state.video_title,
            )
            metadata_updates: dict[str, object] = {
                "auto_title_vi": summary_payload.get("auto_title_vi"),
                "content_summary": summary_payload.get("content_summary"),
                "keywords": summary_payload.get("keywords"),
            }
            auto_vi = summary_payload.get("auto_title_vi")
            current_name = ctx.store.state.video_title or Path(ctx.store.state.input_file).name
            if (
                auto_vi
                and ctx.store.state.title_source != JobTitleSource.USER.value
                and is_generic_video_name(current_name)
            ):
                metadata_updates["video_title"] = auto_vi
                metadata_updates["title_source"] = JobTitleSource.AUTO.value
                sync_job_title_file(ctx.paths.root, str(auto_vi))
            ctx.store.update_metadata(**metadata_updates)
            ctx.store.save()
        except Exception as exc:
            logger.warning("auto job summary failed (non-fatal): %s", exc)
    _refresh_search_index_best_effort(ctx.paths.root)
    if glossary_review:
        publisher.publish_file(
            stage=StageName.GLOSSARY,
            name="glossary_draft",
            path=glossary_path,
            status=StageStatus.WAITING_REVIEW,
        )
        return True
    publisher.publish_file(stage=StageName.GLOSSARY, name="glossary", path=glossary_path)
    return False


def _source_plan_input_checksum(transcript: dict[str, object], ctx: StageContext) -> str:
    boundary_model = ctx.config.resolve_stage_model("boundary")
    payload = {
        "planner_version": PLANNER_VERSION,
        "segments": transcript.get("segments", []),
        "dubbing_cues": vars(ctx.config.dubbing_cues),
        "provider_mode": ctx.provider_mode,
        "llm": {
            "provider": boundary_model.provider,
            "base_url": boundary_model.base_url,
            "model": boundary_model.model,
        },
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _load_persisted_source_plan(
    ctx: StageContext,
    expected_input_checksum: str,
) -> list[dict[str, object]] | None:
    path = ctx.paths.artifact_path("source_sentences.v2.json")
    if not path.exists():
        return None
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or str(payload.get("planner_version", "")) != PLANNER_VERSION:
        return None
    stored_input_checksum = str(payload.get("input_checksum", "")).strip()
    if stored_input_checksum and stored_input_checksum != expected_input_checksum:
        return None
    if not stored_input_checksum and not (
        ctx.store.state.status == JobStatus.WAITING_REVIEW
        and ctx.store.state.current_stage == StageName.TRANSLATION
    ):
        return None
    semantic_units = payload.get("semantic_units")
    if not isinstance(semantic_units, list) or not all(isinstance(unit, dict) for unit in semantic_units):
        return None
    stored_semantic_checksum = str(payload.get("semantic_unit_checksum", "")).strip()
    if stored_semantic_checksum and stored_semantic_checksum != _semantic_unit_checksum(semantic_units):
        return None
    return deepcopy(semantic_units)


def _stable_checksum(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _semantic_validation_identity(
    source: dict[str, object],
    translated: dict[str, object],
    glossary_terms: list[dict[str, object]],
    ctx: StageContext,
) -> dict[str, str]:
    unit_id = str(source["segment_id"])
    relevant_terms = relevant_glossary_terms(
        glossary_terms,
        targets=[source],
        protected_spans_by_id={
            unit_id: [
                dict(item)
                for item in source.get("protected_spans", [])
                if isinstance(item, dict)
            ]
        },
    )
    identity = {
        "source_checksum": _stable_checksum({
            "semantic_unit_id": unit_id,
            "source_text": source.get("source_text", ""),
            "duration_ms": source.get("duration_ms", 0),
            "risk_flags": source.get("risk_flags", []),
            "boundary_type": source.get("boundary_type", ""),
            "protected_spans": source.get("protected_spans", []),
        }),
        "translation_checksum": _stable_checksum({
            "display_text": translated.get("display_text", ""),
            "spoken_text": translated.get("spoken_text", ""),
            "used_terms": translated.get("used_terms", []),
        }),
        "glossary_checksum": _stable_checksum(relevant_terms),
        "model": ctx.config.resolve_stage_model("semantic_gate").model,
        "prompt_version": SEMANTIC_POLICY_VERSION,
        "validator_version": "translation-validator-v2",
    }
    return {**identity, "checksum": _stable_checksum(identity)}


def _load_semantic_validation_entries(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return {}
    entries = payload.get("entries", {})
    if not isinstance(entries, dict):
        return {}
    return {
        str(unit_id): dict(entry)
        for unit_id, entry in entries.items()
        if isinstance(entry, dict)
    }


def _save_semantic_validation_entries(
    path: Path,
    entries: dict[str, dict[str, object]],
) -> None:
    write_json_atomic(
        path,
        {
            "schema_version": "1.0",
            "semantic_policy_version": SEMANTIC_POLICY_VERSION,
            "entries": {unit_id: entries[unit_id] for unit_id in sorted(entries)},
        },
    )


def _semantic_raw_path(ctx: StageContext, unit_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", unit_id)
    return ctx.paths.raw_dir / "semantic_validation" / f"{safe_id}.json"


def run_translation(ctx: StageContext, *, total_duration_ms: int | None = None) -> bool:
    domain = _effective_domain(ctx)
    profile = _effective_domain_profile(ctx)
    transcript = ctx.artifact_json("transcript.v1.json")
    glossary = ctx.artifact_json("glossary.locked.json")
    publisher = StageArtifacts(ctx.paths, ctx.store, ctx.manifest)
    cue_config = ctx.config.dubbing_cues
    planner_input_checksum = _source_plan_input_checksum(transcript, ctx)
    source_sentences = _load_persisted_source_plan(ctx, planner_input_checksum)
    if source_sentences is None:
        source_sentences = build_source_sentences(
            transcript["segments"],
            max_duration_ms=cue_config.max_duration_ms,
            boundary_selector=_boundary_selector(ctx),
        ) or list(transcript["segments"])
    cues = build_dubbing_cues(
        source_sentences,
        target_duration_ms=cue_config.target_duration_ms,
        min_duration_ms=cue_config.min_duration_ms,
        max_duration_ms=cue_config.max_duration_ms,
    )
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="source_sentences",
        filename="source_sentences.v2.json",
        payload={
            "schema_version": "2.0",
            "planner_version": PLANNER_VERSION,
            "input_checksum": planner_input_checksum,
            "semantic_unit_checksum": _semantic_unit_checksum(source_sentences),
            "semantic_units": source_sentences,
            "sentences": source_sentences,
        },
        version=2,
        schema_version="2.0",
        status=StageStatus.RUNNING,
        done=len(source_sentences),
        total=len(source_sentences),
    )
    write_json_atomic(
        ctx.paths.artifact_path("source_sentences.v1.json"),
        {"schema_version": "1.0", "sentences": source_sentences},
    )
    transcript_by_id = {str(segment["segment_id"]): segment for segment in transcript["segments"]}
    semantic_segments: list[dict[str, object]] = []
    semantic_protected_spans: dict[str, list[ProtectedSpan]] = {}
    for unit in source_sentences:
        semantic_unit_id = str(unit.get("semantic_unit_id") or unit["segment_id"])
        parents = [transcript_by_id[parent_id] for parent_id in unit["parent_segment_ids"] if parent_id in transcript_by_id]
        unit["source_text_raw"] = str(unit.get("source_text_raw", "")).strip() or " ".join(
            str(parent.get("source_text_raw", parent.get("source_text", ""))).strip()
            for parent in parents
        ).strip() or str(unit.get("source_text", ""))
        normalization_edits = [
            edit
            for parent in parents
            for edit in parent.get("normalization_edits", [])
            if _normalization_item_applies_to_cue(edit, unit)
        ]
        normalization_suggestions = [
            suggestion
            for parent in parents
            for suggestion in parent.get("normalization_suggestions", [])
            if _normalization_item_applies_to_cue(suggestion, unit)
        ]
        normalization_confidences = [float(parent.get("normalization_confidence", 1.0)) for parent in parents] or [1.0]
        unit["normalization_edits"] = normalization_edits
        unit["normalization_suggestions"] = normalization_suggestions
        unit["normalization_confidence"] = min(normalization_confidences)
        unit["risk_flags"] = list(dict.fromkeys([
            *list(unit.get("risk_flags", [])),
            *(flag for parent in parents for flag in parent.get("risk_flags", [])),
        ]))
        spans = detect_protected_spans(str(unit.get("source_text", "")), profile)
        semantic_protected_spans[semantic_unit_id] = spans
        unit["protected_spans"] = [span.to_dict() for span in spans]
        unit_budget = compute_syllable_budget(int(unit["duration_ms"]))
        semantic_segments.append(
            {
                "segment_id": semantic_unit_id,
                "semantic_unit_id": semantic_unit_id,
                "source_text": unit["source_text"],
                "start_ms": unit["start_ms"],
                "end_ms": unit["end_ms"],
                "duration_ms": unit["duration_ms"],
                "target_syllables": unit_budget.target_syllables,
                "max_syllables": unit_budget.max_syllables,
                "parent_segment_ids": unit["parent_segment_ids"],
                "source_text_raw": unit["source_text_raw"],
                "normalization_edits": unit["normalization_edits"],
                "normalization_suggestions": unit["normalization_suggestions"],
                "normalization_confidence": unit["normalization_confidence"],
                "risk_flags": unit["risk_flags"],
                "boundary_type": unit.get("boundary_type"),
                "boundary_confidence": unit.get("boundary_confidence"),
                "protected_spans": [span.to_dict() for span in spans],
            }
        )
    enriched_unit_by_id = {str(unit["segment_id"]): unit for unit in semantic_segments}
    for cue in cues:
        child_units = [
            enriched_unit_by_id[str(unit_id)]
            for unit_id in cue.get("semantic_unit_ids", [])
            if str(unit_id) in enriched_unit_by_id
        ]
        cue["normalization_edits"] = [
            edit for unit in child_units for edit in unit.get("normalization_edits", [])
        ]
        cue["normalization_suggestions"] = [
            suggestion for unit in child_units for suggestion in unit.get("normalization_suggestions", [])
        ]
        cue["normalization_confidence"] = min(
            [float(unit.get("normalization_confidence", 1.0)) for unit in child_units] or [1.0]
        )
        cue["risk_flags"] = list(dict.fromkeys([
            *list(cue.get("risk_flags", [])),
            *(str(flag) for unit in child_units for flag in unit.get("risk_flags", [])),
        ]))
    review_locked = _load_review_locked(ctx)
    locked_translation_overrides = _locked_review_overrides_by_cue_id(review_locked, cues, domain_profile=profile.artifact_id)
    blocks = _translation_blocks(ctx, semantic_segments)
    block_ids = [f"block_{index:06d}" for index in range(1, len(blocks) + 1)]
    translation_input_checksum = _translation_input_checksum(
        semantic_segments,
        glossary["terms"],
        ctx,
        domain_profile=profile.artifact_id,
    )
    legacy_translation_input_checksum = _translation_input_checksum(
        semantic_segments,
        glossary["terms"],
        ctx,
        domain_profile=profile.artifact_id,
        include_contract_versions=False,
    )
    checkpoint_path = ctx.paths.artifact_path("translation_blocks.v1.json")
    previous_checkpoint = SegmentCheckpointStore.load(checkpoint_path) if checkpoint_path.exists() else None
    checkpoint = SegmentCheckpointStore.load_or_create(
        checkpoint_path,
        stage=StageName.TRANSLATION.value,
        segment_ids=block_ids,
        planner_version=PLANNER_VERSION,
        input_checksum=translation_input_checksum,
        semantic_unit_checksum=_semantic_unit_checksum(source_sentences),
    )
    if (
        previous_checkpoint is not None
        and previous_checkpoint.stage == StageName.TRANSLATION.value
        and previous_checkpoint.planner_version == PLANNER_VERSION
        and previous_checkpoint.semantic_unit_checksum == _semantic_unit_checksum(source_sentences)
        and previous_checkpoint.input_checksum == legacy_translation_input_checksum
    ):
        for block_id in block_ids:
            previous = previous_checkpoint.segments.get(block_id)
            if previous is not None and previous.status == StageStatus.COMPLETED:
                checkpoint.segments[block_id] = previous
    checkpoint.invalidate_missing_artifacts(ctx.paths.root)
    checkpoint.save()
    ctx.store.mark_stage(
        StageName.TRANSLATION,
        StageStatus.RUNNING,
        done=checkpoint.done_count,
        total=checkpoint.total_count,
    )
    ctx.store.save()
    provider_translations: dict[str, dict] = {}

    block_results: dict[str, dict[str, object]] = {}
    pending_blocks: list[tuple[int, TranslationContextBlock]] = []
    for block_index, block in enumerate(blocks, start=1):
        block_id = block_ids[block_index - 1]
        raw_path = ctx.paths.raw_dir / "translation" / f"{block_id}.json"
        if checkpoint.segments[block_id].status == StageStatus.COMPLETED and raw_path.exists():
            target_ids = [str(segment["segment_id"]) for segment in block.target_segments]
            try:
                stored_block = canonicalize_translation_response(
                    read_json(raw_path), target_segment_ids=target_ids
                )
                stored_errors = schema_errors(
                    {"segments": stored_block.get("segments", [])},
                    _translation_response_schema(
                        target_segment_ids=target_ids,
                        generate_spoken_text=ctx.config.translation.generate_spoken_text,
                    ),
                )
                if stored_errors:
                    raise TranslationResponseContractError("; ".join(stored_errors[:5]))
                block_results[block_id] = stored_block
            except TranslationResponseContractError:
                checkpoint.mark(block_id, StageStatus.PENDING)
                pending_blocks.append((block_index, block))
        else:
            pending_blocks.append((block_index, block))
    checkpoint.save()

    if ctx.provider_mode == "openai_compatible":
        concurrency = ctx.require_concurrency()
        translation_backend = ctx.require_translation_backend()

        def translate_block(item: tuple[int, TranslationContextBlock]) -> tuple[Path, dict[str, object]]:
            block_index, block = item
            block_id = block_ids[block_index - 1]
            raw_path = ctx.paths.raw_dir / "translation" / f"{block_id}.json"
            block_result = translation_backend.translate_block(
                TranslationBlockRequest(
                    block_id=block_id,
                    domain=domain,
                    profile=profile,
                    block=block,
                    glossary_terms=list(glossary["terms"]),
                    semantic_protected_spans=semantic_protected_spans,
                    locked_overrides=locked_translation_overrides,
                    generate_spoken_text=ctx.config.translation.generate_spoken_text,
                ),
                ctx=ctx,
            )
            write_json_atomic(raw_path, block_result)
            return raw_path, block_result

        def save_completion(
            completion: TaskCompletion[tuple[int, TranslationContextBlock], tuple[Path, dict[str, object]]]
        ) -> None:
            block_index, _ = completion.item
            block_id = block_ids[block_index - 1]
            if completion.error is not None:
                checkpoint.mark(block_id, StageStatus.FAILED, error=str(completion.error))
            else:
                assert completion.result is not None
                raw_path, block_result = completion.result
                block_results[block_id] = block_result
                checkpoint.mark(block_id, StageStatus.COMPLETED, artifact=ctx.paths.to_relative(raw_path))
            checkpoint.save()
            ctx.store.mark_stage(
                StageName.TRANSLATION,
                StageStatus.RUNNING,
                done=checkpoint.done_count,
                total=checkpoint.total_count,
            )
            ctx.store.save()

        logger.info(
            "stage translation provider concurrency=%s pending=%s",
            concurrency.limit_for_role("translation"),
            len(pending_blocks),
        )
        try:
            run_bounded(
                pending_blocks,
                translate_block,
                max_workers=concurrency.limit_for_role("translation"),
                on_completion=save_completion,
                check_pause=ctx.check_pause,
            )
        except TranslationProtectedSpanManualReviewRequired as exc:
            _publish_translation_error_review_required(
                publisher,
                profile=profile,
                cues=cues,
                review_item=exc.review_item,
                done=checkpoint.done_count,
                total=checkpoint.total_count,
            )
            return True
        except LLMRequestBudgetError as exc:
            unit_id = exc.unit_ids[0] if exc.unit_ids else str(semantic_segments[0]["segment_id"])
            source = enriched_unit_by_id.get(unit_id, semantic_segments[0])
            review_item = _translation_error_review_item(
                source,
                {},
                errors=[str(exc)],
                protected_spans=semantic_protected_spans.get(unit_id, []),
            )
            review_item["reason"] = "llm_request_budget_review_required"
            review_item["risk_flags"] = list(dict.fromkeys([
                *list(review_item.get("risk_flags", [])),
                "llm_request_budget_exceeded",
            ]))
            _publish_translation_error_review_required(
                publisher,
                profile=profile,
                cues=cues,
                review_item=review_item,
                done=checkpoint.done_count,
                total=checkpoint.total_count,
            )
            return True
    else:
        for block_index, block in pending_blocks:
            block_id = block_ids[block_index - 1]
            raw_path = ctx.paths.raw_dir / "translation" / f"{block_id}.json"
            block_result = {
                "schema_version": "1.0",
                "segments": [
                    {
                        "segment_id": source["segment_id"],
                        "vi_text": f"Đây là lát cắt dọc thuyết minh tiếng Việt mẫu cho {source['segment_id']}.",
                        "spoken_text": normalize_spoken_text(
                            f"Đây là lát cắt dọc thuyết minh tiếng Việt mẫu cho {source['segment_id']}.",
                            semantic_protected_spans.get(str(source["segment_id"]), []),
                        ),
                        "used_terms": ["vertical slice"],
                        "length_ratio": 1.0,
                        "translation_warnings": [],
                    }
                    for source in block.target_segments
                ],
            }
            write_json_atomic(raw_path, block_result)
            checkpoint.mark(block_id, StageStatus.COMPLETED, artifact=ctx.paths.to_relative(raw_path))
            checkpoint.save()
            block_results[block_id] = block_result

    for block_id in block_ids:
        block_result = block_results[block_id]
        for item in block_result.get("segments", []):
            provider_translations[str(item["segment_id"])] = item

    translation_mode = ctx.config.resolve_stage_model(LLMRole.TRANSLATION.value).mode
    translated_units: list[dict[str, object]] = []
    for source in semantic_segments:
        provider_segment = provider_translations.get(str(source["segment_id"]), {})
        display_text = str(provider_segment.get("display_text") or provider_segment.get("vi_text") or "")
        candidate = {
            "segment_id": source["segment_id"],
            "semantic_unit_id": source["segment_id"],
            "source_text": source["source_text"],
            "vi_text": display_text,
            "display_text": display_text,
            "spoken_text": "",
            "protected_spans": source.get("protected_spans", []),
            "used_terms": provider_segment.get("used_terms", []),
            "length_ratio": provider_segment.get("length_ratio", 1.0),
            "translation_warnings": provider_segment.get("translation_warnings", []),
        }
        compressed = compress_segment_translation(candidate, glossary["terms"], max_length_ratio=3.0)
        candidate["vi_text"] = compressed.vi_text
        candidate["display_text"] = compressed.vi_text
        if ctx.config.translation.generate_spoken_text and translation_mode != TranslationMode.MT_PLAIN.value:
            candidate["spoken_text"] = re.sub(r"\s+", " ", str(provider_segment.get("spoken_text") or "")).strip()
        else:
            candidate["spoken_text"] = normalize_spoken_text(
                str(candidate["display_text"]),
                semantic_protected_spans.get(str(source["segment_id"]), []),
            )
        candidate["translation_warnings"] = list(candidate["translation_warnings"]) + compressed.warnings
        translated_units.append(candidate)

    _trim_repeated_boundary_prefixes(translated_units, semantic_protected_spans, semantic_segments)

    semantic_source_by_id = {str(item["segment_id"]): item for item in semantic_segments}
    report_payload_by_id: dict[str, dict[str, object]] = {}
    gate_candidates: list[tuple[int, dict[str, object], dict[str, object]]] = []
    semantic_checkpoint_path = ctx.paths.artifact_path("semantic_validation.checkpoints.v1.json")
    semantic_checkpoint_entries = _load_semantic_validation_entries(semantic_checkpoint_path)
    for index, translated_unit in enumerate(translated_units):
        unit_id = str(translated_unit["segment_id"])
        report = validate_semantic_unit(
            semantic_source_by_id[unit_id],
            translated_unit,
            glossary["terms"],
            protected_spans=[span.to_dict() for span in semantic_protected_spans.get(unit_id, [])],
        )
        if (
            ctx.provider_mode == "openai_compatible"
            and report.gate_required
            and semantic_source_by_id[unit_id].get("boundary_type") != "manual"
            and hasattr(llm_for_role(ctx.require_provider_bundle(), LLMRole.SEMANTIC_GATE.value), "complete_structured_json")
        ):
            gate_candidates.append((index, semantic_source_by_id[unit_id], dict(translated_unit)))
        else:
            report_payload_by_id[unit_id] = report.to_dict()

    if not semantic_checkpoint_entries:
        prior_translated_path = ctx.paths.artifact_path("translated.v3.json")
        if prior_translated_path.exists():
            try:
                prior_payload = read_json(prior_translated_path)
            except (OSError, ValueError, TypeError):
                prior_payload = {}
            if str(prior_payload.get("input_checksum", "")) == translation_input_checksum:
                prior_units = {
                    str(item.get("segment_id", "")): item
                    for item in prior_payload.get("semantic_units", [])
                    if isinstance(item, dict)
                }
                for index, source, translated_unit in gate_candidates:
                    unit_id = str(source["segment_id"])
                    prior = prior_units.get(unit_id)
                    if not isinstance(prior, dict) or not isinstance(prior.get("semantic_validation"), dict):
                        continue
                    identity = _semantic_validation_identity(source, translated_unit, glossary["terms"], ctx)
                    semantic_checkpoint_entries[unit_id] = {
                        **identity,
                        "final_translation": prior,
                        "report": prior["semantic_validation"],
                        "hydrated_from": "translated.v3.json",
                    }
                if semantic_checkpoint_entries:
                    _save_semantic_validation_entries(semantic_checkpoint_path, semantic_checkpoint_entries)

    pending_gate_candidates: list[tuple[int, dict[str, object], dict[str, object]]] = []
    for index, source, translated_unit in gate_candidates:
        unit_id = str(translated_unit["segment_id"])
        identity = _semantic_validation_identity(source, translated_unit, glossary["terms"], ctx)
        prior = semantic_checkpoint_entries.get(unit_id, {})
        if (
            prior.get("checksum") == identity["checksum"]
            and isinstance(prior.get("final_translation"), dict)
            and isinstance(prior.get("report"), dict)
        ):
            translated_units[index] = dict(prior["final_translation"])
            report_payload_by_id[unit_id] = dict(prior["report"])
        else:
            pending_gate_candidates.append((index, source, translated_unit))

    def finish_gate_translation(
        item: tuple[int, dict[str, object], dict[str, object]],
        initial_gate: dict[str, object] | None,
        *,
        initial_mode: str,
    ) -> tuple[int, dict[str, object], dict[str, object]]:
        index, source, translated_unit = item
        unit_id = str(translated_unit["segment_id"])
        gate_attempts: list[dict[str, object]] = []
        for attempt in range(2):
            try:
                gate = initial_gate if attempt == 0 and initial_gate is not None else _run_translation_semantic_gate(
                    ctx, source, translated_unit
                )
            except (LLMStructuredOutputError, ValueError, TypeError, KeyError) as exc:
                gate = {"accepted": False, "error": str(exc), "judge": "llm"}
            gate = {**gate, "request_mode": initial_mode if attempt == 0 else "individual_retry"}
            gate_attempts.append(gate)
            if gate.get("accepted"):
                break
            if attempt == 0:
                try:
                    translated_unit = _retry_semantic_unit_translation(
                        ctx,
                        domain=domain,
                        profile=profile,
                        source=source,
                        glossary_terms=glossary["terms"],
                        protected_spans=semantic_protected_spans.get(unit_id, []),
                    )
                except (LLMStructuredOutputError, ValueError, TypeError, KeyError) as exc:
                    gate_attempts.append({
                        "accepted": False,
                        "retry_error": str(exc),
                        "judge": "translation_retry",
                    })
                    break
        final_report = validate_semantic_unit(
            source,
            translated_unit,
            glossary["terms"],
            protected_spans=[span.to_dict() for span in semantic_protected_spans.get(unit_id, [])],
        )
        report_payload = final_report.to_dict()
        accepted = bool(gate_attempts[-1].get("accepted"))
        report_payload["gate_provenance"] = {"attempts": gate_attempts, "accepted": accepted}
        if not accepted:
            report_payload["valid"] = False
            report_payload["errors"] = [
                *list(report_payload.get("errors", [])),
                "translation_semantic_gate_failed",
            ]
        identity = _semantic_validation_identity(source, item[2], glossary["terms"], ctx)
        entry = {
            **identity,
            "final_translation": translated_unit,
            "report": report_payload,
        }
        semantic_checkpoint_entries[unit_id] = entry
        write_json_atomic(_semantic_raw_path(ctx, unit_id), {"schema_version": "1.0", **entry})
        _save_semantic_validation_entries(semantic_checkpoint_path, semantic_checkpoint_entries)
        return index, translated_unit, report_payload

    if pending_gate_candidates and not ctx.config.llm_optimization.enabled:
        logger.info("translation semantic-gate mode=individual units=%s", len(pending_gate_candidates))
        for item in pending_gate_candidates:
            index, translated_unit, report_payload = finish_gate_translation(
                item, None, initial_mode="individual"
            )
            translated_units[index] = translated_unit
            report_payload_by_id[str(translated_unit["segment_id"])] = report_payload
    elif pending_gate_candidates:
        logger.info(
            "translation semantic-gate batch_size=%s units=%s",
            ctx.config.llm_optimization.semantic_gate_batch_size,
            len(pending_gate_candidates),
        )
        for batch in chunks(
            pending_gate_candidates,
            ctx.config.llm_optimization.semantic_gate_batch_size,
        ):
            batch_items = [
                {"source": source, "translated": translated}
                for _, source, translated in batch
            ]
            try:
                batch_decisions, fallback_ids = _run_translation_semantic_gate_batch(ctx, batch_items)
            except (LLMStructuredOutputError, ValueError, TypeError, KeyError):
                batch_decisions = {}
                fallback_ids = [str(source["segment_id"]) for _, source, _ in batch]
            for item in batch:
                unit_id = str(item[1]["segment_id"])
                initial_gate = batch_decisions.get(unit_id)
                index, translated_unit, report_payload = finish_gate_translation(
                    item,
                    initial_gate,
                    initial_mode="individual_fallback" if unit_id in fallback_ids else "batch",
                )
                translated_units[index] = translated_unit
                report_payload_by_id[str(translated_unit["segment_id"])] = report_payload

    gate_candidate_ids = {str(source["segment_id"]) for _, source, _ in gate_candidates}
    current_unit_ids: list[str] = []
    for translated_unit in translated_units:
        unit_id = str(translated_unit["segment_id"])
        current_unit_ids.append(unit_id)
        if unit_id in gate_candidate_ids and unit_id in semantic_checkpoint_entries:
            continue
        source = semantic_source_by_id[unit_id]
        identity = _semantic_validation_identity(source, translated_unit, glossary["terms"], ctx)
        semantic_checkpoint_entries[unit_id] = {
            **identity,
            "final_translation": translated_unit,
            "report": report_payload_by_id[unit_id],
        }
    semantic_checkpoint_entries = {
        unit_id: semantic_checkpoint_entries[unit_id]
        for unit_id in current_unit_ids
        if unit_id in semantic_checkpoint_entries
    }
    _save_semantic_validation_entries(semantic_checkpoint_path, semantic_checkpoint_entries)
    for unit_id in current_unit_ids:
        write_json_atomic(
            _semantic_raw_path(ctx, unit_id),
            {"schema_version": "1.0", **semantic_checkpoint_entries[unit_id]},
        )

    semantic_validation_reports: list[dict[str, object]] = []
    for translated_unit in translated_units:
        unit_id = str(translated_unit["segment_id"])
        report_payload = report_payload_by_id[unit_id]
        translated_unit["semantic_validation"] = report_payload
        semantic_validation_reports.append(report_payload)
        if not bool(report_payload["valid"]):
            translated_unit["translation_warnings"] = list(dict.fromkeys([
                *list(translated_unit.get("translation_warnings", [])),
                "semantic_validation_failed",
            ]))
    validation = validate_translations(
        semantic_segments,
        translated_units,
        glossary["terms"],
        max_length_ratio=3.0,
        protected_spans_by_segment={
            segment_id: [span.to_dict() for span in spans]
            for segment_id, spans in semantic_protected_spans.items()
        },
    )
    protected_span_validation_errors: dict[str, list[str]] = {
        str(warning.get("segment_id", "")): [str(error) for error in warning.get("errors", [])]
        for warning in validation.warnings
        if warning.get("warning") == "translation_protected_span_violation"
    }
    translated_by_unit = {str(item["segment_id"]): item for item in translated_units}
    for cue in cues:
        cue_id = str(cue["cue_id"])
        children = [translated_by_unit[unit_id] for unit_id in cue.get("semantic_unit_ids", [])]
        cue["translated_text"] = " ".join(str(item["display_text"]).strip() for item in children).strip()
        cue["display_text"] = cue["translated_text"]
        cue["spoken_text"] = " ".join(str(item["spoken_text"]).strip() for item in children).strip()
        cue["protected_spans"] = [span for item in children for span in item.get("protected_spans", [])]
        cue["used_terms"] = list(dict.fromkeys(term for item in children for term in item.get("used_terms", [])))
        cue["translation_warnings"] = list(dict.fromkeys(warning for item in children for warning in item.get("translation_warnings", [])))
        cue["semantic_validation"] = [item.get("semantic_validation") for item in children]
        if any(not bool((item.get("semantic_validation") or {}).get("valid", False)) for item in children):
            cue["risk_flags"] = list(dict.fromkeys([
                *list(cue.get("risk_flags", [])),
                "semantic_validation_failed",
            ]))
        protected_errors = [
            error for unit_id in cue.get("semantic_unit_ids", [])
            for error in protected_span_validation_errors.get(str(unit_id), [])
        ]
        if protected_errors:
            cue["translation_protected_span_errors"] = protected_errors
            cue["risk_flags"] = list(dict.fromkeys([
                *list(cue.get("risk_flags", [])),
                "translation_protected_span_violation",
            ]))
        if ctx.config.translation.generate_spoken_text and not protected_errors:
            spoken_errors = _translation_spoken_text_errors(
                str(cue["display_text"]),
                str(cue["spoken_text"]),
                [
                    ProtectedSpan(**{**span, "forbidden": tuple(span.get("forbidden", []))})
                    for span in cue.get("protected_spans", [])
                    if isinstance(span, dict)
                ],
            )
            if spoken_errors:
                cue["translation_spoken_text_errors"] = spoken_errors
                cue["risk_flags"] = list(dict.fromkeys([
                    *list(cue.get("risk_flags", [])),
                    "translation_spoken_text_invalid",
                ]))

    if ctx.provider_mode == "openai_compatible":
        _annotate_tts_timing_risks(
            cues,
            max_speedup_ratio=ctx.config.tts_service.max_speedup_ratio,
        )

    if review_locked:
        _apply_review_locked(cues, review_locked, domain_profile=profile.artifact_id)

    translated_segments: list[dict[str, object]] = []
    seen_segment_cues: set[str] = set()
    for source in transcript["segments"]:
        parent_id = str(source["segment_id"])
        children = [cue for cue in cues if parent_id in cue["parent_segment_ids"]]
        unique_children = [cue for cue in children if str(cue["cue_id"]) not in seen_segment_cues]
        segment_children = unique_children or children
        seen_segment_cues.update(str(cue["cue_id"]) for cue in segment_children)
        translated_segments.append({
            "segment_id": parent_id,
            "source_text": source["source_text"],
            "source_text_raw": source.get("source_text_raw", source["source_text"]),
            "vi_text": " ".join(str(cue["display_text"]).strip() for cue in segment_children).strip(),
            "display_text": " ".join(str(cue["display_text"]).strip() for cue in segment_children).strip(),
            "spoken_text": " ".join(str(cue["spoken_text"]).strip() for cue in segment_children).strip(),
            "protected_spans": [span for cue in segment_children for span in cue.get("protected_spans", [])],
            "used_terms": list(dict.fromkeys(term for cue in segment_children for term in cue.get("used_terms", []))),
            "length_ratio": 1.0,
            "translation_warnings": list(dict.fromkeys(warning for cue in segment_children for warning in cue.get("translation_warnings", []))),
        })
    review_items = [] if ctx.provider_mode == "mock" else _review_required_items(cues)
    publisher.publish_file(
        stage=StageName.TRANSLATION,
        name="translation_blocks",
        path=checkpoint.path,
        status=StageStatus.RUNNING,
        done=checkpoint.done_count,
        total=checkpoint.total_count,
    )
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="dubbing_cues",
        filename="dubbing_cues.v3.json",
        payload={
            "schema_version": "3.0",
            "planner_version": PLANNER_VERSION,
            "input_checksum": translation_input_checksum,
            "semantic_unit_checksum": _semantic_unit_checksum(source_sentences),
            "domain_profile": profile.artifact_id,
            "cues": [_dubbing_cue_v2(cue) for cue in cues],
        },
        version=3,
        schema_version="3.0",
        status=StageStatus.RUNNING,
        done=len(cues),
        total=len(cues),
    )
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="speech_timeline",
        filename="speech_timeline.v1.json",
        payload=build_speech_timeline(
            cues,
            source_segments=transcript["segments"],
            total_duration_ms=total_duration_ms,
        ),
        status=StageStatus.RUNNING,
        done=len(cues),
        total=len(cues),
    )
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="translated",
        filename="translated.v3.json",
        payload={
            "schema_version": "3.0",
            "planner_version": PLANNER_VERSION,
            "input_checksum": translation_input_checksum,
            "semantic_unit_checksum": _semantic_unit_checksum(source_sentences),
            "domain_profile": profile.artifact_id,
            "segments": [_translated_segment_v2(segment) for segment in translated_segments],
            "semantic_units": translated_units,
            "semantic_validation": semantic_validation_reports,
            "validation_warnings": validation.warnings,
        },
        version=3,
        schema_version="3.0",
        done=len(cues),
        total=len(cues),
    )
    # Compatibility snapshots are retained for readers that have not migrated;
    # the pipeline itself resumes only from v3 plus planner/checksum metadata.
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="dubbing_cues",
        filename="dubbing_cues.v2.json",
        payload={"schema_version": "2.0", "domain_profile": profile.artifact_id, "cues": [_dubbing_cue_v2(cue) for cue in cues]},
        version=2,
        schema_version="2.0",
        status=StageStatus.RUNNING,
    )
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="translated",
        filename="translated.v2.json",
        payload={
            "schema_version": "2.0",
            "domain_profile": profile.artifact_id,
            "segments": [_translated_segment_v2(segment) for segment in translated_segments],
            "validation_warnings": validation.warnings,
        },
        version=2,
        schema_version="2.0",
    )
    _refresh_search_index_best_effort(ctx.paths.root)
    if review_items:
        publisher.publish_json(
            stage=StageName.TRANSLATION,
            name="review_required",
            filename="review.required.json",
            payload={
                "schema_version": "1.0",
                "domain_profile": profile.artifact_id,
                "cue_set_checksum": _review_cue_set_checksum(cues),
                "status": "required",
                "review_scope": "high_risk_cues",
                "cues": review_items,
            },
            status=StageStatus.WAITING_REVIEW,
            done=0,
            total=len(review_items),
        )
        return True
    return False


def _normalization_item_applies_to_cue(item: object, cue: dict[str, object]) -> bool:
    if not isinstance(item, dict):
        return False
    original = str(item.get("original", "")).strip().casefold()
    normalized = str(item.get("normalized") or item.get("suggested_normalized") or "").strip().casefold()
    if not original and not normalized:
        return True
    raw_text = str(cue.get("source_text_raw", "")).casefold()
    source_text = str(cue.get("source_text", "")).casefold()
    return bool((original and original in raw_text) or (normalized and normalized in source_text))


def _dubbing_cue_v2(cue: dict[str, object]) -> dict[str, object]:
    return {
        "cue_id": str(cue["cue_id"]),
        "start_ms": int(cue["start_ms"]),
        "end_ms": int(cue["end_ms"]),
        "duration_ms": int(cue["duration_ms"]),
        "source_text": str(cue.get("source_text", "")),
        "source_text_raw": str(cue.get("source_text_raw", cue.get("source_text", ""))),
        "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
        "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
        "protected_spans": list(cue.get("protected_spans", [])),
        "normalization_edits": list(cue.get("normalization_edits", [])),
        "normalization_suggestions": list(cue.get("normalization_suggestions", [])),
        "normalization_confidence": float(cue.get("normalization_confidence", 1.0)),
        "risk_flags": list(cue.get("risk_flags", [])),
        "parent_segment_ids": list(cue.get("parent_segment_ids", [])),
        "source_chunk_ids": list(cue.get("source_chunk_ids", [])),
        "used_terms": list(cue.get("used_terms", [])),
        "translation_warnings": list(cue.get("translation_warnings", [])),
        "semantic_unit_ids": list(cue.get("semantic_unit_ids", [])),
        "sentence_ids": list(cue.get("sentence_ids", [])),
        "boundary_confidence": float(cue.get("boundary_confidence", 1.0)),
        "boundary_types": list(cue.get("boundary_types", [])),
        "continuation": bool(cue.get("continuation", False)),
        "semantic_validation": list(cue.get("semantic_validation", [])),
    }


def _review_required_items(cues: list[dict[str, object]]) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for cue in cues:
        normalization_edits = list(cue.get("normalization_edits", []))
        normalization_suggestions = list(cue.get("normalization_suggestions", []))
        risk_flags = list(cue.get("risk_flags", []))
        high_risk_flags = [flag for flag in risk_flags if flag in _HIGH_RISK_CUE_FLAGS]
        review_trigger_ids = _review_trigger_ids(
            normalization_edits,
            normalization_suggestions,
            high_risk_flags,
        )
        protected_errors = [
            str(error)
            for error in cue.get("translation_protected_span_errors", [])
            if str(error).strip()
        ]
        spoken_text_errors = [
            str(error)
            for error in cue.get("translation_spoken_text_errors", [])
            if str(error).strip()
        ]
        approved_trigger_ids = {
            str(trigger_id)
            for trigger_id in cue.get("_approved_review_trigger_ids", [])
            if str(trigger_id).strip()
        }
        if (
            cue.get("review_status") == "locked"
            and not protected_errors
            and not spoken_text_errors
            and set(review_trigger_ids).issubset(approved_trigger_ids)
        ):
            continue
        if (
            not normalization_edits
            and not normalization_suggestions
            and not high_risk_flags
            and not protected_errors
            and not spoken_text_errors
        ):
            continue
        reason = (
            "translation_protected_span_review_required"
            if protected_errors
            else "translation_spoken_text_review_required"
            if spoken_text_errors
            else "source_normalization_review_required"
            if normalization_edits or normalization_suggestions
            else "asr_timeline_review_required"
        )
        item = {
            "cue_id": str(cue["cue_id"]),
            "reason": reason,
            "source_text_raw": str(cue.get("source_text_raw", cue.get("source_text", ""))),
            "source_text_normalized": str(cue.get("source_text", "")),
            "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
            "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
            "start_ms": int(cue.get("start_ms", 0)),
            "end_ms": int(cue.get("end_ms", cue.get("start_ms", 0))),
            "duration_ms": int(cue.get("duration_ms", int(cue.get("end_ms", cue.get("start_ms", 0))) - int(cue.get("start_ms", 0)))),
            "protected_spans": list(cue.get("protected_spans", [])),
            "normalization_edits": normalization_edits,
            "normalization_suggestions": normalization_suggestions,
            "risk_flags": risk_flags,
            "review_trigger_ids": review_trigger_ids,
            "review_overrides": {
                "source_text_normalized": str(cue.get("source_text", "")),
                "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
                "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
                "protected_spans": list(cue.get("protected_spans", [])),
                "start_ms": int(cue.get("start_ms", 0)),
                "end_ms": int(cue.get("end_ms", cue.get("start_ms", 0))),
            },
        }
        if protected_errors:
            item["error"] = "; ".join(protected_errors)
        elif spoken_text_errors:
            item["error"] = "; ".join(spoken_text_errors)
        items.append(item)
    return sorted(items, key=_review_item_sort_key)


def _review_trigger_ids(
    normalization_edits: list[object],
    normalization_suggestions: list[object],
    high_risk_flags: list[object],
) -> list[str]:
    trigger_ids = {f"risk:{flag}" for flag in high_risk_flags if str(flag).strip()}
    for prefix, values in (
        ("normalization_edit", normalization_edits),
        ("normalization_suggestion", normalization_suggestions),
    ):
        for value in values:
            fingerprint = hashlib.sha256(
                json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            trigger_ids.add(f"{prefix}:{fingerprint}")
    return sorted(trigger_ids)


def _review_item_sort_key(item: dict[str, object]) -> tuple[int, int, str]:
    return (
        int(item.get("start_ms", 0)),
        int(item.get("end_ms", item.get("start_ms", 0))),
        str(item.get("cue_id", "")),
    )


def _publish_translation_error_review_required(
    publisher: StageArtifacts,
    *,
    profile: DomainProfile,
    cues: list[dict[str, object]],
    review_item: dict[str, object],
    done: int,
    total: int,
) -> None:
    publisher.publish_json(
        stage=StageName.TRANSLATION,
        name="review_required",
        filename="review.required.json",
        payload={
            "schema_version": "1.0",
            "domain_profile": profile.artifact_id,
            "cue_set_checksum": _review_cue_set_checksum(cues),
            "status": "required",
            "review_scope": "translation_error",
            "cues": [review_item],
        },
        status=StageStatus.WAITING_REVIEW,
        done=done,
        total=total,
    )


def _locked_review_overrides_by_cue_id(
    review_locked: dict[str, object],
    cues: list[dict[str, object]],
    *,
    domain_profile: str = "",
) -> dict[str, dict[str, object]]:
    locked_profile = str(review_locked.get("domain_profile", "")).strip()
    if locked_profile and domain_profile and locked_profile != domain_profile:
        return {}
    checksum_matches = _review_lock_matches_cues(review_locked, cues)
    locked_items = review_locked.get("cues", [])
    if not isinstance(locked_items, list):
        return {}
    result: dict[str, dict[str, object]] = {}
    for item in locked_items:
        if not isinstance(item, dict):
            continue
        cue_id = str(item.get("cue_id", "")) if checksum_matches else _legacy_review_item_current_cue_id(item, cues)
        overrides = item.get("review_overrides", item)
        if cue_id and isinstance(overrides, dict):
            result[cue_id] = dict(overrides)
    return result


def _annotate_tts_timing_risks(
    cues: list[dict[str, object]],
    *,
    max_speedup_ratio: float,
    estimated_token_ms: int = 300,
    guard_ms: int = 100,
) -> None:
    for index, cue in enumerate(cues):
        spoken_text = str(cue.get("spoken_text") or cue.get("translated_text") or "").strip()
        token_count = len(re.findall(r"\w+", spoken_text, flags=re.UNICODE))
        if token_count == 0:
            continue
        start_ms = int(cue.get("start_ms", 0))
        end_ms = int(cue.get("end_ms", start_ms))
        next_start_ms = (
            int(cues[index + 1].get("start_ms", end_ms))
            if index + 1 < len(cues)
            else end_ms
        )
        available_ms = max(end_ms - start_ms, next_start_ms - start_ms - guard_ms)
        estimated_duration_ms = token_count * estimated_token_ms
        required_ratio = estimated_duration_ms / max(1, available_ms)
        cue["tts_timing_estimate_ms"] = estimated_duration_ms
        cue["tts_timing_available_ms"] = available_ms
        cue["tts_timing_required_speedup_ratio"] = round(required_ratio, 4)
        if required_ratio > max_speedup_ratio:
            cue["risk_flags"] = list(dict.fromkeys([
                *list(cue.get("risk_flags", [])),
                "tts_timing_density_high",
            ]))


def _load_review_locked(ctx: StageContext) -> dict[str, object]:
    path = ctx.paths.artifact_path("review.locked.json")
    if not path.exists():
        return {}
    data = read_json(path)
    return data if isinstance(data, dict) else {}


def _apply_review_locked(
    cues: list[dict[str, object]],
    review_locked: dict[str, object],
    *,
    domain_profile: str = "",
) -> None:
    locked_profile = str(review_locked.get("domain_profile", "")).strip()
    if locked_profile and domain_profile and locked_profile != domain_profile:
        return
    checksum_matches = _review_lock_matches_cues(review_locked, cues)
    locked_items = review_locked.get("cues", [])
    if not isinstance(locked_items, list):
        return
    by_id: dict[str, dict[str, object]] = {}
    for item in locked_items:
        if not isinstance(item, dict):
            continue
        cue_id = str(item.get("cue_id", "")) if checksum_matches else _legacy_review_item_current_cue_id(item, cues)
        if cue_id:
            by_id[cue_id] = item
    timing_updates: dict[str, tuple[int, int]] = {}
    for index, cue in enumerate(cues):
        item = by_id.get(str(cue["cue_id"]))
        if not item:
            continue
        overrides = item.get("review_overrides", item)
        if not isinstance(overrides, dict):
            continue
        if "source_text_normalized" in overrides:
            cue["source_text"] = str(overrides["source_text_normalized"])
        if "display_text" in overrides:
            cue["display_text"] = str(overrides["display_text"])
            cue["translated_text"] = str(overrides["display_text"])
        if "spoken_text" in overrides:
            cue["spoken_text"] = str(overrides["spoken_text"])
        if "protected_spans" in overrides and isinstance(overrides["protected_spans"], list):
            cue["protected_spans"] = list(overrides["protected_spans"])
        if "start_ms" in overrides or "end_ms" in overrides:
            start_ms = _review_timing_value(
                overrides.get("start_ms", cue["start_ms"]),
                cue_id=str(cue["cue_id"]),
                field="start_ms",
            )
            end_ms = _review_timing_value(
                overrides.get("end_ms", cue["end_ms"]),
                cue_id=str(cue["cue_id"]),
                field="end_ms",
            )
            current_timing = (int(cue["start_ms"]), int(cue["end_ms"]))
            if (start_ms, end_ms) != current_timing:
                _validate_review_timing_override(cues, index, start_ms, end_ms)
                timing_updates[str(cue["cue_id"])] = (start_ms, end_ms)
        approved_trigger_ids = item.get("review_trigger_ids", [])
        cue["_approved_review_trigger_ids"] = (
            [str(trigger_id) for trigger_id in approved_trigger_ids if str(trigger_id).strip()]
            if isinstance(approved_trigger_ids, list)
            else []
        )
        cue["review_status"] = "locked"
    for cue in cues:
        update = timing_updates.get(str(cue["cue_id"]))
        if update is None:
            continue
        start_ms, end_ms = update
        cue["start_ms"] = start_ms
        cue["end_ms"] = end_ms
        cue["duration_ms"] = end_ms - start_ms


def _cue_set_checksum(cues: list[dict[str, object]]) -> str:
    payload = [
        {
            "cue_id": str(cue.get("cue_id", "")),
            "start_ms": int(cue.get("start_ms", 0)),
            "end_ms": int(cue.get("end_ms", 0)),
            "source_text": str(cue.get("source_text", "")),
            "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
            "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
        }
        for cue in cues
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _review_cue_set_checksum(cues: list[dict[str, object]]) -> str:
    payload = [
        {
            "cue_id": str(cue.get("cue_id", "")),
            "start_ms": int(cue.get("start_ms", 0)),
            "end_ms": int(cue.get("end_ms", 0)),
            "source_text": str(cue.get("source_text", "")),
            "semantic_unit_ids": [str(item) for item in cue.get("semantic_unit_ids", [])],
        }
        for cue in cues
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _review_lock_matches_cues(
    review_locked: dict[str, object],
    cues: list[dict[str, object]],
) -> bool:
    expected_checksum = str(review_locked.get("cue_set_checksum", "")).strip()
    if not expected_checksum:
        return True
    return expected_checksum in {_review_cue_set_checksum(cues), _cue_set_checksum(cues)}


def _legacy_review_item_matches_cue(
    item: dict[str, object],
    cue: dict[str, object] | None,
) -> bool:
    # v1 locks included model-generated translations in the set checksum. Reuse
    # each reviewed cue independently only while its stable identity is intact.
    if cue is None:
        return False
    overrides = item.get("review_overrides", item)
    if not isinstance(overrides, dict):
        return False
    reviewed_source = str(overrides.get("source_text_normalized", "")).strip()
    if reviewed_source and reviewed_source != str(cue.get("source_text", "")).strip():
        return False
    for field in ("start_ms", "end_ms"):
        if field not in overrides:
            continue
        try:
            if int(overrides[field]) != int(cue.get(field, 0)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _legacy_review_item_current_cue_id(
    item: dict[str, object],
    cues: list[dict[str, object]],
) -> str:
    locked_cue_id = str(item.get("cue_id", ""))
    cues_by_id = {str(cue.get("cue_id", "")): cue for cue in cues}
    same_id_cue = cues_by_id.get(locked_cue_id)
    if _legacy_review_item_matches_cue(item, same_id_cue):
        return locked_cue_id

    overrides = item.get("review_overrides", item)
    if not isinstance(overrides, dict):
        return ""
    reviewed_source = str(overrides.get("source_text_normalized", "")).strip()
    if not reviewed_source or "start_ms" not in overrides or "end_ms" not in overrides:
        return ""
    matches = [cue for cue in cues if _legacy_review_item_matches_cue(item, cue)]
    if len(matches) != 1:
        return ""
    return str(matches[0].get("cue_id", ""))


def _translation_input_checksum(
    semantic_units: list[dict[str, object]],
    glossary_terms: list[dict[str, object]],
    ctx: StageContext,
    *,
    domain_profile: str,
    include_contract_versions: bool = True,
) -> str:
    tr_model = ctx.config.resolve_stage_model("translation")
    payload: dict[str, object] = {
        "semantic_unit_checksum": _semantic_unit_checksum(semantic_units),
        "glossary_terms": glossary_terms,
        "domain": _effective_domain(ctx),
        "domain_profile": domain_profile,
        "translation": vars(ctx.config.translation),
        "llm": {
            "provider": tr_model.provider,
            "base_url": tr_model.base_url,
            "model": tr_model.model,
        },
        "semantic_policy_version": SEMANTIC_POLICY_VERSION,
    }
    if tr_model.mode != "llm_json" or tr_model.provider != "openai_compatible":
        payload["translation_backend"] = {
            "mode": tr_model.mode,
            "model_path": Path(tr_model.model_path).name if tr_model.model_path else "",
            "prompt_style": tr_model.prompt_style,
            "prompt_template": tr_model.prompt_template,
            "target_language": tr_model.target_language,
            "include_glossary": tr_model.include_glossary,
            "include_context": tr_model.include_context,
        }
    if include_contract_versions:
        payload.update({
            "translation_prompt_version": TRANSLATION_PROMPT_VERSION,
            "translation_payload_version": TRANSLATION_PAYLOAD_VERSION,
            "translation_response_contract_version": TRANSLATION_RESPONSE_CONTRACT_VERSION,
            "llm_optimization": vars(ctx.config.llm_optimization),
        })
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _tts_input_checksum(cues: list[dict[str, object]], ctx: StageContext) -> str:
    tts_config = {
        key: value
        for key, value in vars(ctx.config.tts_service).items()
        if key not in {"api_key", "batch_size"}
    }
    payload = {
        "cue_set_checksum": _cue_set_checksum(cues),
        "tts": tts_config,
        "semantic_policy_version": SEMANTIC_POLICY_VERSION,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _semantic_unit_checksum(units: list[dict[str, object]]) -> str:
    payload = [
        {
            "semantic_unit_id": str(unit.get("semantic_unit_id") or unit.get("segment_id") or ""),
            "word_range": unit.get("word_range"),
            "start_ms": int(unit.get("start_ms", 0)),
            "end_ms": int(unit.get("end_ms", 0)),
            "source_text": str(unit.get("source_text", "")),
            "boundary_type": str(unit.get("boundary_type", "")),
        }
        for unit in units
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _review_timing_value(value: object, *, cue_id: str, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{cue_id}: review timing override {field} must be a non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{cue_id}: review timing override {field} must be a non-negative integer") from None
    if parsed < 0:
        raise ValueError(f"{cue_id}: review timing override {field} must be a non-negative integer")
    return parsed


def _validate_review_timing_override(cues: list[dict[str, object]], index: int, start_ms: int, end_ms: int) -> None:
    cue_id = str(cues[index]["cue_id"])
    if end_ms <= start_ms:
        raise ValueError(f"{cue_id}: review timing override must satisfy start_ms < end_ms")
    if index > 0:
        previous_end = int(cues[index - 1]["end_ms"])
        if start_ms < previous_end:
            raise ValueError(f"{cue_id}: review timing override overlaps previous cue")
    if index + 1 < len(cues):
        next_start = int(cues[index + 1]["start_ms"])
        if end_ms > next_start:
            raise ValueError(f"{cue_id}: review timing override overlaps next cue")


def _trim_repeated_boundary_prefixes(
    cues: list[dict[str, object]],
    cue_protected_spans: dict[str, list[ProtectedSpan]],
    source_segments: list[dict[str, object]] | None = None,
) -> None:
    previous_text = ""
    previous_source = ""
    source_by_id = {
        str(segment.get("segment_id", "")): str(segment.get("source_text", ""))
        for segment in (source_segments or [])
    }
    for cue in cues:
        current_text = str(cue.get("display_text") or "").strip()
        current_source = source_by_id.get(str(cue.get("segment_id", "")), str(cue.get("source_text", "")))
        if previous_text and current_text:
            trimmed_text, trimmed = _trim_repeated_boundary_prefix(previous_text, current_text)
            _, source_repeats = _trim_repeated_boundary_prefix(previous_source, current_source)
            if trimmed and trimmed_text != current_text and not source_repeats:
                cue["display_text"] = trimmed_text
                cue["vi_text"] = trimmed_text
                cue["spoken_text"] = normalize_spoken_text(
                    trimmed_text,
                    cue_protected_spans.get(str(cue.get("segment_id")), []),
                )
                warnings = list(cue.get("translation_warnings", []))
                warnings.append("boundary_overlap_trimmed")
                cue["translation_warnings"] = list(dict.fromkeys(warnings))
                current_text = trimmed_text
            elif trimmed and source_repeats:
                warnings = list(cue.get("translation_warnings", []))
                warnings.append("intentional_source_repetition_preserved")
                cue["translation_warnings"] = list(dict.fromkeys(warnings))
        previous_text = current_text
        previous_source = current_source


def _trim_repeated_boundary_prefix(previous_text: str, current_text: str) -> tuple[str, bool]:
    previous_words = _boundary_words(previous_text)
    current_words = _boundary_words(current_text)
    if len(previous_words) < 5 or len(current_words) < 5:
        return current_text, False

    if len(current_words) <= len(previous_words):
        return current_text, False

    max_overlap = min(len(previous_words), len(current_words))
    for overlap in range(max_overlap, 4, -1):
        if previous_words[:overlap] != current_words[:overlap]:
            continue
        cutoff = _word_cutoff_after(current_text, overlap)
        if cutoff is None:
            continue
        trimmed = current_text[cutoff:].lstrip(" \t\r\n,;:!?—–-")
        if len(_boundary_words(trimmed)) < 1:
            continue
        return trimmed, True
    return current_text, False

def _boundary_words(text: str) -> list[str]:
    return [
        match.group(0).casefold()
        for match in _BOUNDARY_WORD_RE.finditer(text)
        if re.search(r"\w", match.group(0), flags=re.UNICODE)
    ]


def _word_cutoff_after(text: str, word_count: int) -> int | None:
    seen = 0
    for match in _BOUNDARY_WORD_RE.finditer(text):
        if not re.search(r"\w", match.group(0), flags=re.UNICODE):
            continue
        seen += 1
        if seen == word_count:
            return match.end()
    return None


def _translated_segment_v2(segment: dict[str, object]) -> dict[str, object]:
    return {
        "segment_id": str(segment["segment_id"]),
        "source_text": str(segment.get("source_text", "")),
        "source_text_raw": str(segment.get("source_text_raw", segment.get("source_text", ""))),
        "display_text": str(segment.get("display_text") or segment.get("vi_text") or ""),
        "spoken_text": str(segment.get("spoken_text") or segment.get("vi_text") or ""),
        "protected_spans": list(segment.get("protected_spans", [])),
        "used_terms": list(segment.get("used_terms", [])),
        "translation_warnings": list(segment.get("translation_warnings", [])),
    }


def _timeline_overflow_by_cue(speech_timeline: dict[str, object]) -> dict[str, int]:
    overflow_by_cue: dict[str, int] = {}
    gaps = speech_timeline.get("silence_intervals", [])
    if not isinstance(gaps, list):
        return overflow_by_cue
    for gap in gaps:
        if not isinstance(gap, dict):
            continue
        cue_id = gap.get("preceding_cue_id")
        if cue_id is None:
            continue
        try:
            usable = int(gap.get("usable_overflow_ms", 0))
        except (TypeError, ValueError):
            usable = 0
        overflow_by_cue[str(cue_id)] = max(overflow_by_cue.get(str(cue_id), 0), max(0, usable))
    return overflow_by_cue


def _tts_completed_row_path(ctx: StageContext, segment_id: str) -> Path:
    return ctx.paths.raw_dir / "tts" / f"{segment_id}.row.json"


def _save_tts_completed_row(ctx: StageContext, row: dict[str, object]) -> None:
    write_json_atomic(_tts_completed_row_path(ctx, str(row["segment_id"])), row)


def _tts_row_from_completed_checkpoint(
    ctx: StageContext,
    segment: dict[str, object],
    artifact: str | None,
) -> dict[str, object] | None:
    if not artifact:
        return None
    audio_path = ctx.paths.resolve_relative(artifact)
    if not audio_path.exists() or not audio_path.is_file():
        return None
    segment_id = str(segment["segment_id"])
    row_path = _tts_completed_row_path(ctx, segment_id)
    if not row_path.exists():
        return None
    row = read_json(row_path)
    if not isinstance(row, dict):
        return None
    required_keys = {
        "segment_id",
        "cue_id",
        "target_start_ms",
        "target_end_ms",
        "original_start_ms",
        "original_end_ms",
        "commentary_delay_ms",
        "orig_duration_ms",
        "tts_duration_ms",
        "alignment_action",
        "stretch_ratio",
        "overflow_ms",
        "available_overflow_ms",
        "target_window_ms",
        "raw_audio_path",
        "audio_path",
        "warnings",
        "provider_metadata",
        "synthesis_attempts",
        "rephrase_attempts",
        "final_text",
        "final_text_chars",
        "source_text",
        "source_text_chars",
        "display_text",
        "spoken_text",
        "parent_segment_ids",
    }
    available_overflow_ms = min(
        ctx.config.tts_service.max_overflow_ms,
        int(segment.get("timeline_usable_overflow_ms", 0)),
    )
    expected_values = {
        "segment_id": segment_id,
        "cue_id": segment_id,
        "audio_path": artifact,
        "target_start_ms": int(segment["start_ms"]) + ctx.config.tts_service.start_delay_ms,
        "original_start_ms": int(segment["start_ms"]),
        "original_end_ms": int(segment["end_ms"]),
        "commentary_delay_ms": ctx.config.tts_service.start_delay_ms,
        "orig_duration_ms": int(segment["duration_ms"]),
        "available_overflow_ms": available_overflow_ms,
        "target_window_ms": int(segment["duration_ms"]) + available_overflow_ms,
        "source_text": segment["source_text"],
        "display_text": _tts_display_text_for_segment(segment),
        "spoken_text": _tts_text_for_segment(segment),
        "parent_segment_ids": list(segment.get("parent_segment_ids", [])),
    }
    voice = ctx.config.tts_service.voice
    if audio_settings(row.get("speech", {}), voice) != audio_settings(segment.get("speech", {}), voice):
        return None
    if not required_keys.issubset(row) or any(row.get(key) != value for key, value in expected_values.items()):
        return None
    return {**row, "speech": segment.get("speech", {})}


def run_tts(
    ctx: StageContext,
    duration_ms: int,
    *,
    crash_stage: str | None = None,
    crash_after_segments: int | None = None,
    tts_review_handler: Callable[[TTSReviewRequest], TTSReviewDecision] | None = None,
) -> Path:
    from dubber.pipeline import workflow
    cue_artifact = (
        "dubbing_cues.v3.json"
        if ctx.paths.artifact_path("dubbing_cues.v3.json").exists()
        else "dubbing_cues.v2.json"
    )
    cue_payload = ctx.artifact_json(cue_artifact)
    cues = cue_payload["cues"]
    timeline_overflow_by_cue = _timeline_overflow_by_cue(ctx.artifact_json("speech_timeline.v1.json"))
    segments = [
        {
            **cue,
            "segment_id": cue["cue_id"],
            "source_text": cue["source_text"],
            "timeline_usable_overflow_ms": timeline_overflow_by_cue.get(str(cue["cue_id"]), 0),
        }
        for cue in cues
    ]
    _apply_tts_overrides(ctx, segments)
    segment_ids = [str(segment["segment_id"]) for segment in segments]
    tts_input_checksum = _tts_input_checksum(cues, ctx)
    checkpoint = SegmentCheckpointStore.load_or_create(
        ctx.paths.artifact_path("tts_segments.v1.json"),
        stage=StageName.TTS.value,
        segment_ids=segment_ids,
        planner_version=PLANNER_VERSION,
        input_checksum=tts_input_checksum,
        semantic_unit_checksum=str(
            cue_payload.get("semantic_unit_checksum")
            or _semantic_unit_checksum([
                {
                    "semantic_unit_id": unit_id,
                    "start_ms": cue.get("start_ms", 0),
                    "end_ms": cue.get("end_ms", 0),
                    "source_text": cue.get("source_text", ""),
                }
                for cue in cues for unit_id in cue.get("semantic_unit_ids", [cue.get("cue_id")])
            ])
        ),
    )
    checkpoint.invalidate_missing_artifacts(ctx.paths.root)
    for segment_id, entry in list(checkpoint.segments.items()):
        if entry.status == StageStatus.FAILED:
            checkpoint.mark(segment_id, StageStatus.PENDING)
    checkpoint.save()
    ctx.store.mark_stage(
        StageName.TTS,
        StageStatus.RUNNING,
        done=checkpoint.done_count,
        total=len(segments),
    )
    ctx.store.save()
    if crash_stage == StageName.TTS.value and crash_after_segments == 0:
        raise RuntimeError("simulated crash at tts after 0 segments")

    manifest_path = ctx.paths.artifact_path("tts_manifest.v2.json")
    previous_manifest = read_json(manifest_path) if manifest_path.exists() else {}
    existing_rows = previous_manifest.get("segments", [])
    realign = {}
    default_voice = ctx.config.tts_service.voice
    existing_by_id = {str(row["segment_id"]): row for row in existing_rows}

    rows_by_id: dict[str, dict[str, object]] = {}
    pending: list[tuple[int, dict[str, object]]] = []
    for index, segment in enumerate(segments):
        cue_id = str(segment["segment_id"])
        prior_row = existing_by_id.get(cue_id)
        checkpoint_entry = checkpoint.segments[cue_id]
        same_audio = (
            prior_row is not None
            and audio_settings(prior_row.get("speech", {}), default_voice) == audio_settings(segment.get("speech", {}), default_voice)
            and prior_row.get("spoken_text") == segment.get("spoken_text")
        )
        same_timing = same_audio and (
            prior_row.get("original_start_ms"), prior_row.get("original_end_ms")
        ) == (segment["start_ms"], segment["end_ms"])
        if (same_audio and not same_timing and prior_row.get("raw_audio_path")
                and previous_manifest.get("input_checksum") == tts_input_checksum
                and prior_row.get("final_text") == segment.get("spoken_text")
                and not prior_row.get("final_error")):
            raw = ctx.paths.resolve_relative(prior_row["raw_audio_path"])
            if raw.is_file():
                realign[index] = raw
        reusable = (
            checkpoint_entry.status == StageStatus.COMPLETED
            and same_timing
            and ctx.paths.resolve_relative(str(prior_row["audio_path"])).exists()
        )
        if reusable:
            rows_by_id[cue_id] = {**prior_row, "display_text": segment.get("display_text", prior_row.get("display_text"))}
            if "speech" in prior_row or "speech" in segment:
                rows_by_id[cue_id]["speech"] = segment.get("speech", {})
        elif checkpoint_entry.status == StageStatus.COMPLETED:
            rebuilt_row = _tts_row_from_completed_checkpoint(ctx, segment, checkpoint_entry.artifact)
            if rebuilt_row is not None:
                rows_by_id[cue_id] = rebuilt_row
            else:
                checkpoint.mark(cue_id, StageStatus.PENDING)
                pending.append((index, segment))
        else:
            pending.append((index, segment))

    if ctx.provider_mode == "openai_compatible":
        tts_config = ctx.config.tts_service
        concurrency = ctx.require_concurrency()
        worker_count = max(concurrency.asr_limit, concurrency.llm_limit, concurrency.tts_limit)
        completed_count = 0

        batch_audio = {}
        batch_size = 1
        provider = ctx.require_provider_bundle().tts if pending else None
        if isinstance(provider, OpenAICompatibleTTSProvider):
            ctx.check_pause()
            selections = [seg.get("speech", {}) for _, seg in pending
                          if str(seg.get("source_text", "")).strip() and _tts_text_for_segment(seg).strip()]
            info = asyncio.run(speech_catalog(provider, selections)) if selections else {}
            limit = info.get("max_batch_size")
            if (info.get("capabilities") or {}).get("batching") is True and type(limit) is int:
                batch_size = max(1, min(tts_config.batch_size, limit, 100))

        def produce(item: tuple[int, dict[str, object]]) -> dict[str, object]:
            index, segment = item
            tts_text = _tts_text_for_segment(segment)
            next_segment_start_ms = (
                int(segments[index + 1]["start_ms"]) + tts_config.start_delay_ms
                if index + 1 < len(segments) else duration_ms
            )
            max_overflow_ms = min(
                tts_config.max_overflow_ms,
                int(segment.get("timeline_usable_overflow_ms", 0)),
            )
            if segment.get("tts_manual_action") == "accept_semantic":
                accepted_attempt = segment.get("tts_accepted_attempt")
                if not isinstance(accepted_attempt, dict):
                    raise ValueError(f"{segment['segment_id']}: tts_semantic_acceptance_metadata_missing")
                return accept_semantic_tts_attempt(
                    paths=ctx.paths,
                    segment=segment,
                    text=tts_text,
                    accepted_attempt=accepted_attempt,
                    max_speedup_ratio=tts_config.max_speedup_ratio,
                    next_segment_start_ms=next_segment_start_ms,
                    max_overflow_ms=max_overflow_ms,
                    overflow_reserve_ms=0,
                    start_delay_ms=tts_config.start_delay_ms,
                )
            return asyncio.run(
                produce_provider_tts_segment(
                    paths=ctx.paths,
                    segment=segment,
                    text=tts_text if str(segment.get("source_text", "")).strip() else "",
                    provider_bundle=ctx.require_provider_bundle(),
                    ffmpeg=ctx.ffmpeg,
                    initial_audio=realign[index].read_bytes() if index in realign else batch_audio.get(index),
                    reused_raw=index in realign,
                    quality_retry_attempts=tts_config.quality_retry_attempts,
                    rephrase_attempts=tts_config.rephrase_attempts,
                    require_rephrase_approval=workflow.enabled(ctx.paths.root),
                    check_pause=ctx.check_pause,
                    max_speedup_ratio=tts_config.max_speedup_ratio,
                    min_rms=tts_config.min_rms,
                    silence_rms_threshold=tts_config.silence_rms_threshold,
                    max_edge_silence_ms=tts_config.max_edge_silence_ms,
                    max_internal_silence_ms=tts_config.max_internal_silence_ms,
                    clipping_peak_threshold=tts_config.clipping_peak_threshold,
                    max_clipped_sample_ratio=tts_config.max_clipped_sample_ratio,
                    max_overflow_ms=max_overflow_ms,
                    overflow_reserve_ms=0,
                    start_delay_ms=tts_config.start_delay_ms,
                    retained_edge_silence_ms=tts_config.retained_edge_silence_ms,
                    semantic_validation_enabled=tts_config.semantic_validation_enabled,
                    semantic_max_cer=tts_config.semantic_max_cer,
                    semantic_min_token_recall=tts_config.semantic_min_token_recall,
                    semantic_retry_attempts=tts_config.semantic_retry_attempts,
                    allow_timing_overflow=segment.get("tts_manual_action") == "accept_overflow",
                    allow_destructive_omit=segment.get("tts_manual_action") == "destructive_omit",
                    next_segment_start_ms=next_segment_start_ms,
                    concurrency=concurrency,
                    llm_request_executor=ctx.require_llm_executor(),
                )
            )

        def save_manifest() -> None:
            ordered_rows = [rows_by_id[segment_id] for segment_id in segment_ids if segment_id in rows_by_id]
            payload = {
                "schema_version": "2.0",
                "planner_version": PLANNER_VERSION,
                "input_checksum": tts_input_checksum,
                "cue_set_checksum": _cue_set_checksum(cues),
                "segments": ordered_rows,
            }
            write_json_atomic(manifest_path, payload)
            write_json_atomic(ctx.paths.artifact_path("tts_manifest.v1.json"), {"schema_version": "1.0", "segments": ordered_rows})

        manual_failures: dict[str, tuple[dict[str, object], dict[str, object], BaseException]] = {}
        completion_failures: list[BaseException] = []

        def save_completion(
            completion: TaskCompletion[tuple[int, dict[str, object]], dict[str, object]]
        ) -> None:
            nonlocal completed_count
            _, segment = completion.item
            cue_id = str(segment["segment_id"])
            if completion.error is not None:
                completion_failures.append(completion.error)
                checkpoint.mark(cue_id, StageStatus.FAILED, error=str(completion.error))
                quality_path = ctx.paths.raw_dir / "tts" / f"{cue_id}.quality.json"
                failed_row: dict[str, object] = read_json(quality_path) if quality_path.exists() else {}
                failed_row.update({
                    "cue_id": cue_id,
                    "segment_id": cue_id,
                    "status": "failed",
                    "final_text": str(failed_row.get("final_text", _tts_text_for_segment(segment))),
                    "display_text": _tts_display_text_for_segment(segment),
                    "spoken_text": _tts_text_for_segment(segment),
                    "final_error": str(completion.error),
                    "source_text": segment["source_text"],
                    "parent_segment_ids": list(segment.get("parent_segment_ids", [])),
                })
                rows_by_id[cue_id] = failed_row
                if is_manual_tts_review_error(completion.error):
                    manual_failures[cue_id] = (segment, failed_row, completion.error)
            else:
                assert completion.result is not None
                row = completion.result
                row["cue_id"] = cue_id
                row["source_text"] = segment["source_text"]
                row["display_text"] = _tts_display_text_for_segment(segment)
                row["spoken_text"] = _tts_text_for_segment(segment)
                if segment.get("speech"):
                    row["speech"] = segment["speech"]
                row["parent_segment_ids"] = list(segment.get("parent_segment_ids", []))
                if segment.get("tts_manual_action"):
                    row["manual_decision"] = str(segment["tts_manual_action"])
                rows_by_id[cue_id] = row
                _save_tts_completed_row(ctx, row)
                checkpoint.mark(cue_id, StageStatus.COMPLETED, artifact=str(row["audio_path"]))
                completed_count += 1
            checkpoint.save()
            save_manifest()
            ctx.store.mark_stage(
                StageName.TTS,
                StageStatus.RUNNING,
                done=checkpoint.done_count,
                total=len(segments),
            )
            ctx.store.save()
            if (
                crash_stage == StageName.TTS.value
                and crash_after_segments is not None
                and completed_count == crash_after_segments
            ):
                raise RuntimeError(f"simulated crash at tts after {completed_count} segments")

        while True:
            pending = [
                (index, segment)
                for index, segment in enumerate(segments)
                if checkpoint.segments[str(segment["segment_id"])].status == StageStatus.PENDING
            ]
            if pending:
                logger.info(
                    "stage tts provider concurrency tts=%s asr=%s llm=%s cue_workers=%s reused=%s pending=%s",
                    concurrency.tts_limit,
                    concurrency.asr_limit,
                    concurrency.llm_limit,
                    worker_count,
                    len(rows_by_id),
                    len(pending),
                )
                completion_failures.clear()
                try:
                    start = 0
                    while start < len(pending):
                        ctx.check_pause()
                        end = len(pending)
                        if batch_size > 1:
                            speech = pending[start][1].get("speech", {})
                            end = start
                            duration = 0
                            while end < min(len(pending), start + batch_size):
                                if audio_settings(pending[end][1].get("speech", {}), default_voice) != audio_settings(speech, default_voice):
                                    break
                                duration += int(pending[end][1]["duration_ms"])
                                if duration > 60000 and end > start:
                                    break
                                end += 1
                            inputs = {i: _tts_text_for_segment(seg) for i, seg in pending[start:end]
                                      if i not in realign and str(seg.get("source_text", "")).strip() and seg.get("tts_manual_action") in (None, "edit")}
                            ids = [i for i, value in inputs.items() if value.strip()]
                            if len(ids) > 1:
                                audio = asyncio.run(concurrency.run_tts(lambda: provider.batch_audio(
                                    [inference_text(inputs[i], speech) for i in ids], check_pause=ctx.check_pause,
                                    voice=speech.get("voice", ""),
                                    phoneme_dict=speech.get("phoneme_dict"),
                                )))
                                batch_audio = {ids[k]: value for k, value in audio.items()}
                                del audio
                        run_bounded(pending[start:end], produce, max_workers=worker_count,
                                    on_completion=save_completion, check_pause=ctx.check_pause)
                        batch_audio.clear()
                        start = end
                except JobPaused:
                    raise
                except BaseException:
                    if not completion_failures:
                        raise
                    non_manual = [error for error in completion_failures if not is_manual_tts_review_error(error)]
                    if non_manual:
                        raise non_manual[0]
                    if any(
                        checkpoint.segments[str(segment["segment_id"])].status == StageStatus.PENDING
                        for segment in segments
                    ):
                        continue

            if not manual_failures:
                break
            if tts_review_handler is None:
                raise next(iter(manual_failures.values()))[2]

            ordered_manual_failures = [
                manual_failures[str(segment["segment_id"])]
                for segment in segments
                if str(segment["segment_id"]) in manual_failures
            ]
            review_requests = [
                TTSReviewRequest(paths=ctx.paths, cue=segment, all_cues=cues, failed_row=failed_row)
                for segment, failed_row, _ in ordered_manual_failures
            ]
            review_many = getattr(tts_review_handler, "review_many", None)
            if callable(review_many):
                review_many(review_requests)

            failed_segment, failed_row, failed_error = ordered_manual_failures[0]
            cue_id = str(failed_segment["segment_id"])
            review_request = TTSReviewRequest(
                paths=ctx.paths,
                cue=failed_segment,
                all_cues=cues,
                failed_row=failed_row,
            )
            decision = tts_review_handler(review_request)
            if decision.action in {"fail", "quit"}:
                raise RuntimeError(f"{cue_id}: manual TTS review {decision.action}") from failed_error
            if decision.action == "retry":
                rows_by_id.pop(cue_id, None)
                manual_failures.pop(cue_id, None)
                checkpoint.mark(cue_id, StageStatus.PENDING)
                checkpoint.save()
                save_manifest()
                continue
            if decision.action not in {"edit", "accept_overflow", "accept_semantic", "destructive_omit"}:
                raise RuntimeError(f"{cue_id}: unsupported manual TTS review action {decision.action!r}") from failed_error
            accepted_attempt = semantic_acceptance_attempt(review_request) if decision.action == "accept_semantic" else None
            if decision.action == "accept_semantic" and accepted_attempt is None:
                raise RuntimeError(
                    f"{cue_id}: semantic acceptance requires an existing failed audio attempt"
                ) from failed_error
            decision_display_text = (
                decision.display_text if decision.action == "edit" else _tts_display_text_for_segment(failed_segment)
            )
            decision_spoken_text = (
                decision.spoken_text if decision.action == "edit" else _tts_text_for_segment(failed_segment)
            )
            override = {
                "action": decision.action,
                "display_text": decision_display_text,
                "spoken_text": decision_spoken_text,
            }
            if accepted_attempt is not None:
                override["accepted_attempt"] = accepted_attempt
            save_tts_interactive_override(
                ctx.paths,
                cue_id=cue_id,
                action=decision.action,
                display_text=decision_display_text,
                spoken_text=decision_spoken_text,
                cue_set_checksum=_cue_set_checksum(cues),
                accepted_attempt=accepted_attempt,
            )
            _apply_tts_override(failed_segment, override)
            rows_by_id.pop(cue_id, None)
            manual_failures.pop(cue_id, None)
            checkpoint.mark(cue_id, StageStatus.PENDING)
            checkpoint.save()
            save_manifest()
    else:
        for index, segment in pending:
            ctx.check_pause()
            cue_id = str(segment["segment_id"])
            if index in realign:
                row = realign_mock_segment(ctx.paths, segment, realign[index], existing_by_id[cue_id]["tts_duration_ms"])
            else:
                row = produce_mock_tts_segment(paths=ctx.paths, segment=segment)
            spoken_text = _tts_text_for_segment(segment)
            display_text = _tts_display_text_for_segment(segment)
            row["final_text"] = spoken_text
            row["final_text_chars"] = len(spoken_text)
            row["original_text"] = spoken_text
            row["compression_ratio"] = 1.0
            row["display_text"] = display_text
            row["spoken_text"] = spoken_text
            if segment.get("speech"):
                row["speech"] = segment["speech"]
            row["semantic_metrics"] = {
                "expected_text": spoken_text,
                "transcript": spoken_text,
                "cer": 0.0,
                "token_recall": 1.0,
                "mock": True,
            }
            row["cue_id"] = cue_id
            row["source_text"] = segment["source_text"]
            row["source_text_chars"] = len(str(segment.get("source_text", "")))
            row["parent_segment_ids"] = list(segment.get("parent_segment_ids", []))
            rows_by_id[cue_id] = row
            _save_tts_completed_row(ctx, row)
            checkpoint.mark(cue_id, StageStatus.COMPLETED, artifact=str(row["audio_path"]))
            checkpoint.save()
            write_json_atomic(
                manifest_path,
                {
                    "schema_version": "2.0",
                    "planner_version": PLANNER_VERSION,
                    "input_checksum": tts_input_checksum,
                    "cue_set_checksum": _cue_set_checksum(cues),
                    "segments": [rows_by_id[item_id] for item_id in segment_ids if item_id in rows_by_id],
                },
            )
            ctx.store.mark_stage(
                StageName.TTS,
                StageStatus.RUNNING,
                done=checkpoint.done_count,
                total=len(segments),
            )
            ctx.store.save()
            if crash_stage == StageName.TTS.value and crash_after_segments == index + 1:
                raise RuntimeError(f"simulated crash at tts after {index + 1} segments")

    tts_segments = [rows_by_id[segment_id] for segment_id in segment_ids]
    _validate_intra_sentence_tts_gaps(cues, tts_segments)

    mix_audio_path = ctx.paths.tts_dir / "mix.wav"
    assemble_commentary_track(
        paths=ctx.paths,
        ffmpeg=ctx.ffmpeg,
        tts_segments=tts_segments,
        output_audio=mix_audio_path,
        max_speedup_ratio=ctx.config.tts_service.max_speedup_ratio,
    )
    publisher = StageArtifacts(ctx.paths, ctx.store, ctx.manifest)
    publisher.publish_file(
        stage=StageName.TTS,
        name="tts_segments",
        path=checkpoint.path,
        status=StageStatus.RUNNING,
    )
    publisher.publish_json(
        stage=StageName.TTS,
        name="tts_manifest",
        filename="tts_manifest.v2.json",
        payload={
            "schema_version": "2.0",
            "planner_version": PLANNER_VERSION,
            "input_checksum": tts_input_checksum,
            "cue_set_checksum": _cue_set_checksum(cues),
            "segments": tts_segments,
        },
        version=2,
        schema_version="2.0",
        done=len(segments),
        total=len(segments),
    )
    publisher.publish_json(
        stage=StageName.TTS,
        name="tts_manifest",
        filename="tts_manifest.v1.json",
        payload={"schema_version": "1.0", "segments": tts_segments},
        version=1,
        schema_version="1.0",
        status=StageStatus.RUNNING,
    )
    publisher.publish_json(
        stage=StageName.TTS,
        name="spoken_cues",
        filename="spoken_cues.v1.json",
        payload={"schema_version": "1.0", "cues": tts_segments},
        done=len(segments),
        total=len(segments),
    )
    return mix_audio_path


def _validate_intra_sentence_tts_gaps(
    cues: list[dict[str, object]], rows: list[dict[str, object]], *, tolerance_ms: int = 300
) -> None:
    row_by_id = {str(row.get("cue_id") or row.get("segment_id")): row for row in rows}
    for left, right in zip(cues, cues[1:]):
        shared_sentences = set(left.get("sentence_ids", [])) & set(right.get("sentence_ids", []))
        if not shared_sentences:
            continue
        left_row = row_by_id.get(str(left["cue_id"]))
        right_row = row_by_id.get(str(right["cue_id"]))
        if left_row is None or right_row is None:
            continue
        source_gap = max(0, int(right["start_ms"]) - int(left["end_ms"]))
        rendered_gap = max(0, int(right_row["target_start_ms"]) - int(left_row["target_end_ms"]))
        if rendered_gap > source_gap + tolerance_ms:
            raise RuntimeError(
                f"{right['cue_id']}: tts_intra_sentence_gap_review_required "
                f"source_gap_ms={source_gap} rendered_gap_ms={rendered_gap} tolerance_ms={tolerance_ms}"
            )


def _tts_text_for_segment(segment: dict[str, object]) -> str:
    if segment.get("tts_manual_action") == "destructive_omit":
        return ""
    if "spoken_text" in segment:
        return str(segment.get("spoken_text") or "")
    return str(segment.get("translated_text") or "")


def _tts_display_text_for_segment(segment: dict[str, object]) -> str:
    if segment.get("tts_manual_action") == "destructive_omit":
        return ""
    if "display_text" in segment:
        return str(segment.get("display_text") or "")
    return str(segment.get("translated_text") or "")


def _apply_tts_overrides(ctx: StageContext, segments: list[dict[str, object]]) -> None:
    overrides = load_tts_interactive_overrides(
        ctx.paths,
        expected_cue_set_checksum=_cue_set_checksum(segments),
    )
    path = ctx.paths.artifact_path("tts_interactive_overrides.v1.json")
    defaults = read_json(path).get("defaults", {}) if path.exists() else {}
    domain_terms = _effective_domain_profile(ctx).phoneme_dict
    for segment in segments:
        override = overrides.get(str(segment["segment_id"]), {})
        speech = resolve_speech(segment, override, defaults, domain_terms)
        if override:
            _apply_tts_override(segment, override)
        if speech:
            segment["speech"] = speech
        for key in ("start_ms", "end_ms"):
            if key in override:
                segment[key] = int(override[key])
        segment["duration_ms"] = int(segment["end_ms"]) - int(segment["start_ms"])


def _apply_tts_override(segment: dict[str, object], override: dict[str, object]) -> None:
    action = str(override.get("action") or "edit")
    if "speech" in override:
        segment["speech"] = override["speech"]
    segment["tts_manual_action"] = action
    segment["display_text"] = str(override.get("display_text") or "")
    segment["spoken_text"] = str(override.get("spoken_text") or "")
    accepted_attempt = override.get("accepted_attempt")
    if isinstance(accepted_attempt, dict):
        segment["tts_accepted_attempt"] = dict(accepted_attempt)


def run_mixing(ctx: StageContext, copied_input: Path, tts_audio: Path, duration_ms: int) -> Path:
    from dubber.pipeline import workflow
    import uuid
    ctx.check_pause()
    if not workflow.enabled(ctx.paths.root):
        return _render_mixing(ctx, copied_input, tts_audio, duration_ms)
    revision = uuid.uuid4().hex
    directory = ctx.paths.output_dir / "revisions" / revision
    directory.mkdir(parents=True)
    output = _render_mixing(ctx, copied_input, tts_audio, duration_ms, export_dir=directory)
    ctx.check_pause()
    files = {"video": output, "audio": directory / "final_mix.wav", "qa": directory / f"{copied_input.stem}_vi.qa.json"}
    if (directory / "subtitles.ass").exists() and ctx.config.subtitles.output_sidecar:
        files["subtitles"] = directory / "subtitles.ass"
    write_json_atomic(ctx.paths.output_dir / "published.json", {
        "revision": revision, "content_revision": workflow.audio_revision(ctx.paths.root),
        "files": {kind: ctx.paths.to_relative(path) for kind, path in files.items()},
    })
    return output


def _render_mixing(ctx: StageContext, copied_input: Path, tts_audio: Path, duration_ms: int, *, export_dir: Path | None = None) -> Path:
    logger.info("stage mixing started tts_audio=%s", tts_audio)
    ctx.store.mark_stage(StageName.MIXING, StageStatus.RUNNING)
    ctx.store.save()
    final_audio = (export_dir or ctx.paths.audio_dir) / "final_mix.wav"
    ctx.ffmpeg.mix_commentary_audio(
        ctx.paths.audio_dir / "original.wav",
        tts_audio,
        final_audio,
        original_ducking_db=ctx.config.mixing.original_ducking_db,
        tts_boost_db=ctx.config.mixing.tts_boost_db,
        final_loudness_normalization=ctx.config.mixing.final_loudness_normalization,
    )
    published_video = (export_dir or ctx.paths.output_dir) / f"{copied_input.stem}_vi.mp4"
    output_video = (export_dir or ctx.paths.output_dir) / f"{copied_input.stem}_vi.pending.mp4"
    muxed_video = output_video
    if ctx.config.subtitles.enabled:
        muxed_video = (export_dir or ctx.paths.output_dir) / f"{copied_input.stem}_vi.mux.mp4"
    ctx.ffmpeg.mux_video_audio(copied_input, final_audio, muxed_video)
    subtitle_ass_path: Path | None = None
    if ctx.config.subtitles.enabled:
        try:
            if ctx.config.subtitles.mode != "burn_in":
                raise ValueError(f"Unsupported subtitles.mode: {ctx.config.subtitles.mode}")
            subtitle_ass_path = (export_dir / "subtitles.ass") if export_dir else ctx.paths.artifact_path("subtitles.ass")
            video_width, video_height = _video_dimensions(ctx.ffmpeg.probe(muxed_video))
            words: list[dict[str, Any]] | None = None
            if ctx.paths.artifact_path("word_timeline.v1.json").exists():
                words = ctx.artifact_json("word_timeline.v1.json").get("words", [])
            elif ctx.paths.artifact_path("transcript.v1.json").exists():
                transcript_payload = ctx.artifact_json("transcript.v1.json")
                words = [
                    word
                    for segment in transcript_payload.get("segments", [])
                    if isinstance(segment, dict)
                    for word in segment.get("words", [])
                    if isinstance(word, dict)
                ]
            subtitle_ass_path.write_text(
                render_ass(
                    build_spoken_subtitle_cues(
                        ctx.artifact_json("spoken_cues.v1.json"),
                        words=words,
                        config=ctx.config.subtitles,
                    ),
                    ctx.config.subtitles,
                    video_width=video_width,
                    video_height=video_height,
                ),
                encoding="utf-8",
            )
            ctx.ffmpeg.burn_in_subtitles(muxed_video, subtitle_ass_path, output_video)
        finally:
            muxed_video.unlink(missing_ok=True)
    qa_path = (export_dir or ctx.paths.output_dir) / f"{copied_input.stem}_vi.qa.json"
    tts_manifest_path = ctx.paths.artifact_path("tts_manifest.v2.json")
    tts_manifest = read_json(tts_manifest_path) if tts_manifest_path.exists() else {"segments": []}
    tts_segments = list(tts_manifest.get("segments", []))
    glossary_terms = list(ctx.artifact_json("glossary.locked.json").get("terms", []))
    overflow_values = [int(segment.get("overflow_ms", 0)) for segment in tts_segments]
    drift_values = [
        max(
            abs(int(segment.get("target_start_ms", 0)) + int(segment.get("quality_report", {}).get("leading_silence_ms", 0)) - int(segment.get("original_start_ms", 0))),
            max(0, int(segment.get("target_end_ms", 0)) - int(segment.get("original_end_ms", 0))),
        )
        for segment in tts_segments
    ]
    cer_values = [float(segment.get("semantic_metrics", {}).get("cer", 0.0)) for segment in tts_segments]
    token_recalls = [float(segment.get("semantic_metrics", {}).get("token_recall", 1.0)) for segment in tts_segments]
    semantic_retries = sum(
        1
        for segment in tts_segments
        for attempt in segment.get("quality_attempts", [])
        if attempt.get("semantic_ok") is False
    )
    unused_window_values = [
        max(0, int(segment.get("target_window_ms", 0)) - int(segment.get("tts_duration_ms", 0) / max(1.0, float(segment.get("stretch_ratio", 1.0)))))
        for segment in tts_segments
    ]
    write_json_atomic(
        qa_path,
        {
            "schema_version": "1.0",
            "job_id": ctx.paths.root.name,
            "input_duration_ms": duration_ms,
            "output_duration_ms": ctx.ffmpeg.duration_ms(output_video),
            "segments_total": len(ctx.artifact_json("segments.v1.json")["segments"]),
            "cues_total": len(tts_segments),
            "low_confidence_segments": 0,
            "glossary_terms": len(glossary_terms),
            "tts_overflow_segments": sum(1 for value in overflow_values if value > 0),
            "max_overflow_ms": max(overflow_values, default=0),
            "sync_drift_p95_ms": _percentile(drift_values, 0.95),
            "rephrased_cues": sum(1 for segment in tts_segments if int(segment.get("rephrase_attempts", 0)) > 0),
            "semantic_retries": semantic_retries,
            "semantic_failures": sum(1 for segment in tts_segments if not bool(segment.get("semantic_metrics"))),
            "semantic_cer_p95": _percentile(cer_values, 0.95),
            "semantic_token_recall_min": min(token_recalls, default=1.0),
            "unused_window_total_ms": sum(unused_window_values),
            "overflow_total_ms": sum(overflow_values),
            "warnings": [],
        },
    )
    publisher = StageArtifacts(ctx.paths, ctx.store, ctx.manifest)
    publisher.publish_file(
        stage=StageName.MIXING,
        name="final_audio",
        path=final_audio,
        status=StageStatus.RUNNING,
    )
    publisher.publish_file(
        stage=StageName.MIXING,
        name="qa_report",
        path=qa_path,
        status=StageStatus.RUNNING,
    )
    if subtitle_ass_path is not None and ctx.config.subtitles.output_sidecar:
        publisher.publish_file(
            stage=StageName.MIXING,
            name="subtitle_ass",
            path=subtitle_ass_path,
            status=StageStatus.RUNNING,
        )
    output_video.replace(published_video)
    output_video = published_video
    publisher.publish_file(
        stage=StageName.MIXING,
        name="output_video",
        path=output_video,
        status=StageStatus.COMPLETED,
    )
    logger.info("stage mixing completed output=%s qa=%s", output_video, qa_path)
    return output_video


def _video_dimensions(metadata: dict[str, object]) -> tuple[int, int]:
    streams = metadata.get("streams", [])
    if not isinstance(streams, list):
        return 1920, 1080
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        try:
            width = int(stream.get("width", 1920))
            height = int(stream.get("height", 1080))
        except (TypeError, ValueError):
            return 1920, 1080
        if width > 0 and height > 0:
            return width, height
    return 1920, 1080


def _percentile(values: list[int] | list[float], quantile: float) -> int | float:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1))
    return ordered[index]

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any, Protocol

from dubber.core.enums import LLMRole, TranslationMode
from dubber.core.models import ResolvedStageModelConfig
from dubber.domain.profiles import (
    DomainProfile,
    ProtectedSpan,
    normalize_spoken_text,
    protected_spans_prompt,
    protected_translation_errors,
)
from dubber.llm.payloads import (
    compact_translation_context,
    compact_translation_target,
    minified_json,
    relevant_glossary_terms,
)
from dubber.llm.request_executor import LLMRequestBudgetError
from dubber.translation.glossary import term_applies
from dubber.translation.helpers import (
    TranslationProtectedSpanManualReviewRequired,
    review_override_has_translation_text,
    translation_error_review_item,
    translation_instruction,
    translation_item_from_review_override,
    translation_spoken_text_errors,
    translation_spoken_text_review_item,
    translation_system_prompt,
)
from dubber.translation.response_contract import (
    TranslationResponseContractError,
    canonicalize_translation_response,
    translation_response_schema,
)

if TYPE_CHECKING:
    from dubber.pipeline.stage_context import StageContext
    from dubber.translation.block_builder import TranslationContextBlock


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("«", "»"),
)


@dataclass(frozen=True)
class TranslationBlockRequest:
    block_id: str
    domain: str
    profile: DomainProfile
    block: TranslationContextBlock
    glossary_terms: list[dict[str, object]]
    semantic_protected_spans: dict[str, list[ProtectedSpan]]
    locked_overrides: dict[str, dict[str, object]]
    generate_spoken_text: bool


class TranslationBackend(Protocol):
    def translate_block(
        self,
        request: TranslationBlockRequest,
        *,
        ctx: StageContext,
    ) -> dict[str, object]:
        ...


def build_hy_mt_messages(
    source_text: str,
    *,
    target_language: str = "Vietnamese",
    glossary_pairs: list[tuple[str, str]] | None = None,
    context_text: str = "",
    prompt_style: str = "hy_mt",
    prompt_template: str = "",
    retry_note: str = "",
) -> list[dict[str, str]]:
    """Format user-only chat messages compatible with HY-MT3 and custom MT prompts."""
    pairs = [
        (orig.strip(), tgt.strip())
        for orig, tgt in (glossary_pairs or [])
        if orig.strip() and tgt.strip()
    ]
    dedup_pairs = list(dict.fromkeys(pairs))
    glossary_block = "\n".join(f"{orig} -> {tgt}" for orig, tgt in dedup_pairs)
    clean_context = context_text.strip()
    clean_source = source_text.strip()
    clean_retry = retry_note.strip()

    if prompt_style == "custom":
        content = prompt_template.format(
            source_text=clean_source,
            glossary=glossary_block,
            context=clean_context,
            target_language=target_language,
        )
        if clean_retry:
            content = f"{content}\n\n{clean_retry}"
        return [{"role": "user", "content": content}]

    parts: list[str] = []
    if clean_context:
        parts.append(clean_context)
    if glossary_block:
        parts.append(f"Refer to the following glossary translations:\n{glossary_block}")
    if clean_retry:
        parts.append(clean_retry)
    if clean_context:
        parts.append(
            f"Refer to the context above and translate only the following segment into {target_language}, "
            f"without translating the context or adding explanation:\n\n{clean_source}"
        )
    else:
        parts.append(
            f"Translate the following segment into {target_language}, without additional explanation:\n\n{clean_source}"
        )
    return [{"role": "user", "content": "\n\n".join(parts)}]


def clean_mt_output(text: str, *, source_text: str = "") -> str:
    """Strip reasoning tags, stray outer quotes, and extra newlines from MT output."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    src = source_text.strip()
    for left, right in _QUOTE_PAIRS:
        if len(cleaned) >= 2 and cleaned.startswith(left) and cleaned.endswith(right):
            if not (src.startswith(left) and src.endswith(right)):
                cleaned = cleaned[len(left) : len(cleaned) - len(right)].strip()
                break
    return re.sub(r"\s+", " ", cleaned).strip()


class PlainMTTranslationBackend:
    """Translation stage backend for dedicated plain-text MT models (e.g. HY-MT3)."""

    def __init__(self, resolved: ResolvedStageModelConfig) -> None:
        self.config = resolved

    def translate_block(
        self,
        request: TranslationBlockRequest,
        *,
        ctx: StageContext,
    ) -> dict[str, object]:
        concurrency = ctx.require_concurrency()
        executor = ctx.require_llm_executor()
        segments_out: list[dict[str, object]] = []
        prior_context_texts: list[str] = [
            str(item.get("source_text", "")).strip()
            for item in request.block.context_before
            if str(item.get("source_text", "")).strip()
        ]

        for source in request.block.target_segments:
            segment_id = str(source["segment_id"])
            source_text = str(source.get("source_text", ""))
            spans = request.semantic_protected_spans.get(segment_id, [])

            override = request.locked_overrides.get(segment_id)
            if override is not None and review_override_has_translation_text(override):
                item = translation_item_from_review_override(segment_id, override)
                if not request.generate_spoken_text:
                    item.pop("spoken_text", None)
                segments_out.append(item)
                if source_text.strip():
                    prior_context_texts.append(source_text.strip())
                continue

            if not source_text.strip():
                empty_item: dict[str, object] = {
                    "segment_id": segment_id,
                    "display_text": "",
                    "vi_text": "",
                    "used_terms": [],
                    "length_ratio": 0.0,
                    "translation_warnings": [],
                }
                if request.generate_spoken_text:
                    empty_item["spoken_text"] = ""
                segments_out.append(empty_item)
                continue

            glossary_pairs = self._glossary_pairs_for_segment(
                source=source,
                glossary_terms=request.glossary_terms,
                spans=spans,
                force_protected=False,
            )
            context_text = (
                " ".join(prior_context_texts[-2:])
                if self.config.include_context and prior_context_texts
                else ""
            )

            display_text = self._translate_one(
                executor=executor,
                concurrency=concurrency,
                segment_id=segment_id,
                source_text=source_text,
                glossary_pairs=glossary_pairs,
                context_text=context_text,
            )
            errors = protected_translation_errors(source_text, display_text, spans)
            if errors:
                forced_pairs = self._glossary_pairs_for_segment(
                    source=source,
                    glossary_terms=request.glossary_terms,
                    spans=spans,
                    force_protected=True,
                )
                retry_note = self._build_protected_retry_note(errors, spans)
                display_text = self._translate_one(
                    executor=executor,
                    concurrency=concurrency,
                    segment_id=segment_id,
                    source_text=source_text,
                    glossary_pairs=forced_pairs,
                    context_text=context_text,
                    retry_note=retry_note,
                )
                errors = protected_translation_errors(source_text, display_text, spans)
                if errors:
                    raise TranslationProtectedSpanManualReviewRequired(
                        segment_id=segment_id,
                        errors=errors,
                        review_item=translation_error_review_item(
                            source,
                            {"display_text": display_text, "vi_text": display_text},
                            errors=errors,
                            protected_spans=spans,
                        ),
                    )

            used_terms = [
                str(term.get("original", "")).strip()
                for term in request.glossary_terms
                if bool(term.get("locked", False))
                and str(term.get("original", "")).strip()
                and str(term.get("vietnamese", "")).strip()
                and term_applies(source_text, str(term.get("original", "")).strip())
                and str(term.get("vietnamese", "")).strip().lower() in display_text.lower()
            ]
            used_terms = list(dict.fromkeys(used_terms))
            length_ratio = round(len(display_text) / max(1, len(source_text.strip())), 3)

            item_out: dict[str, object] = {
                "segment_id": segment_id,
                "display_text": display_text,
                "vi_text": display_text,
                "used_terms": used_terms,
                "length_ratio": length_ratio,
                "translation_warnings": [],
            }
            if request.generate_spoken_text:
                item_out["spoken_text"] = normalize_spoken_text(display_text, spans)
            segments_out.append(item_out)
            prior_context_texts.append(source_text.strip())

        return {
            "schema_version": "1.0",
            "segments": segments_out,
        }

    @staticmethod
    def _build_protected_retry_note(errors: list[str], spans: list[ProtectedSpan]) -> str:
        required_displays = list(
            dict.fromkeys(
                f"{span.to_dict().get('canonical', '')} -> {span.to_dict().get('display') or span.to_dict().get('canonical', '')}"
                for span in spans
                if span.to_dict().get("canonical")
            )
        )
        forbidden_terms = list(
            dict.fromkeys(
                str(val).strip()
                for span in spans
                for val in span.to_dict().get("forbidden", [])
                if str(val).strip()
            )
        )
        parts = [f"Correction required ({'; '.join(errors)})."]
        if required_displays:
            parts.append("Keep exact notation: " + ", ".join(required_displays) + ".")
        if forbidden_terms:
            parts.append("Never use forbidden terms: " + ", ".join(forbidden_terms) + ".")
        return " ".join(parts)

    def _glossary_pairs_for_segment(
        self,
        *,
        source: dict[str, object],
        glossary_terms: list[dict[str, object]],
        spans: list[ProtectedSpan],
        force_protected: bool,
    ) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        if self.config.include_glossary:
            relevant = relevant_glossary_terms(
                glossary_terms,
                targets=[source],
                protected_spans_by_id={str(source["segment_id"]): protected_spans_prompt(spans)},
            )
            for term in relevant:
                orig = str(term.get("original", "")).strip()
                vi = str(term.get("vietnamese", "")).strip()
                if orig and vi:
                    pairs.append((orig, vi))
        if self.config.include_glossary or force_protected:
            for span in spans:
                span_dict = span.to_dict()
                canonical = str(span_dict.get("canonical", "")).strip()
                display = str(span_dict.get("display", "")).strip() or canonical
                if canonical and display:
                    pairs.append((canonical, display))
        return pairs

    def _translate_one(
        self,
        *,
        executor: Any,
        concurrency: Any,
        segment_id: str,
        source_text: str,
        glossary_pairs: list[tuple[str, str]],
        context_text: str,
        retry_note: str = "",
    ) -> str:
        messages = build_hy_mt_messages(
            source_text,
            target_language=self.config.target_language,
            glossary_pairs=glossary_pairs,
            context_text=context_text,
            prompt_style=self.config.prompt_style,
            prompt_template=self.config.prompt_template,
            retry_note=retry_note,
        )
        raw_text = asyncio.run(
            concurrency.run_llm_role(
                LLMRole.TRANSLATION.value,
                lambda: executor.execute_text(
                    LLMRole.TRANSLATION.value,
                    messages,
                    sampling=self.config.sampling,
                    unit_ids=[segment_id],
                ),
            )
        )
        cleaned = clean_mt_output(raw_text, source_text=source_text)
        if not cleaned:
            raise ValueError(f"{segment_id}: plain MT translation returned empty output")
        return cleaned


class StructuredLLMTranslationBackend:
    """Existing structured-JSON LLM block translation backend."""

    def translate_block(
        self,
        request: TranslationBlockRequest,
        *,
        ctx: StageContext,
    ) -> dict[str, object]:
        concurrency = ctx.require_concurrency()
        executor = ctx.require_llm_executor()
        block = request.block
        target_ids = [str(segment["segment_id"]) for segment in block.target_segments]
        collected: dict[str, dict[str, object]] = {}
        targets_by_id = {str(item["segment_id"]): item for item in block.target_segments}
        for segment_id in target_ids:
            override = request.locked_overrides.get(segment_id)
            if override is not None and review_override_has_translation_text(override):
                collected[segment_id] = translation_item_from_review_override(segment_id, override)

        protected_retry_used: set[str] = set()
        protected_retry_messages: dict[str, list[str]] = {}
        contract_retry_instruction = ""
        max_attempts = max(2, ctx.config.runtime.retry_max_attempts)

        def request_missing(
            segment_ids: list[str],
            retry_instruction: str,
            *,
            include_context: bool = True,
        ) -> dict[str, object]:
            compact_targets = [compact_translation_target(targets_by_id[segment_id]) for segment_id in segment_ids]
            compact_before = (
                [compact_translation_context(value) for value in block.context_before]
                if include_context
                else []
            )
            compact_after = (
                [compact_translation_context(value) for value in block.context_after]
                if include_context
                else []
            )
            relevant_terms = relevant_glossary_terms(
                request.glossary_terms,
                targets=compact_targets,
                context=[*compact_before, *compact_after],
                protected_spans_by_id={
                    segment_id: protected_spans_prompt(request.semantic_protected_spans.get(segment_id, []))
                    for segment_id in segment_ids
                },
            )
            if not ctx.config.llm_optimization.enabled:
                compact_targets = [targets_by_id[segment_id] for segment_id in segment_ids]
                compact_before = list(block.context_before) if include_context else []
                compact_after = list(block.context_after) if include_context else []
                relevant_terms = list(request.glossary_terms)
            try:
                return asyncio.run(
                    concurrency.run_llm_role(
                        LLMRole.TRANSLATION.value,
                        lambda: executor.execute(
                            LLMRole.TRANSLATION.value,
                            translation_system_prompt(
                                request.domain,
                                request.profile,
                                retry_instruction=retry_instruction,
                                generate_spoken_text=request.generate_spoken_text,
                            ),
                            minified_json(
                                {
                                    "instruction": translation_instruction(
                                        generate_spoken_text=request.generate_spoken_text
                                    ),
                                    "domain": request.domain,
                                    "domain_profile": request.profile.artifact_id,
                                    "domain_profile_summary": request.profile.prompt_summary,
                                    "target_segments": compact_targets,
                                    "context_before": compact_before,
                                    "context_after": compact_after,
                                    "protected_spans": {
                                        segment_id: protected_spans_prompt(
                                            request.semantic_protected_spans.get(segment_id, [])
                                        )
                                        for segment_id in segment_ids
                                    },
                                    "glossary": relevant_terms,
                                }
                            ),
                            translation_response_schema(
                                target_segment_ids=segment_ids,
                                generate_spoken_text=request.generate_spoken_text,
                            ),
                            response_name="translation_output",
                            response_description="Vietnamese translation segments.",
                            unit_ids=segment_ids,
                        ),
                    )
                )
            except LLMRequestBudgetError:
                if include_context and (block.context_before or block.context_after):
                    return request_missing(
                        segment_ids,
                        retry_instruction,
                        include_context=False,
                    )
                if len(segment_ids) == 1:
                    raise
                midpoint = len(segment_ids) // 2
                left = request_missing(
                    segment_ids[:midpoint],
                    retry_instruction,
                    include_context=False,
                )
                right = request_missing(
                    segment_ids[midpoint:],
                    retry_instruction,
                    include_context=False,
                )
                return {
                    "segments": [
                        *list(left.get("segments", [])),
                        *list(right.get("segments", [])),
                    ]
                }

        for attempt in range(1, max_attempts + 1):
            missing = [segment_id for segment_id in target_ids if segment_id not in collected]
            if not missing:
                break
            retry_instruction = ""
            if attempt > 1:
                protected_details = [
                    f"{segment_id}: " + "; ".join(protected_retry_messages.get(segment_id, []))
                    for segment_id in missing
                    if protected_retry_messages.get(segment_id)
                ]
                if protected_details:
                    retry_instruction = (
                        "Protected notation correction required: "
                        + " | ".join(protected_details)
                        + ". Keep every listed protected notation in the requested display/spoken form; do not translate symbols into ordinary words."
                    )
                if contract_retry_instruction:
                    retry_instruction = f"{retry_instruction} {contract_retry_instruction}".strip()
            try:
                result = canonicalize_translation_response(
                    request_missing(missing, retry_instruction),
                    target_segment_ids=missing,
                    allow_extra_segments=True,
                    require_all_segments=False,
                )
            except TranslationResponseContractError as exc:
                contract_retry_instruction = (
                    f"Response contract correction required: {exc}. Return each requested segment exactly once; "
                    "use display_text as the canonical text and omit legacy vi_text."
                )
                if attempt < max_attempts:
                    continue
                raise
            for item in result.get("segments", []):
                segment_id = str(item.get("segment_id", ""))
                if segment_id not in missing:
                    continue
                vi_text = str(item.get("display_text") or item.get("vi_text") or "")
                errors = protected_translation_errors(
                    str(targets_by_id[segment_id].get("source_text", "")),
                    vi_text,
                    request.semantic_protected_spans.get(segment_id, []),
                )
                if errors:
                    override = request.locked_overrides.get(segment_id)
                    if override is not None and review_override_has_translation_text(override):
                        collected[segment_id] = translation_item_from_review_override(segment_id, override)
                        continue
                    if segment_id in protected_retry_used:
                        raise TranslationProtectedSpanManualReviewRequired(
                            segment_id=segment_id,
                            errors=errors,
                            review_item=translation_error_review_item(
                                targets_by_id[segment_id],
                                item,
                                errors=errors,
                                protected_spans=request.semantic_protected_spans.get(segment_id, []),
                            ),
                        )
                    protected_retry_used.add(segment_id)
                    protected_retry_messages[segment_id] = errors
                    continue
                if request.generate_spoken_text:
                    spoken_errors = translation_spoken_text_errors(
                        vi_text,
                        str(item.get("spoken_text") or ""),
                        request.semantic_protected_spans.get(segment_id, []),
                    )
                    if spoken_errors:
                        override = request.locked_overrides.get(segment_id)
                        if override is not None and review_override_has_translation_text(override):
                            collected[segment_id] = translation_item_from_review_override(segment_id, override)
                            continue
                        if segment_id in protected_retry_used:
                            raise TranslationProtectedSpanManualReviewRequired(
                                segment_id=segment_id,
                                errors=spoken_errors,
                                review_item=translation_spoken_text_review_item(
                                    targets_by_id[segment_id],
                                    item,
                                    errors=spoken_errors,
                                    protected_spans=request.semantic_protected_spans.get(segment_id, []),
                                ),
                            )
                        protected_retry_used.add(segment_id)
                        protected_retry_messages[segment_id] = spoken_errors
                        continue
                collected[segment_id] = item
        missing = [segment_id for segment_id in target_ids if segment_id not in collected]
        if missing:
            raise ValueError(
                f"Translation response missing segment_ids after {max_attempts} attempts: {', '.join(missing[:5])}"
            )
        return {
            "schema_version": "1.0",
            "segments": [collected[segment_id] for segment_id in target_ids],
        }


def build_translation_backend(resolved: ResolvedStageModelConfig) -> TranslationBackend:
    if resolved.mode == TranslationMode.MT_PLAIN.value:
        return PlainMTTranslationBackend(resolved)
    return StructuredLLMTranslationBackend()

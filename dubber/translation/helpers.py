from __future__ import annotations

from dubber.domain.profiles import DomainProfile, ProtectedSpan, normalize_spoken_text


class TranslationProtectedSpanManualReviewRequired(ValueError):
    def __init__(self, *, segment_id: str, errors: list[str], review_item: dict[str, object]) -> None:
        super().__init__(f"protected span violation for {segment_id}: {'; '.join(errors)}")
        self.segment_id = segment_id
        self.errors = errors
        self.review_item = review_item


def translation_system_prompt(
    domain: str,
    profile: DomainProfile | None = None,
    retry_instruction: str = "",
    *,
    generate_spoken_text: bool = True,
) -> str:
    if profile is not None and profile.profile_id != "generic":
        profile_lines = [f"Domain profile {profile.artifact_id}: {profile.prompt_summary}"]
        if generate_spoken_text:
            profile_lines.append(
                "Only entries in protected_spans have binding pronunciation rules; use their exact display/spoken forms and do not invent pronunciation rules for other tokens."
            )
        else:
            profile_lines.extend(
                [
                    "Protected calculus notation is binding: do not translate dr/dx/dy/dt as English abbreviations, doctor, bác sĩ, or tiến sĩ.",
                    "Produce subtitle/display translation only. The pipeline derives spoken_text deterministically from display_text and protected notation.",
                ]
            )
        profile_text = "\n".join(profile_lines) + "\n"
    else:
        profile_text = ""
    spoken_text_guidance = (
        "TEXT FIELDS:\n"
        "- display_text is the canonical natural subtitle text and may preserve suitable notation.\n"
        "- spoken_text is the TTS-ready version of display_text: keep the same words and meaning, changing only tokens with an explicit non-empty protected_spans spoken value.\n"
        "- Preserve English technical terms, code, identifiers, library names, model names, API names, and command names exactly as written in display_text.\n"
        "- Do not split English words or code identifiers into individual letters. Do not transliterate English technical terms into Vietnamese phonetic spellings.\n"
        "- For example, keep env.reset, action_space, Gymnasium, and PyTorch unchanged.\n"
        "- Change or spell out an acronym, symbol, formula, variable, or unit only when protected_spans provides a non-empty spoken value; use that value exactly. Otherwise copy the token unchanged from display_text.\n"
        if generate_spoken_text
        else (
            "TEXT FIELDS:\n"
            "- Produce canonical display_text subtitle translation only.\n"
            "- The pipeline derives spoken_text deterministically from display_text and protected notation.\n"
        )
    )
    retry_text = f"\n{retry_instruction.strip()}\n" if retry_instruction.strip() else ""
    return (
        f"ROLE: Translate target_segments from a {domain} educational video transcript into natural Vietnamese dubbing text.\n"
        f"{profile_text}"
        "PRIORITY: protected_spans (binding display/spoken values) > locked glossary > domain profile > general style guidance.\n"
        "SCOPE AND CONTEXT:\n"
        "- Translate only target_segments. Never output, quote, summarize, or merge text from context_before or context_after.\n"
        "- Use context only to resolve meaning, references, sentence continuations, terminology, and tone.\n"
        "- For a mid-sentence boundary, write a natural continuation without repeating words or ideas already covered by neighboring context.\n"
        "TRANSLATION QUALITY:\n"
        "- Preserve the complete meaning, factual relationships, negation, emphasis, names, numbers, and technical details; do not add explanations absent from the source.\n"
        "- Translate the intended idea, not individual words or English syntax. Use concise, idiomatic Vietnamese that an instructor would naturally say aloud.\n"
        "- Reorder or simplify clauses only when meaning and emphasis remain intact.\n"
        "TERMINOLOGY:\n"
        "- Treat protected_spans as exact binding constraints. Use a locked glossary translation when its original appears or unambiguously applies.\n"
        "- Preserve names, formulas, symbols, variables, units, numbers, code, and identifiers accurately. Never turn notation into an unrelated ordinary word or title.\n"
        f"{spoken_text_guidance}"
        "FINAL CHECK:\n"
        "- Keep display_text concise enough for the segment duration when possible, but never drop technical meaning merely to shorten it.\n"
        "- When max_syllables is specified in target_segments, aim for natural phrasing within that syllable budget.\n"
        "- List only glossary original terms actually used in used_terms. Report uncertainty, missing context, or timing risk in translation_warnings; otherwise use an empty array.\n"
        "- Before responding, verify meaning, terminology, and protected spans."
        f"{retry_text}"
    )


def translation_instruction(*, generate_spoken_text: bool = True) -> str:
    if generate_spoken_text:
        return (
            "Translate every target segment. For each segment, provide canonical display_text and "
            "spoken_text as its TTS-ready form under the protected_spans rules."
        )
    return "Translate every target segment. For each segment, provide canonical display_text."


def translation_error_review_item(
    source: dict[str, object],
    provider_item: dict[str, object],
    *,
    errors: list[str],
    protected_spans: list[ProtectedSpan],
) -> dict[str, object]:
    cue_id = str(source["segment_id"])
    display_text = str(provider_item.get("display_text") or provider_item.get("vi_text") or "")
    spoken_text = normalize_spoken_text(display_text, protected_spans) if display_text else ""
    protected = [span.to_dict() for span in protected_spans]
    start_ms = int(source.get("start_ms", 0))
    end_ms = int(source.get("end_ms", start_ms))
    return {
        "cue_id": cue_id,
        "reason": "translation_protected_span_review_required",
        "error": "; ".join(errors),
        "source_text_raw": str(source.get("source_text_raw", source.get("source_text", ""))),
        "source_text_normalized": str(source.get("source_text", "")),
        "display_text": display_text,
        "spoken_text": spoken_text,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": int(source.get("duration_ms", end_ms - start_ms)),
        "protected_spans": protected,
        "risk_flags": list(dict.fromkeys([*list(source.get("risk_flags", [])), "translation_protected_span_violation"])),
        "review_overrides": {
            "source_text_normalized": str(source.get("source_text", "")),
            "display_text": display_text,
            "spoken_text": spoken_text,
            "protected_spans": protected,
            "start_ms": start_ms,
            "end_ms": end_ms,
        },
    }


def translation_spoken_text_errors(
    display_text: str,
    spoken_text: str,
    protected_spans: list[ProtectedSpan],
) -> list[str]:
    if not display_text.strip():
        return []
    errors: list[str] = []
    if not spoken_text.strip():
        errors.append("spoken_text is required when display_text is not empty")
    display_lower = display_text.lower()
    spoken_lower = spoken_text.lower()
    for span in protected_spans:
        item = span.to_dict()
        canonical = str(item.get("canonical", "")).strip()
        expected_spoken = str(item.get("spoken", "")).strip().lower()
        forbidden = [str(value).lower() for value in item.get("forbidden", []) if str(value).strip()]
        for value in forbidden:
            if value in display_lower:
                errors.append(f"protected span {canonical} was translated as forbidden term {value} in display_text")
            if value in spoken_lower:
                errors.append(f"protected span {canonical} was translated as forbidden term {value} in spoken_text")
        if expected_spoken and expected_spoken not in spoken_lower:
            errors.append(f"protected span {canonical} must appear in spoken_text as {expected_spoken}")
    return errors


def translation_spoken_text_review_item(
    source: dict[str, object],
    provider_item: dict[str, object],
    *,
    errors: list[str],
    protected_spans: list[ProtectedSpan],
) -> dict[str, object]:
    cue_id = str(source["segment_id"])
    display_text = str(provider_item.get("display_text") or provider_item.get("vi_text") or "")
    spoken_text = str(provider_item.get("spoken_text") or "")
    protected = [span.to_dict() for span in protected_spans]
    start_ms = int(source.get("start_ms", 0))
    end_ms = int(source.get("end_ms", start_ms))
    risk_flags = list(dict.fromkeys([*list(source.get("risk_flags", [])), "translation_spoken_text_invalid"]))
    return {
        "cue_id": cue_id,
        "reason": "translation_spoken_text_review_required",
        "error": "; ".join(errors),
        "source_text_raw": str(source.get("source_text_raw", source.get("source_text", ""))),
        "source_text_normalized": str(source.get("source_text", "")),
        "display_text": display_text,
        "spoken_text": spoken_text,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": int(source.get("duration_ms", end_ms - start_ms)),
        "protected_spans": protected,
        "risk_flags": risk_flags,
        "review_overrides": {
            "source_text_normalized": str(source.get("source_text", "")),
            "display_text": display_text,
            "spoken_text": spoken_text,
            "protected_spans": protected,
            "start_ms": start_ms,
            "end_ms": end_ms,
        },
    }


def review_override_has_translation_text(override: dict[str, object]) -> bool:
    return any(str(override.get(key, "")).strip() for key in ("display_text", "vi_text", "spoken_text"))


def translation_item_from_review_override(segment_id: str, override: dict[str, object]) -> dict[str, object]:
    display_text = str(override.get("display_text") or override.get("vi_text") or "")
    warnings = override.get("translation_warnings", [])
    return {
        "segment_id": segment_id,
        "vi_text": display_text,
        "display_text": display_text,
        "spoken_text": str(override.get("spoken_text") or display_text),
        "used_terms": list(override.get("used_terms", [])) if isinstance(override.get("used_terms", []), list) else [],
        "length_ratio": float(override.get("length_ratio", 1.0) or 1.0),
        "translation_warnings": list(dict.fromkeys([
            *(warnings if isinstance(warnings, list) else []),
            "manual_review_locked",
        ])),
    }

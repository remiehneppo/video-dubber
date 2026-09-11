from __future__ import annotations

from copy import deepcopy
from typing import Any


TRANSLATION_PROMPT_VERSION = "translation-prompt-v2"
TRANSLATION_PAYLOAD_VERSION = "translation-payload-v2"
TRANSLATION_RESPONSE_CONTRACT_VERSION = "translation-response-v2"


class TranslationResponseContractError(ValueError):
    pass


def translation_response_schema(
    *,
    target_segment_ids: list[str] | None = None,
    generate_spoken_text: bool = True,
) -> dict[str, object]:
    segment_id_schema: dict[str, object] = {"type": "string"}
    if target_segment_ids is not None:
        segment_id_schema["enum"] = list(target_segment_ids)
    properties: dict[str, object] = {
        "segment_id": segment_id_schema,
        # Legacy compatibility only. New responses use display_text as the
        # canonical subtitle field and the pipeline materializes vi_text.
        "vi_text": {"type": "string"},
        "display_text": {"type": "string"},
        "used_terms": {"type": "array", "uniqueItems": True, "items": {"type": "string"}},
        "length_ratio": {"type": "number", "minimum": 0},
        "translation_warnings": {"type": "array", "items": {"type": "string"}},
    }
    required = [
        "segment_id",
        "display_text",
        "used_terms",
        "length_ratio",
        "translation_warnings",
    ]
    if generate_spoken_text:
        properties["spoken_text"] = {"type": "string"}
        required.insert(2, "spoken_text")
    segments_schema: dict[str, object] = {
        "type": "array",
        "uniqueItems": True,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": properties,
            "required": required,
        },
    }
    if target_segment_ids is not None:
        segments_schema["minItems"] = len(target_segment_ids)
        segments_schema["maxItems"] = len(target_segment_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {"segments": segments_schema},
        "required": ["segments"],
    }


def canonicalize_translation_response(
    payload: dict[str, Any],
    *,
    target_segment_ids: list[str],
    allow_extra_segments: bool = False,
    require_all_segments: bool = True,
) -> dict[str, Any]:
    result = deepcopy(payload)
    segments = result.get("segments")
    if not isinstance(segments, list):
        raise TranslationResponseContractError("translation response segments must be an array")
    expected = list(target_segment_ids)
    actual: list[str] = []
    for index, item in enumerate(segments):
        if not isinstance(item, dict):
            raise TranslationResponseContractError(f"translation segment {index} must be an object")
        segment_id = str(item.get("segment_id", ""))
        actual.append(segment_id)
        display_text = item.get("display_text")
        legacy_text = item.get("vi_text")
        if display_text is None and isinstance(legacy_text, str):
            # Read compatibility for pre-v2 artifacts and lightweight custom
            # providers. The concrete provider's v2 schema still requires
            # display_text on every new network response.
            display_text = legacy_text
            item["display_text"] = display_text
        if not isinstance(display_text, str):
            raise TranslationResponseContractError(f"{segment_id or index}: missing display_text")
        if legacy_text is not None and legacy_text != display_text:
            raise TranslationResponseContractError(
                f"{segment_id or index}: vi_text conflicts with canonical display_text"
            )
        item["vi_text"] = display_text
    if len(actual) != len(set(actual)):
        raise TranslationResponseContractError("translation response contains duplicate segment_ids")
    if allow_extra_segments:
        segments = [item for item in segments if str(item.get("segment_id", "")) in set(expected)]
        result["segments"] = segments
        actual = [str(item.get("segment_id", "")) for item in segments]
    if require_all_segments and (set(actual) != set(expected) or len(actual) != len(expected)):
        raise TranslationResponseContractError(
            "translation response segment_ids do not match requested target_segment_ids"
        )
    if not require_all_segments and any(segment_id not in set(expected) for segment_id in actual):
        raise TranslationResponseContractError("translation response contains unexpected segment_ids")
    return result

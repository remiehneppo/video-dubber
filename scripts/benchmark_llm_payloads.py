from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from dubber.core.config import load_config_mapping
from dubber.domain.profiles import detect_protected_spans, load_domain_profile, protected_spans_prompt
from dubber.llm.payloads import (
    compact_glossary_segment,
    compact_translation_context,
    compact_translation_target,
    minified_json,
    relevant_glossary_terms,
)
from dubber.pipeline.stages import (
    _glossary_instruction,
    _glossary_response_schema,
    _glossary_system_prompt,
    _semantic_gate_batch_response_schema,
    _semantic_gate_response_schema,
    _translation_instruction,
    _translation_response_schema,
    _translation_system_prompt,
)
from dubber.translation.block_builder import build_translation_context_blocks


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _prompt_chars(system: str, payload: object, schema: dict[str, object], *, embedded: bool) -> int:
    schema_chars = len(minified_json(schema)) if embedded else 0
    return len(system) + len(minified_json(payload)) + schema_chars


def _load_job_config(job: Path):
    resolved = _read(job / "config.resolved.json")
    snapshot = resolved.get("config_snapshot", resolved)
    if not isinstance(snapshot, dict):
        raise ValueError("config.resolved.json config_snapshot must be an object")
    return load_config_mapping(snapshot)


def benchmark(job: Path) -> dict[str, object]:
    config = _load_job_config(job)
    domain = config.project.domain or "general"
    profile = load_domain_profile(domain, explicit_profile=config.project.domain_profile)
    transcript = _read(job / "artifacts" / "transcript.v1.json")["segments"]
    source_units = _read(job / "artifacts" / "source_sentences.v2.json")["semantic_units"]
    translated = _read(job / "artifacts" / "translated.v3.json")
    translated_by_id = {
        str(item["segment_id"]): item
        for item in translated.get("semantic_units", [])
    }
    glossary = _read(job / "artifacts" / "glossary.locked.json")["terms"]
    settings = config.translation
    glossary_blocks = build_translation_context_blocks(
        transcript,
        min_context_words=settings.min_context_words,
        max_context_words=settings.max_context_words,
        context_overlap_words=settings.context_overlap_words,
        target_segment_count=settings.target_segment_count,
    )
    translation_blocks = build_translation_context_blocks(
        source_units,
        min_context_words=settings.min_context_words,
        max_context_words=settings.max_context_words,
        context_overlap_words=settings.context_overlap_words,
        target_segment_count=settings.target_segment_count,
    )
    glossary_system = _glossary_system_prompt(domain, profile)
    translation_system = _translation_system_prompt(
        domain,
        profile,
        generate_spoken_text=settings.generate_spoken_text,
    )
    glossary_schema = _glossary_response_schema()
    translation_schema = _translation_response_schema(
        generate_spoken_text=settings.generate_spoken_text
    )
    flow_chars = {
        "baseline": {"glossary": 0, "translation": 0, "semantic_gate": 0},
        "optimized": {"glossary": 0, "translation": 0, "semantic_gate": 0},
    }
    flow_requests = {
        "baseline": {"glossary": 0, "translation": 0, "semantic_gate": 0},
        "optimized": {"glossary": 0, "translation": 0, "semantic_gate": 0},
    }
    max_prompt_chars = {"baseline": 0, "optimized": 0}
    for block in glossary_blocks:
        segments = list(block.all_segments)
        ids = [str(item["segment_id"]) for item in segments]
        spans = {
            unit_id: protected_spans_prompt(
                detect_protected_spans(str(item.get("source_text", "")), profile)
            )
            for unit_id, item in zip(ids, segments)
        }
        invariant = {
            "instruction": _glossary_instruction(),
            "domain": domain,
            "domain_profile": profile.artifact_id,
            "domain_profile_summary": profile.prompt_summary,
            "protected_spans": spans,
        }
        old_payload = {**invariant, "segments": segments}
        new_payload = {
            **invariant,
            "segments": [
                compact_glossary_segment({**dict(item), "protected_spans": spans[unit_id]})
                for item, unit_id in zip(segments, ids)
            ],
        }
        baseline_chars = _prompt_chars(
            glossary_system, old_payload, glossary_schema, embedded=True
        )
        optimized_chars = _prompt_chars(
            glossary_system, new_payload, glossary_schema, embedded=False
        )
        flow_chars["baseline"]["glossary"] += baseline_chars
        flow_chars["optimized"]["glossary"] += optimized_chars
        max_prompt_chars["baseline"] = max(max_prompt_chars["baseline"], baseline_chars)
        max_prompt_chars["optimized"] = max(max_prompt_chars["optimized"], optimized_chars)
        flow_requests["baseline"]["glossary"] += 1
        flow_requests["optimized"]["glossary"] += 1
    for block in translation_blocks:
        targets = list(block.target_segments)
        before = list(block.context_before)
        after = list(block.context_after)
        ids = [str(item["segment_id"]) for item in targets]
        span_map = {
            unit_id: list(item.get("protected_spans", []))
            for unit_id, item in zip(ids, targets)
        }
        invariant = {
            "instruction": _translation_instruction(
                generate_spoken_text=settings.generate_spoken_text
            ),
            "required_target_segment_ids": ids,
            "domain": domain,
            "domain_profile": profile.artifact_id,
            "domain_profile_summary": profile.prompt_summary,
            "protected_spans": span_map,
        }
        old_payload = {
            **invariant,
            "target_segments": targets,
            "context_before": before,
            "context_after": after,
            "glossary": glossary,
        }
        compact_targets = [compact_translation_target(item) for item in targets]
        compact_context = [
            compact_translation_context(item)
            for item in [*before, *after]
        ]
        new_payload = {
            **invariant,
            "target_segments": compact_targets,
            "context_before": [compact_translation_context(item) for item in before],
            "context_after": [compact_translation_context(item) for item in after],
            "glossary": relevant_glossary_terms(
                glossary,
                targets=compact_targets,
                context=compact_context,
                protected_spans_by_id=span_map,
            ),
        }
        baseline_chars = _prompt_chars(
            translation_system, old_payload, translation_schema, embedded=True
        )
        optimized_chars = _prompt_chars(
            translation_system, new_payload, translation_schema, embedded=False
        )
        flow_chars["baseline"]["translation"] += baseline_chars
        flow_chars["optimized"]["translation"] += optimized_chars
        max_prompt_chars["baseline"] = max(max_prompt_chars["baseline"], baseline_chars)
        max_prompt_chars["optimized"] = max(max_prompt_chars["optimized"], optimized_chars)
        flow_requests["baseline"]["translation"] += 1
        flow_requests["optimized"]["translation"] += 1
    gate_units = [
        {
            "semantic_unit_id": str(unit["segment_id"]),
            "source_text": str(unit.get("source_text", "")),
            "translated_text": str(translated_by_id[str(unit["segment_id"])].get("display_text", "")),
        }
        for unit in source_units
        if bool(
            (translated_by_id.get(str(unit["segment_id"]), {}).get("semantic_validation") or {}).get(
                "gate_required", False
            )
        )
    ]
    single_system = "Judge whether the Vietnamese translation preserves all meaning in the English semantic unit."
    for unit in gate_units:
        request_chars = _prompt_chars(
            single_system,
            {**unit, "minimum_confidence": 0.90},
            _semantic_gate_response_schema(),
            embedded=True,
        )
        flow_chars["baseline"]["semantic_gate"] += request_chars
        max_prompt_chars["baseline"] = max(max_prompt_chars["baseline"], request_chars)
        flow_requests["baseline"]["semantic_gate"] += 1
    batch_size = config.llm_optimization.semantic_gate_batch_size
    batch_system = "Judge whether each Vietnamese translation preserves all meaning in its English semantic unit."
    for index in range(0, len(gate_units), batch_size):
        request_chars = _prompt_chars(
            batch_system,
            {"minimum_confidence": 0.90, "units": gate_units[index:index + batch_size]},
            _semantic_gate_batch_response_schema(),
            embedded=False,
        )
        flow_chars["optimized"]["semantic_gate"] += request_chars
        max_prompt_chars["optimized"] = max(max_prompt_chars["optimized"], request_chars)
        flow_requests["optimized"]["semantic_gate"] += 1
    baseline = sum(flow_chars["baseline"].values())
    optimized = sum(flow_chars["optimized"].values())
    reduction = 1.0 - optimized / max(1, baseline)
    return {
        "fixture": job.name,
        "measured_from": [
            "config.resolved.json",
            "artifacts/transcript.v1.json",
            "artifacts/source_sentences.v2.json",
            "artifacts/glossary.locked.json",
            "artifacts/translated.v3.json",
        ],
        "semantic_gate_units": len(gate_units),
        "prompt_chars": {
            **flow_chars,
            "baseline_total": baseline,
            "optimized_total": optimized,
            "reduction_ratio": round(reduction, 6),
            "estimated_input_tokens_baseline": (baseline + 3) // 4,
            "estimated_input_tokens_optimized": (optimized + 3) // 4,
        },
        "request_count": {
            **flow_requests,
            "baseline_total": sum(flow_requests["baseline"].values()),
            "optimized_total": sum(flow_requests["optimized"].values()),
        },
        "max_prompt_chars": max_prompt_chars,
        "configured_caps": {
            "max_prompt_chars": config.llm_optimization.max_prompt_chars,
            "max_request_bytes": config.llm_optimization.max_request_bytes,
        },
    }


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: benchmark_llm_payloads.py JOB_WORKSPACE")
    print(json.dumps(benchmark(Path(sys.argv[1])), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

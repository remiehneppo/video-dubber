from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from dubber.core.config import load_config_mapping
from dubber.core.models import DubberConfig, LLMOptimizationConfig, LLMServiceConfig, ProjectConfig
from dubber.core.paths import WorkspacePaths
from dubber.domain.profiles import load_domain_profile
from dubber.llm.payloads import (
    compact_glossary_segment,
    compact_translation_context,
    compact_translation_target,
    minified_json,
    relevant_glossary_terms,
)
from dubber.llm.request_executor import LLMRequestBudgetError, LLMRequestExecutor
from dubber.llm.schema import schema_errors
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.stage_context import StageContext
from dubber.pipeline.stages import (
    _run_translation_semantic_gate_batch,
    _semantic_validation_identity,
    _translation_input_checksum,
    run_translation,
)
from dubber.providers.factory import ProviderBundle
from dubber.providers.llm_openai_compatible import (
    LLMStructuredOutputError,
    LLMStructuredResult,
    OpenAICompatibleLLMProvider,
)
from dubber.translation.response_contract import (
    TranslationResponseContractError,
    canonicalize_translation_response,
    translation_response_schema,
)
from scripts.benchmark_llm_payloads import _load_job_config


def test_compact_dtos_are_deterministic_and_drop_repeated_metadata() -> None:
    segment = {
        "segment_id": "s1",
        "source_text": "Use PyTorch 2.0.",
        "duration_ms": 1200,
        "start_ms": 100,
        "end_ms": 1300,
        "words": [{"text": "Use"}],
        "risk_flags": ["x"],
        "protected_spans": [{"canonical": "PyTorch", "spoken": ""}],
    }

    assert compact_glossary_segment(segment) == {
        "segment_id": "s1",
        "source_text": "Use PyTorch 2.0.",
        "protected_spans": [{"canonical": "PyTorch", "spoken": ""}],
    }
    assert compact_translation_target(segment) == {
        "segment_id": "s1",
        "source_text": "Use PyTorch 2.0.",
        "duration_ms": 1200,
    }
    assert compact_translation_context(segment) == {
        "segment_id": "s1",
        "source_text": "Use PyTorch 2.0.",
    }
    assert minified_json({"z": 1, "a": 2}) == '{"a":2,"z":1}'


def test_glossary_relevance_preserves_target_and_protected_terms() -> None:
    terms = [
        {"term_id": "z", "original": "unused", "vietnamese": "x", "source_segments": ["far"]},
        {"term_id": "b", "original": "PyTorch", "vietnamese": "PyTorch", "source_segments": []},
        {"term_id": "a", "original": "gradient", "vietnamese": "gradient", "source_segments": ["target"]},
        {"term_id": "c", "original": "optimizer", "vietnamese": "bộ tối ưu", "source_segments": ["context"]},
    ]

    selected = relevant_glossary_terms(
        terms,
        targets=[{"segment_id": "target", "source_text": "Apply the gradient."}],
        context=[{"segment_id": "context", "source_text": "Choose an optimizer."}],
        protected_spans_by_id={"target": [{"canonical": "PyTorch"}]},
    )

    assert [item["term_id"] for item in selected] == ["a", "b", "c"]
    assert all(item["target_bound"] for item in selected[:2])
    assert selected[2]["target_bound"] is False



def test_schema_errors_enforces_response_cardinality_identity_and_bounds() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "segments": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "uniqueItems": True,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "segment_id": {"type": "string", "enum": ["a", "b"]},
                        "text": {"type": "string", "minLength": 1, "maxLength": 4},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["segment_id", "text", "confidence"],
                },
            }
        },
        "required": ["segments"],
    }

    assert not schema_errors(
        {
            "segments": [
                {"segment_id": "a", "text": "mot", "confidence": 0.5},
                {"segment_id": "b", "text": "hai", "confidence": 1},
            ]
        },
        schema,
    )
    errors = schema_errors(
        {"segments": [{"segment_id": "outside", "text": "", "confidence": 2}]},
        schema,
    )
    assert any("fewer than minItems" in error for error in errors)
    assert any("not in enum" in error for error in errors)
    assert any("shorter than minLength" in error for error in errors)
    assert any("greater than maximum" in error for error in errors)


def test_schema_errors_rejects_duplicate_array_items() -> None:
    schema = {
        "type": "array",
        "uniqueItems": True,
        "items": {"type": "string"},
    }

    assert any("array items must be unique" in error for error in schema_errors(["same", "same"], schema))


class _NeverCalledProvider:
    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        raise AssertionError("network must not be called for an over-budget request")


def test_executor_rejects_single_unit_before_network() -> None:
    executor = LLMRequestExecutor(
        _NeverCalledProvider(),
        LLMOptimizationConfig(enabled=True, max_prompt_chars=10, max_request_bytes=1_000),
    )
    with pytest.raises(LLMRequestBudgetError) as error:
        asyncio.run(
            executor.execute(
                "translation",
                "system prompt",
                "{}",
                {"type": "object"},
                response_name="x",
                response_description="x",
                unit_ids=["unit-1"],
            )
        )
    assert error.value.unit_ids == ["unit-1"]


class _UsageProvider:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    async def complete_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        *,
        response_name: str,
        response_description: str,
        max_tokens: int,
        schema_mode: str,
    ) -> dict:
        self.kwargs = {"max_tokens": max_tokens, "schema_mode": schema_mode}
        return LLMStructuredResult(
            {"ok": True},
            usage={
                "prompt_tokens": 25,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
        )


def test_executor_records_usage_without_prompt_or_secret(tmp_path: Path) -> None:
    provider = _UsageProvider()
    executor = LLMRequestExecutor(
        provider,
        LLMOptimizationConfig(enabled=True, schema_mode="lean_fallback"),
        artifacts_dir=tmp_path / "artifacts",
        raw_dir=tmp_path / "raw",
    )
    asyncio.run(
        executor.execute(
            "semantic_gate",
            "secret-system-value",
            '{"secret":"do-not-store"}',
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
            response_name="gate",
            response_description="gate",
            unit_ids=["u1"],
        )
    )

    artifact = (tmp_path / "artifacts" / "llm_usage.v1.json").read_text()
    ledger = (tmp_path / "raw" / "llm_usage.ledger.v1.json").read_text()
    assert "secret-system-value" not in artifact + ledger
    assert "do-not-store" not in artifact + ledger
    summary = json.loads(artifact)
    assert summary["flows"]["semantic_gate"]["prompt_tokens"] == 25
    assert summary["flows"]["semantic_gate"]["cached_tokens"] == 10
    assert provider.kwargs == {"max_tokens": 2048, "schema_mode": "lean_fallback"}


def test_legacy_config_defaults_to_safe_compatibility_mode() -> None:
    config = load_config_mapping({})

    assert config.llm_optimization.enabled is False
    assert config.llm_optimization.schema_mode == "embedded"


def test_translation_contract_accepts_missing_legacy_vi_text_and_materializes_it() -> None:
    schema = translation_response_schema(target_segment_ids=["u1"])
    required = schema["properties"]["segments"]["items"]["required"]
    assert "display_text" in required
    assert "vi_text" not in required

    canonical = canonicalize_translation_response(
        {"segments": [{
            "segment_id": "u1",
            "display_text": "Dùng PyTorch.",
            "spoken_text": "Dùng PyTorch.",
            "used_terms": ["PyTorch"],
            "length_ratio": 1.0,
            "translation_warnings": [],
        }]},
        target_segment_ids=["u1"],
    )
    assert canonical["segments"][0]["vi_text"] == "Dùng PyTorch."

    with pytest.raises(TranslationResponseContractError, match="conflicts"):
        canonicalize_translation_response(
            {"segments": [{"segment_id": "u1", "display_text": "mới", "vi_text": "cũ"}]},
            target_segment_ids=["u1"],
        )


class _FailingProvider:
    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
        raise LLMStructuredOutputError(
            "invalid", content="secret output", body="secret body", kind="schema_validation"
        )


def test_executor_preserves_existing_ledger_and_records_failure_without_content(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "llm_usage.ledger.v1.json").write_text(json.dumps({
        "schema_version": "1.0",
        "requests": [{"flow": "old", "network_attempts": 1}],
    }), encoding="utf-8")
    executor = LLMRequestExecutor(
        _FailingProvider(), LLMOptimizationConfig(), artifacts_dir=tmp_path / "artifacts", raw_dir=raw
    )
    with pytest.raises(LLMStructuredOutputError):
        asyncio.run(executor.execute(
            "translation", "system secret", "user secret", {"type": "object"},
            response_name="translation", response_description="translation", unit_ids=["u1"],
        ))

    ledger_text = (raw / "llm_usage.ledger.v1.json").read_text(encoding="utf-8")
    ledger = json.loads(ledger_text)["requests"]
    assert [item["flow"] for item in ledger] == ["old", "translation"]
    assert ledger[-1]["status"] == "failed"
    assert ledger[-1]["error_type"] == "LLMStructuredOutputError"
    assert "secret" not in ledger_text


def test_provider_uses_lean_schema_then_one_embedded_fallback_and_extracts_usage() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"value":"ok"}'}}],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 5},
                },
            },
        )

    provider = OpenAICompatibleLLMProvider(
        base_url="https://example.test/v1",
        api_key="secret",
        model="model",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    result = asyncio.run(
        provider.complete_structured_json(
            "system",
            "user",
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
            response_name="value",
            response_description="value",
            max_tokens=77,
        )
    )

    assert result == {"value": "ok"}
    assert len(requests) == 2
    assert requests[0]["messages"][0]["content"] == "system"
    assert "JSON Schema" in requests[1]["messages"][0]["content"]
    assert "REPAIR ONLY" in requests[1]["messages"][1]["content"]
    assert "Previous invalid JSON/output" in requests[1]["messages"][1]["content"]
    assert requests[0]["max_tokens"] == 77
    assert result.schema_fallback is True
    assert result.network_attempts == 2
    assert result.usage["prompt_tokens"] == 30


def test_provider_normalizes_malformed_envelope_to_structured_error() -> None:
    provider = OpenAICompatibleLLMProvider(
        base_url="https://example.test/v1",
        api_key="secret",
        model="model",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json="wrong envelope"))
        ),
    )
    with pytest.raises(LLMStructuredOutputError, match="envelope"):
        asyncio.run(provider.complete_json("system", "user", {"type": "object"}))


class _BatchGateProvider:
    def __init__(self, decisions: list[dict[str, object]]) -> None:
        self.decisions = decisions

    async def complete_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        *,
        response_name: str,
        response_description: str,
    ) -> dict:
        return {"decisions": self.decisions}


def _stage_context(tmp_path: Path, provider: object, job_id: str = "job") -> StageContext:
    paths = WorkspacePaths.create(tmp_path, job_id)
    store = CheckpointStore.create(paths.job_state_file, job_id=job_id, input_file=Path("input/video.mp4"))
    return StageContext(
        paths=paths,
        store=store,
        manifest=ArtifactManifest.create(job_id, paths.manifest_file),
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=provider, tts=object()),
    )


def test_semantic_batch_marks_missing_and_duplicate_ids_for_individual_fallback(tmp_path: Path) -> None:
    provider = _BatchGateProvider([
        {
            "semantic_unit_id": "u1",
            "equivalent": True,
            "missing_facts": [],
            "changed_facts": [],
            "confidence": 0.99,
        },
        {
            "semantic_unit_id": "u2",
            "equivalent": True,
            "missing_facts": [],
            "changed_facts": [],
            "confidence": 0.99,
        },
        {
            "semantic_unit_id": "u2",
            "equivalent": True,
            "missing_facts": [],
            "changed_facts": [],
            "confidence": 0.99,
        },
        {
            "semantic_unit_id": "wrong",
            "equivalent": True,
            "missing_facts": [],
            "changed_facts": [],
            "confidence": 0.99,
        },
    ])
    ctx = _stage_context(tmp_path, provider)
    items = [
        {
            "source": {"segment_id": unit_id, "source_text": f"source {unit_id}"},
            "translated": {"segment_id": unit_id, "display_text": f"target {unit_id}"},
        }
        for unit_id in ("u1", "u2", "u3")
    ]

    decisions, fallback_ids = _run_translation_semantic_gate_batch(ctx, items)

    assert list(decisions) == ["u1"]
    assert fallback_ids == ["u2", "u3"]


class _TranslationAndGateProvider:
    def __init__(self) -> None:
        self.calls = 0
        self.translation_targets: list[dict[str, object]] = []

    async def complete_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        *,
        response_name: str,
        response_description: str,
    ) -> dict:
        self.calls += 1
        payload = json.loads(user_prompt)
        if "units" in payload:
            return {
                "decisions": [
                    {
                        "semantic_unit_id": item["semantic_unit_id"],
                        "equivalent": True,
                        "missing_facts": [],
                        "changed_facts": [],
                        "confidence": 0.99,
                    }
                    for item in payload["units"]
                ]
            }
        if "translated_text" in payload:
            return {
                "equivalent": True,
                "missing_facts": [],
                "changed_facts": [],
                "confidence": 0.99,
            }
        self.translation_targets = list(payload["target_segments"])
        return {
            "segments": [
                {
                    "segment_id": item["segment_id"],
                    "vi_text": "API 2 giữ nguyên.",
                    "display_text": "API 2 giữ nguyên.",
                    "spoken_text": "API 2 giữ nguyên.",
                    "used_terms": [],
                    "length_ratio": 1.0,
                    "translation_warnings": [],
                }
                for item in payload["target_segments"]
            ]
        }


class _NoNetworkProvider:
    async def complete_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        *,
        response_name: str,
        response_description: str,
    ) -> dict:
        raise AssertionError("unchanged resume must not call the LLM")


def test_semantic_checkpoint_resume_makes_zero_network_calls(tmp_path: Path) -> None:
    first_provider = _TranslationAndGateProvider()
    ctx = _stage_context(tmp_path, first_provider, "resume")
    ctx.config = DubberConfig(project=ProjectConfig(domain="AI"))
    transcript = {
        "schema_version": "1.0",
        "segments": [{
            "segment_id": "seg_000001",
            "start_ms": 0,
            "end_ms": 3000,
            "duration_ms": 3000,
            "source_text_raw": "API 2 remains unchanged.",
            "source_text": "API 2 remains unchanged.",
            "risk_flags": [],
            "words": [
                {"text": "API", "start_ms": 0, "end_ms": 500},
                {"text": "2", "start_ms": 600, "end_ms": 900},
                {"text": "remains", "start_ms": 1000, "end_ms": 1600},
                {"text": "unchanged.", "start_ms": 1700, "end_ms": 2800},
            ],
        }],
    }
    ctx.paths.artifact_path("transcript.v1.json").write_text(json.dumps(transcript), encoding="utf-8")
    ctx.paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "status": "locked", "terms": []}),
        encoding="utf-8",
    )

    assert run_translation(ctx) is False
    assert first_provider.calls >= 2
    checkpoint = json.loads(
        ctx.paths.artifact_path("semantic_validation.checkpoints.v1.json").read_text()
    )
    assert checkpoint["entries"]["semantic_000001"]["report"]["gate_provenance"]["accepted"] is True

    # Simulate a pre-versioned translation checkpoint. Compatible completed
    # raw blocks must be validated and migrated instead of translated again.
    translation_checkpoint_path = ctx.paths.artifact_path("translation_blocks.v1.json")
    translation_checkpoint = json.loads(translation_checkpoint_path.read_text())
    translation_checkpoint["input_checksum"] = _translation_input_checksum(
        first_provider.translation_targets,
        [],
        ctx,
        domain_profile=load_domain_profile("AI").artifact_id,
        include_contract_versions=False,
    )
    translation_checkpoint_path.write_text(json.dumps(translation_checkpoint), encoding="utf-8")

    resumed = StageContext(
        paths=ctx.paths,
        store=ctx.store,
        manifest=ctx.manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=_NoNetworkProvider(), tts=object()),
        config=ctx.config,
    )
    assert run_translation(resumed) is False

    ctx.paths.artifact_path("semantic_validation.checkpoints.v1.json").unlink()
    hydrated = StageContext(
        paths=ctx.paths,
        store=ctx.store,
        manifest=ctx.manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=_NoNetworkProvider(), tts=object()),
        config=ctx.config,
    )
    assert run_translation(hydrated) is False
    hydrated_checkpoint = json.loads(
        ctx.paths.artifact_path("semantic_validation.checkpoints.v1.json").read_text()
    )
    assert hydrated_checkpoint["entries"]["semantic_000001"]["hydrated_from"] == "translated.v3.json"


def test_single_semantic_unit_overflow_creates_review_artifact(tmp_path: Path) -> None:
    ctx = _stage_context(tmp_path, _NoNetworkProvider(), "overflow")
    ctx.config = DubberConfig(
        project=ProjectConfig(domain="AI"),
            llm_optimization=LLMOptimizationConfig(
                enabled=True,
                max_prompt_chars=100,
            max_request_bytes=98_304,
        ),
    )
    source = "One indivisible semantic unit " + ("PyTorch " * 80)
    ctx.paths.artifact_path("transcript.v1.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "segments": [{
                "segment_id": "seg_000001",
                "start_ms": 0,
                "end_ms": 3000,
                "duration_ms": 3000,
                "source_text_raw": source,
                "source_text": source,
                "risk_flags": [],
                "words": [{"text": source, "start_ms": 0, "end_ms": 3000}],
            }],
        }),
        encoding="utf-8",
    )
    ctx.paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "status": "locked", "terms": []}),
        encoding="utf-8",
    )

    assert run_translation(ctx) is True
    review = json.loads(ctx.paths.artifact_path("review.required.json").read_text())
    assert review["cues"][0]["reason"] == "llm_request_budget_review_required"
    assert "llm_request_budget_exceeded" in review["cues"][0]["risk_flags"]


def test_real_artifact_token_regression_fixture_stays_below_acceptance_thresholds() -> None:
    fixture = json.loads(
        Path("tests/fixtures/llm_token_regression_job_d50dd6f77757.json").read_text()
    )

    assert fixture["reduction_ratio"] >= 0.70
    assert fixture["optimized"]["prompt_chars"] <= fixture["baseline"]["prompt_chars"] * 0.30
    assert fixture["optimized"]["request_count"] <= fixture["baseline"]["request_count"]
    assert fixture["optimized"]["max_prompt_chars"] <= fixture["caps"]["max_prompt_chars"]
    assert fixture["semantic_gate_units"] == 310


def test_benchmark_loads_versioned_resolved_config_snapshot(tmp_path: Path) -> None:
    (tmp_path / "config.resolved.json").write_text(json.dumps({
        "schema_version": "2.0",
        "config_path": "/not/available/config.yaml",
        "config_snapshot": {
            "project": {"domain": "AI"},
            "llm_optimization": {"enabled": True, "schema_mode": "lean_fallback"},
        },
    }), encoding="utf-8")

    config = _load_job_config(tmp_path)

    assert config.project.domain == "AI"
    assert config.llm_optimization.enabled is True
    assert config.llm_optimization.schema_mode == "lean_fallback"


def test_semantic_identity_invalidates_source_translation_glossary_and_model_independently(
    tmp_path: Path,
) -> None:
    ctx = _stage_context(tmp_path, _NeverCalledProvider(), "identity")
    source = {
        "segment_id": "u1",
        "source_text": "Use API 2.",
        "duration_ms": 1000,
        "risk_flags": [],
        "protected_spans": [],
    }
    translated = {
        "segment_id": "u1",
        "display_text": "Dùng API 2.",
        "spoken_text": "Dùng API 2.",
        "used_terms": ["API"],
    }
    glossary = [{
        "term_id": "api",
        "original": "API",
        "vietnamese": "API",
        "source_segments": ["u1"],
        "locked": True,
    }]
    base = _semantic_validation_identity(source, translated, glossary, ctx)

    source_changed = _semantic_validation_identity(
        {**source, "source_text": "Use API 3."}, translated, glossary, ctx
    )
    translation_changed = _semantic_validation_identity(
        source, {**translated, "display_text": "Dùng API 2 an toàn."}, glossary, ctx
    )
    glossary_changed = _semantic_validation_identity(
        source,
        translated,
        [{**glossary[0], "vietnamese": "giao diện API"}],
        ctx,
    )
    ctx.config = DubberConfig(llm_service=LLMServiceConfig(model="different-model"))
    model_changed = _semantic_validation_identity(source, translated, glossary, ctx)

    assert source_changed["source_checksum"] != base["source_checksum"]
    assert source_changed["translation_checksum"] == base["translation_checksum"]
    assert translation_changed["translation_checksum"] != base["translation_checksum"]
    assert glossary_changed["glossary_checksum"] != base["glossary_checksum"]
    assert model_changed["model"] != base["model"]
    assert len({
        base["checksum"],
        source_changed["checksum"],
        translation_changed["checksum"],
        glossary_changed["checksum"],
        model_changed["checksum"],
    }) == 5

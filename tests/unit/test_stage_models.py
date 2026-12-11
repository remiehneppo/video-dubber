from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import httpx
import pytest
import yaml

import cli
from dubber.core.config import load_config, load_config_mapping
from dubber.core.io import read_json
from dubber.core.models import (
    DubberConfig,
    DubbingCueConfig,
    LLMOptimizationConfig,
    LLMSamplingParams,
    LLMServiceConfig,
    LLM_STAGE_ROLES,
    ProjectConfig,
    StageModelConfig,
    TranslationConfig,
)
from dubber.core.paths import WorkspacePaths
from dubber.domain.profiles import detect_protected_spans, load_domain_profile
from dubber.llm.request_executor import LLMRequestExecutor
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.job_manager import JobManager, RunOptions
from dubber.pipeline.stage_context import StageContext
from dubber.pipeline.stages import (
    TranslationProtectedSpanManualReviewRequired,
    _source_plan_input_checksum,
    _translation_input_checksum,
    run_translation,
)
from dubber.providers.factory import (
    ProviderBundle,
    ProviderConfigError,
    build_provider_bundle,
    validate_provider_config,
)
from dubber.providers.llama_cpp_server import (
    LlamaCppServerLLMProvider,
    LlamaCppServerManager,
    _format_url_host,
    list_gguf_models,
    resolve_gguf_model_path,
)
from dubber.providers.llm_openai_compatible import LLMTextResult, OpenAICompatibleLLMProvider
from dubber.translation.backends import (
    PlainMTTranslationBackend,
    TranslationBlockRequest,
    build_hy_mt_messages,
    clean_mt_output,
)
from dubber.translation.block_builder import TranslationContextBlock


def _base_services_raw() -> dict:
    return {
        "asr_service": {"base_url": "https://asr.test/v1", "api_key": "secret-asr", "model": "asr-default"},
        "llm_service": {"base_url": "https://llm.test/v1", "api_key": "secret-llm", "model": "flash", "temperature": 0.4},
        "tts_service": {"base_url": "https://tts.test/v1", "api_key": "secret-tts", "model": "tts-default"},
    }


def test_stage_models_config_inheritance_and_validation(tmp_path: Path) -> None:
    gguf = tmp_path / "Hy-MT3-1.8B-en-vi-Q8_0.gguf"
    gguf.write_bytes(b"GGUF")
    raw = {
        **_base_services_raw(),
        "stage_models": {
            "translation": {
                "provider": "llama_cpp_server",
                "mode": "mt_plain",
                "model_path": str(tmp_path),
                "model": gguf.name,
                "temperature": 0.7,
                "top_p": 0.6,
                "top_k": 20,
                "repeat_penalty": 1.05,
                "parallel": 3,
                "gpu_layers": 32,
            }
        },
    }
    config = load_config_mapping(raw)

    tr = config.resolve_stage_model("translation")
    assert tr.inherited is False
    assert tr.provider == "llama_cpp_server"
    assert tr.mode == "mt_plain"
    assert tr.model == gguf.name
    assert tr.gpu_layers == "32"
    assert tr.temperature == 0.7

    gate = config.resolve_stage_model("semantic_gate")
    assert gate.inherited is True
    assert gate.provider == "openai_compatible"
    assert gate.mode == "llm_json"
    assert gate.model == "flash"
    assert gate.base_url == "https://llm.test/v1"

    with pytest.raises(ValueError, match="Unsupported stage_models roles"):
        load_config_mapping({**_base_services_raw(), "stage_models": {"unknown_role": {"model": "x"}}})

    with pytest.raises(ValueError, match="Unsupported stage_models.translation config keys"):
        load_config_mapping({**_base_services_raw(), "stage_models": {"translation": {"bogus": 1}}})

    with pytest.raises(ValueError, match="only supported for translation"):
        load_config_mapping({**_base_services_raw(), "stage_models": {"semantic_gate": {"mode": "mt_plain"}}})

    with pytest.raises(ValueError, match="prompt_template"):
        load_config_mapping({
            **_base_services_raw(),
            "stage_models": {"translation": {"prompt_style": "custom", "prompt_template": "missing placeholder"}},
        })


def test_resolve_gguf_model_path_and_listing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No .gguf files"):
        resolve_gguf_model_path(str(empty_dir))

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    m1 = single_dir / "model-a.gguf"
    m1.write_bytes(b"GGUF")
    assert resolve_gguf_model_path(str(m1)) == m1
    assert resolve_gguf_model_path(str(single_dir)) == m1
    assert list_gguf_models(str(single_dir)) == ["model-a.gguf"]
    assert list_gguf_models(str(m1)) == ["model-a.gguf"]

    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    m2 = multi_dir / "model-b.gguf"
    m3 = multi_dir / "model-c.gguf"
    m2.write_bytes(b"GGUF")
    m3.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="Multiple .gguf files"):
        resolve_gguf_model_path(str(multi_dir))
    assert resolve_gguf_model_path(str(multi_dir), "model-c") == m3
    assert resolve_gguf_model_path(str(multi_dir), "model-b.gguf") == m2
    assert list_gguf_models(str(multi_dir)) == ["model-b.gguf", "model-c.gguf"]


def test_llama_cpp_server_lazy_lifecycle_and_early_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gguf = tmp_path / "hy-mt.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr("dubber.providers.llama_cpp_server.resolve_llama_server_binary", lambda *_: "/usr/bin/llama-server")
    monkeypatch.setattr("dubber.providers.llama_cpp_server._find_free_port", lambda *_: 45123)

    spawned_cmds: list[list[str]] = []
    terminated: list[bool] = []

    class FakeProc:
        def __init__(self, *, exit_immediately: bool = False) -> None:
            self.exit_immediately = exit_immediately
            self.closed = False

        def poll(self):
            if self.exit_immediately:
                return 1
            return 0 if self.closed else None

        def terminate(self) -> None:
            self.closed = True
            terminated.append(True)

        def wait(self, timeout: int | None = None) -> int:
            self.closed = True
            return 0

        def kill(self) -> None:
            self.closed = True

    def fake_popen(cmd, **kwargs):
        spawned_cmds.append(list(cmd))
        return FakeProc(exit_immediately=False)

    monkeypatch.setattr("dubber.providers.llama_cpp_server.subprocess.Popen", fake_popen)

    class FakeSyncClient:
        def __init__(self, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def get(self, url: str) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr("dubber.providers.llama_cpp_server.httpx.Client", FakeSyncClient)

    manager = LlamaCppServerManager(gguf_path=gguf, ctx_size=4096, gpu_layers="auto", parallel=2)
    provider = LlamaCppServerLLMProvider(model=gguf.name, manager=manager)

    # Not started until first inference request
    assert spawned_cmds == []

    async def fake_post(self_client, url: str, **kwargs):
        assert url == "http://127.0.0.1:45123/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Xin chào"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    result = asyncio.run(provider.complete_text([{"role": "user", "content": "Hello"}], temperature=0.7))
    assert str(result) == "Xin chào"
    assert result.usage == {"prompt_tokens": 10, "completion_tokens": 3}
    assert len(spawned_cmds) == 1
    assert "-m" in spawned_cmds[0] and str(gguf) in spawned_cmds[0]
    assert "--jinja" in spawned_cmds[0]

    # Second call reuses running server
    asyncio.run(provider.complete_text([{"role": "user", "content": "World"}]))
    assert len(spawned_cmds) == 1

    provider.close()
    assert terminated == [True]

    # Early exit surfaces stderr diagnostics
    def failing_popen(cmd, **kwargs):
        stderr = kwargs["stderr"]
        stderr.write(b"failed to load gguf model")
        stderr.flush()
        return FakeProc(exit_immediately=True)

    monkeypatch.setattr("dubber.providers.llama_cpp_server.subprocess.Popen", failing_popen)
    bad_manager = LlamaCppServerManager(gguf_path=gguf, startup_timeout_sec=2)
    with pytest.raises(RuntimeError, match="failed to load gguf model"):
        bad_manager.ensure_started()
    bad_manager.close()


def test_provider_bundle_routing_dedup_and_executor_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gguf = tmp_path / "mt.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr("dubber.providers.llama_cpp_server.resolve_llama_server_binary", lambda *_: "/usr/bin/llama-server")

    config = load_config_mapping({
        **_base_services_raw(),
        "stage_models": {
            "translation": {
                "provider": "llama_cpp_server",
                "mode": "mt_plain",
                "model_path": str(gguf),
            },
            "semantic_gate": {
                "provider": "openai_compatible",
                "model": "flash",
            },
            "semantic_retry": {
                "provider": "openai_compatible",
                "base_url": "https://retry.test/v1",
                "api_key": "secret-retry",
                "model": "strong-retry",
            },
        },
    })
    bundle = build_provider_bundle(config)
    try:
        assert bundle.llm.model == "flash"
        assert bundle.llm_for("glossary") is bundle.llm
        assert bundle.llm_for("semantic_gate") is bundle.llm  # deduplicated identical endpoint+model
        assert bundle.llm_for("semantic_retry").model == "strong-retry"
        assert isinstance(bundle.llm_for("translation"), LlamaCppServerLLMProvider)
        assert isinstance(bundle.translator, PlainMTTranslationBackend)
    finally:
        bundle.close()

    # Backward compatibility with 3-arg construction
    legacy = ProviderBundle(asr=object(), llm="default-llm", tts=object())
    assert legacy.llm_for("translation") == "default-llm"
    legacy.close()

    # Executor routes execute_text and execute to role providers + records model telemetry
    class DummyMT:
        model = "hy-mt3"

        async def complete_text(self, messages, **kwargs):
            return LLMTextResult("Xin chào", usage={"prompt_tokens": 5, "completion_tokens": 2})

    class DummyGate:
        model = "flash-gate"

        async def complete_structured_json(self, system_prompt, user_prompt, schema, **kwargs):
            return {"equivalent": True, "missing_facts": [], "changed_facts": [], "confidence": 0.99}

    artifacts_dir = tmp_path / "artifacts"
    raw_dir = tmp_path / "raw"
    artifacts_dir.mkdir()
    raw_dir.mkdir()
    exec_bundle = ProviderBundle(
        asr=object(),
        llm=DummyGate(),
        tts=object(),
        role_llms={"translation": DummyMT(), "semantic_gate": DummyGate()},
    )
    executor = LLMRequestExecutor(
        exec_bundle.llm,
        LLMOptimizationConfig(enabled=True, usage_telemetry=True),
        artifacts_dir=artifacts_dir,
        raw_dir=raw_dir,
        provider_resolver=exec_bundle.llm_for,
    )
    mt_out = asyncio.run(executor.execute_text("translation", [{"role": "user", "content": "Hello"}], unit_ids=["seg_1"]))
    gate_out = asyncio.run(executor.execute(
        "semantic_gate",
        "Judge",
        "Check",
        {"type": "object"},
        response_name="gate",
        response_description="gate",
        unit_ids=["seg_1"],
    ))
    assert mt_out == "Xin chào"
    assert gate_out["equivalent"] is True
    ledger = read_json(raw_dir / "llm_usage.ledger.v1.json")["requests"]
    assert [(item["flow"], item["model"]) for item in ledger] == [
        ("translation", "hy-mt3"),
        ("semantic_gate", "flash-gate"),
    ]


def test_hy_mt_prompt_and_clean_output() -> None:
    plain = build_hy_mt_messages("Hello world.")
    assert len(plain) == 1 and plain[0]["role"] == "user"
    assert "Translate the following segment into Vietnamese" in plain[0]["content"]

    with_all = build_hy_mt_messages(
        "Compute gradient descent.",
        glossary_pairs=[("gradient descent", "hạ dốc gradient")],
        context_text="Earlier we discussed loss functions.",
    )
    content = with_all[0]["content"]
    assert "Earlier we discussed loss functions." in content
    assert "gradient descent -> hạ dốc gradient" in content
    assert "Refer to the context above and translate only the following segment" in content

    custom = build_hy_mt_messages(
        "Hello",
        glossary_pairs=[("A", "B")],
        context_text="Prev",
        target_language="Vietnamese",
        prompt_style="custom",
        prompt_template="Lang={target_language} Ctx={context} Gloss={glossary} Text={source_text}",
    )
    assert custom == [{"role": "user", "content": "Lang=Vietnamese Ctx=Prev Gloss=A -> B Text=Hello"}]

    assert clean_mt_output("<think>reasoning</think>\n  \"Xin chào\n  thế giới!\"  ", source_text="Hello world!") == "Xin chào thế giới!"
    assert clean_mt_output('"Quoted"', source_text='"Quoted"') == '"Quoted"'


def test_plain_mt_backend_protected_span_retry_and_escalation(tmp_path: Path) -> None:
    profile = load_domain_profile("calculus", explicit_profile="calculus")
    resolved = DubberConfig(
        stage_models={
            "translation": StageModelConfig(
                provider="openai_compatible",
                mode="mt_plain",
                base_url="https://mt.test/v1",
                api_key="k",
                model="hy-mt",
            )
        }
    ).resolve_stage_model("translation")
    backend = PlainMTTranslationBackend(resolved)

    class RetryingMT:
        model = "hy-mt"

        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []

        async def complete_text(self, messages, **kwargs):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return LLMTextResult("bác sĩ trên dx")  # forbidden 'bác sĩ' for dr/dx
            return LLMTextResult("tính dr trên dx")

    paths = WorkspacePaths.create(tmp_path, "job_mt_retry")
    store = CheckpointStore.create(paths.job_state_file, job_id="job_mt_retry", input_file=Path("input/v.mp4"))
    manifest = ArtifactManifest.create("job_mt_retry", paths.manifest_file)
    mt = RetryingMT()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=object(), tts=object(), role_llms={"translation": mt}),
        config=DubberConfig(),
    )
    source_seg = {"segment_id": "cue_0001", "source_text": "Consider dr/dx here.", "start_ms": 0, "end_ms": 2000}
    spans = detect_protected_spans("Consider dr/dx here.", profile)
    assert spans
    result = backend.translate_block(
        TranslationBlockRequest(
            block_id="block_000001",
            domain="calculus",
            profile=profile,
            block=TranslationContextBlock(target_segments=[source_seg], context_before=[], context_after=[]),
            glossary_terms=[],
            semantic_protected_spans={"cue_0001": spans},
            locked_overrides={},
            generate_spoken_text=True,
        ),
        ctx=ctx,
    )
    assert len(mt.calls) == 2
    assert mt.calls[0][0]["content"] != mt.calls[1][0]["content"]
    assert "Correction required" in mt.calls[1][0]["content"]
    assert "bác sĩ" in mt.calls[1][0]["content"]
    seg = result["segments"][0]
    assert seg["display_text"] == "tính dr trên dx"
    assert seg["spoken_text"] == "tính d r trên d x"

    class AlwaysForbiddenMT:
        model = "hy-mt"

        async def complete_text(self, messages, **kwargs):
            return LLMTextResult("bác sĩ")

    ctx_fail = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=object(), llm=object(), tts=object(), role_llms={"translation": AlwaysForbiddenMT()}),
        config=DubberConfig(),
    )
    with pytest.raises(TranslationProtectedSpanManualReviewRequired):
        backend.translate_block(
            TranslationBlockRequest(
                block_id="block_000001",
                domain="calculus",
                profile=profile,
                block=TranslationContextBlock(target_segments=[source_seg], context_before=[], context_after=[]),
                glossary_terms=[],
                semantic_protected_spans={"cue_0001": spans},
                locked_overrides={},
                generate_spoken_text=True,
            ),
            ctx=ctx_fail,
        )


def test_run_translation_separates_plain_mt_from_llm_validator_and_checksums(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_split_models")
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "segments": [
                {
                    "segment_id": "seg_000001",
                    "source_chunk_id": "wchunk_000001",
                    "start_ms": 0,
                    "end_ms": 2500,
                    "duration_ms": 2500,
                    "source_text_raw": "Set learning rate to 0.01.",
                    "source_text": "Set learning rate to 0.01.",
                    "timestamp_source": "word",
                    "risk_flags": [],
                    "words": [
                        {"text": "Set", "start_ms": 0, "end_ms": 400},
                        {"text": "learning", "start_ms": 450, "end_ms": 900},
                        {"text": "rate", "start_ms": 950, "end_ms": 1300},
                        {"text": "to", "start_ms": 1350, "end_ms": 1600},
                        {"text": "0.01.", "start_ms": 1700, "end_ms": 2500},
                    ],
                },
            ],
        }),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "domain": "ai_programming",
            "status": "locked",
            "terms": [
                {
                    "term_id": "t1",
                    "original": "learning rate",
                    "vietnamese": "tốc độ học",
                    "locked": True,
                    "source_segments": ["seg_000001"],
                }
            ],
        }),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_split_models", input_file=Path("input/v.mp4"))
    manifest = ArtifactManifest.create("job_split_models", paths.manifest_file)

    mt_calls: list[list[dict[str, str]]] = []
    validator_calls: list[str] = []

    class FakePlainMT:
        model = "Hy-MT3-1.8B"

        async def complete_text(self, messages, **kwargs):
            mt_calls.append(messages)
            return LLMTextResult("Đặt tốc độ học thành 0.01.")

    class FakeValidatorLLM:
        model = "flash"

        async def complete_structured_json(self, system_prompt, user_prompt, schema, *, response_name, **kwargs):
            validator_calls.append(response_name)
            if response_name == "semantic_boundary_output":
                return {"word_indices": [4], "confidence": 0.99}
            if response_name == "translation_semantic_gate_output":
                return {"equivalent": True, "missing_facts": [], "changed_facts": [], "confidence": 0.98}
            raise AssertionError(f"Unexpected structured call on validator LLM: {response_name}")

    config = DubberConfig(
        project=ProjectConfig(domain="ai_programming", domain_profile="ai_programming"),
        dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        translation=TranslationConfig(generate_spoken_text=True),
        llm_service=LLMServiceConfig(provider="openai_compatible", base_url="https://llm.test/v1", api_key="k", model="flash"),
        stage_models={
            "translation": StageModelConfig(
                provider="openai_compatible",
                mode="mt_plain",
                base_url="https://mt.test/v1",
                api_key="k",
                model="Hy-MT3-1.8B",
            )
        },
    )
    bundle = ProviderBundle(
        asr=object(),
        llm=FakeValidatorLLM(),
        tts=object(),
        role_llms={"translation": FakePlainMT()},
        translator=PlainMTTranslationBackend(config.resolve_stage_model("translation")),
    )
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=bundle,
        config=config,
    )

    assert run_translation(ctx) is False
    assert len(mt_calls) == 1
    assert validator_calls == ["translation_semantic_gate_output"]
    translated = read_json(paths.artifact_path("translated.v3.json"))
    assert translated["segments"][0]["display_text"] == "Đặt tốc độ học thành 0.01."
    assert translated["semantic_units"][0]["semantic_validation"]["gate_provenance"]["accepted"] is True

    # Checksums: changing semantic_gate model does not invalidate boundary or translation checksums
    ctx_changed_gate = replace(
        ctx,
        config=config.with_stage_model_override("semantic_gate", model="pro-validator"),
    )
    assert _source_plan_input_checksum(read_json(paths.artifact_path("transcript.v1.json")), ctx) == _source_plan_input_checksum(read_json(paths.artifact_path("transcript.v1.json")), ctx_changed_gate)
    assert _translation_input_checksum(translated["semantic_units"], [], ctx, domain_profile="ai_programming") == _translation_input_checksum(translated["semantic_units"], [], ctx_changed_gate, domain_profile="ai_programming")

    ctx_changed_mt = replace(
        ctx,
        config=config.with_stage_model_override("translation", model="Hy-MT3-7B"),
    )
    assert _translation_input_checksum(translated["semantic_units"], [], ctx, domain_profile="ai_programming") != _translation_input_checksum(translated["semantic_units"], [], ctx_changed_mt, domain_profile="ai_programming")


def test_job_manager_persists_stage_models_restores_secrets_and_closes_owned_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=1",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
    ], check=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "asr_service": {"base_url": "https://asr.test/v1", "api_key": "secret-asr", "model": "asr-default"},
        "llm_service": {"base_url": "https://llm.test/v1", "api_key": "secret-llm", "model": "flash"},
        "tts_service": {"base_url": "https://tts.test/v1", "api_key": "secret-tts", "model": "tts-default"},
        "stage_models": {
            "translation": {
                "provider": "openai_compatible",
                "mode": "mt_plain",
                "base_url": "https://mt.test/v1",
                "api_key": "secret-mt-stage",
                "model": "hy-mt-3",
            }
        },
    }), encoding="utf-8")

    workspace = tmp_path / "workspace"
    summary = JobManager().run(
        RunOptions(
            input_path=video,
            workspace_dir=workspace,
            config_path=cfg_path,
            provider_mode="mock",
            stage_model_overrides=(("semantic_gate", "custom-validator"),),
        )
    )
    resolved = read_json(Path(summary.workspace) / "config.resolved.json")
    assert "secret-mt-stage" not in json.dumps(resolved)
    assert resolved["config_snapshot"]["stage_models"]["translation"]["model"] == "hy-mt-3"
    assert resolved["config_snapshot"]["stage_models"]["semantic_gate"]["model"] == "custom-validator"

    paths = WorkspacePaths.create(workspace, summary.job_id, create_dirs=False)
    restored = JobManager()._load_resolved_config(paths)
    assert restored.stage_models["translation"].api_key == "secret-mt-stage"
    assert restored.resolve_stage_model("semantic_gate").model == "custom-validator"

    # Owned provider bundle close() is called on exit; externally injected bundle is NOT closed
    closed_calls: list[str] = []
    owned_bundle = ProviderBundle(
        asr=object(),
        llm=object(),
        tts=object(),
        _managed_resources=(SimpleNamespace(close=lambda: closed_calls.append("owned")),),
    )
    monkeypatch.setattr("dubber.pipeline.job_manager.build_provider_bundle", lambda cfg: owned_bundle)
    monkeypatch.setattr("dubber.pipeline.job_manager.run_job_init", lambda ctx, copied_input: None)
    mgr_owned = JobManager()
    mgr_owned._owns_provider_bundle = True
    mgr_owned.run(
        RunOptions(
            input_path=video,
            workspace_dir=workspace,
            config_path=cfg_path,
            provider_mode="openai_compatible",
        ),
        stop_after=cli.StageName.JOB_INIT,
    )
    assert closed_calls == ["owned"]

    injected_closed: list[str] = []
    injected_bundle = ProviderBundle(
        asr=object(),
        llm=object(),
        tts=object(),
        _managed_resources=(SimpleNamespace(close=lambda: injected_closed.append("injected")),),
    )
    JobManager(provider_bundle=injected_bundle).run(
        RunOptions(
            input_path=video,
            workspace_dir=workspace,
            config_path=cfg_path,
            provider_mode="openai_compatible",
        ),
        stop_after=cli.StageName.JOB_INIT,
    )
    assert injected_closed == []


def test_cli_stage_model_flags_parse_cleanly() -> None:
    parser = cli.build_parser()
    args = parser.parse_args([
        "run",
        "--input", "video.mp4",
        "--translation-model", "Hy-MT3-1.8B",
        "--semantic-gate-model", "flash",
        "--stage-model", "glossary=pro",
    ])
    overrides = dict(cli._parse_stage_model_overrides(args))
    assert overrides == {
        "glossary": "pro",
        "translation": "Hy-MT3-1.8B",
        "semantic_gate": "flash",
    }

    bad_args = parser.parse_args(["run", "--input", "video.mp4", "--stage-model", "invalid=x"])
    with pytest.raises(ValueError, match="Unsupported stage model role"):
        cli._parse_stage_model_overrides(bad_args)


def test_llm_json_stage_sampling_forwarded_and_execute_text_default_max_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_payloads: list[dict] = []

    async def fake_post(self_client, url: str, **kwargs):
        payload = kwargs["json"]
        captured_payloads.append(payload)
        if "response_format" in payload:
            body = {
                "choices": [{"message": {"content": json.dumps({
                    "equivalent": True,
                    "missing_facts": [],
                    "changed_facts": [],
                    "confidence": 0.99,
                })}}],
            }
        else:
            body = {"choices": [{"message": {"content": "Xin chào"}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    config = DubberConfig(
        llm_service=LLMServiceConfig(base_url="https://llm.test/v1", api_key="k", model="flash", temperature=0.5),
        stage_models={
            "semantic_gate": StageModelConfig(
                temperature=0.25,
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                max_tokens=777,
            ),
            "translation": StageModelConfig(mode="mt_plain"),
        },
    )
    provider = OpenAICompatibleLLMProvider(base_url="https://llm.test/v1", api_key="k", model="flash")
    executor = LLMRequestExecutor(
        provider,
        LLMOptimizationConfig(enabled=False, usage_telemetry=False),
        stage_model_resolver=config.resolve_stage_model,
    )

    # Configured llm_json role forwards stage sampling & max_tokens
    asyncio.run(executor.execute(
        "semantic_gate",
        "Judge",
        "Check",
        {"type": "object"},
        response_name="gate",
        response_description="gate",
    ))
    assert captured_payloads[-1]["temperature"] == 0.25
    assert captured_payloads[-1]["top_p"] == 0.9
    assert captured_payloads[-1]["top_k"] == 40
    assert captured_payloads[-1]["repeat_penalty"] == 1.1
    assert captured_payloads[-1]["max_tokens"] == 777

    # Unconfigured inherited llm_json role preserves legacy temperature=0
    asyncio.run(executor.execute(
        "glossary",
        "Extract",
        "Text",
        {"type": "object"},
        response_name="glossary",
        response_description="glossary",
    ))
    assert captured_payloads[-1]["temperature"] == 0.0
    assert captured_payloads[-1]["max_tokens"] == 4096
    assert "top_p" not in captured_payloads[-1]

    # Plain-text MT defaults max_tokens to 512 instead of 4096
    asyncio.run(executor.execute_text("translation", [{"role": "user", "content": "Hello"}]))
    assert captured_payloads[-1]["max_tokens"] == 512


def test_run_translation_renormalizes_spoken_text_after_compression_for_mt_plain(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_mt_compress")
    paths.artifact_path("transcript.v1.json").write_text(
        json.dumps({
            "schema_version": "1.0",
            "segments": [{
                "segment_id": "seg_000001",
                "source_chunk_id": "wchunk_000001",
                "start_ms": 0,
                "end_ms": 2000,
                "duration_ms": 2000,
                "source_text_raw": "Compute dr/dx.",
                "source_text": "Compute dr/dx.",
                "timestamp_source": "word",
                "risk_flags": [],
                "words": [
                    {"text": "Compute", "start_ms": 0, "end_ms": 900},
                    {"text": "dr/dx.", "start_ms": 1000, "end_ms": 2000},
                ],
            }],
        }),
        encoding="utf-8",
    )
    paths.artifact_path("glossary.locked.json").write_text(
        json.dumps({"schema_version": "1.0", "domain": "calculus", "status": "locked", "terms": []}),
        encoding="utf-8",
    )
    store = CheckpointStore.create(paths.job_state_file, job_id="job_mt_compress", input_file=Path("input/v.mp4"))
    manifest = ArtifactManifest.create("job_mt_compress", paths.manifest_file)

    class VerboseMT:
        model = "hy-mt3"

        async def complete_text(self, messages, **kwargs):
            return LLMTextResult("Hãy tính dr/dx ngay bây giờ nhé.")

    class PassGate:
        model = "flash"

        async def complete_structured_json(self, system_prompt, user_prompt, schema, **kwargs):
            return {"equivalent": True, "missing_facts": [], "changed_facts": [], "confidence": 0.99}

    config = DubberConfig(
        project=ProjectConfig(domain="calculus", domain_profile="calculus"),
        dubbing_cues=DubbingCueConfig(4000, 1000, 6000),
        translation=TranslationConfig(generate_spoken_text=True),
        stage_models={"translation": StageModelConfig(provider="openai_compatible", mode="mt_plain", base_url="https://mt.test/v1", api_key="k", model="hy-mt3")},
    )
    bundle = ProviderBundle(
        asr=object(),
        llm=PassGate(),
        tts=object(),
        role_llms={"translation": VerboseMT()},
        translator=PlainMTTranslationBackend(config.resolve_stage_model("translation")),
    )
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=None,
        provider_mode="openai_compatible",
        provider_bundle=bundle,
        config=config,
    )

    from unittest.mock import patch
    with patch("dubber.pipeline.stages.compress_segment_translation") as mock_compress:
        mock_compress.return_value = SimpleNamespace(vi_text="Tính dr/dx.", warnings=["compressed"])
        assert run_translation(ctx) is False

    translated = read_json(paths.artifact_path("translated.v3.json"))
    unit = translated["semantic_units"][0]
    assert unit["display_text"] == "Tính dr/dx."
    assert unit["spoken_text"] == "Tính d r/d x."


def test_rerun_segments_closes_owned_provider_bundle_and_ipv6_host_formatting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _format_url_host("::1") == "[::1]"
    assert _format_url_host("[::1]") == "[::1]"
    assert _format_url_host("127.0.0.1") == "127.0.0.1"

    video = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=1",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
    ], check=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(_base_services_raw()), encoding="utf-8")

    workspace = tmp_path / "workspace"
    summary = JobManager().run(RunOptions(input_path=video, workspace_dir=workspace, config_path=cfg_path, provider_mode="mock"))
    job_dir = Path(summary.workspace)
    resolved = read_json(job_dir / "config.resolved.json")
    resolved["provider_mode"] = "openai_compatible"
    (job_dir / "config.resolved.json").write_text(json.dumps(resolved), encoding="utf-8")

    closed_calls: list[str] = []
    owned_bundle = ProviderBundle(
        asr=object(),
        llm=object(),
        tts=object(),
        _managed_resources=(SimpleNamespace(close=lambda: closed_calls.append("closed")),),
    )
    monkeypatch.setattr("dubber.pipeline.job_manager.build_provider_bundle", lambda cfg: owned_bundle)
    monkeypatch.setattr("dubber.pipeline.job_manager.run_tts", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")))

    cue_id = read_json(job_dir / "artifacts" / "dubbing_cues.v3.json")["cues"][0]["cue_id"]
    mgr = JobManager()
    with pytest.raises(RuntimeError, match="boom"):
        mgr.rerun_segments(workspace, summary.job_id, [cue_id])
    assert closed_calls == ["closed"]


def test_config_local_yaml_loads_and_validates_if_present() -> None:
    local_path = Path("config.local.yaml")
    if not local_path.exists():
        pytest.skip("config.local.yaml not present")
    cfg = load_config(local_path)
    tr = cfg.resolve_stage_model("translation")
    if tr.provider == "llama_cpp_server" and not Path(tr.model_path).exists():
        pytest.skip(f"Local GGUF path not present: {tr.model_path}")
    validate_provider_config(cfg)
    assert tr.mode == "mt_plain"
    assert cfg.resolve_stage_model("semantic_gate").model == cfg.llm_service.model

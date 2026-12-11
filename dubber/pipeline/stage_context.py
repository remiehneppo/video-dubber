from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from dubber.core.io import read_json
from dubber.core.models import DubberConfig
from dubber.core.concurrency import (
    ProviderConcurrency,
    role_concurrency_limits,
    validate_threaded_provider_clients,
)
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.providers.factory import ProviderBundle
from dubber.providers.ffmpeg import FFmpegAdapter
from dubber.llm.request_executor import LLMRequestExecutor


@dataclass
class StageContext:
    paths: WorkspacePaths
    store: CheckpointStore
    manifest: ArtifactManifest
    ffmpeg: FFmpegAdapter | None
    config: DubberConfig = field(default_factory=DubberConfig)
    provider_mode: str = "mock"
    provider_bundle: ProviderBundle | None = None
    concurrency: ProviderConcurrency | None = None
    llm_executor: LLMRequestExecutor | None = None
    _init_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def artifact_json(self, filename: str) -> dict[str, Any]:
        value = read_json(self.paths.artifact_path(filename))
        if filename == "transcript.v1.json":
            from dubber.pipeline.workflow import effective_transcript
            return effective_transcript(self.paths.root, value)
        return value

    def check_pause(self):
        from dubber.core.job_control import check_pause
        check_pause(self.paths.root)

    def resolve_input(self) -> Path:
        return self.paths.resolve_relative(self.store.state.input_file)

    def require_provider_bundle(self) -> ProviderBundle:
        if self.provider_bundle is None:
            raise RuntimeError("provider bundle is not configured")
        validate_threaded_provider_clients(self.provider_bundle)
        return self.provider_bundle

    def require_concurrency(self) -> ProviderConcurrency:
        if self.concurrency is None:
            with self._init_lock:
                if self.concurrency is None:
                    self.concurrency = ProviderConcurrency(
                        self.config.runtime,
                        role_limits=role_concurrency_limits(self.config),
                    )
        return self.concurrency

    def require_llm_executor(self) -> LLMRequestExecutor:
        if self.llm_executor is None:
            with self._init_lock:
                if self.llm_executor is None:
                    bundle = self.require_provider_bundle()
                    resolver = getattr(bundle, "llm_for", None)
                    self.llm_executor = LLMRequestExecutor(
                        bundle.llm,
                        self.config.llm_optimization,
                        artifacts_dir=self.paths.artifacts_dir,
                        raw_dir=self.paths.raw_dir,
                        provider_resolver=resolver if callable(resolver) else None,
                        stage_model_resolver=self.config.resolve_stage_model,
                    )
        return self.llm_executor

    def require_translation_backend(self) -> Any:
        from dubber.translation.backends import build_translation_backend

        if self.provider_bundle is not None and getattr(self.provider_bundle, "translator", None) is not None:
            return self.provider_bundle.translator
        return build_translation_backend(self.config.resolve_stage_model("translation"))

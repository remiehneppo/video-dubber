from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from dubber.core.enums import LLMProviderKind, LLMRole
from dubber.core.models import DubberConfig
from dubber.providers.asr_openai_compatible import OpenAICompatibleASRProvider
from dubber.providers.llama_cpp_server import (
    LlamaCppServerLLMProvider,
    LlamaCppServerManager,
    resolve_gguf_model_path,
    resolve_llama_server_binary,
)
from dubber.providers.llm_openai_compatible import OpenAICompatibleLLMProvider
from dubber.providers.tts_openai_compatible import OpenAICompatibleTTSProvider


class ProviderConfigError(ValueError):
    pass


def _close_unique_resources(resources: tuple[Any, ...], *, skip_ids: set[int] | None = None) -> None:
    seen: set[int] = set(skip_ids) if skip_ids is not None else set()
    for resource in resources:
        res_id = id(resource)
        if res_id in seen:
            continue
        seen.add(res_id)
        close_fn = getattr(resource, "close", None)
        if callable(close_fn):
            close_fn()


@dataclass(frozen=True)
class ProviderBundle:
    asr: Any
    llm: Any
    tts: Any
    role_llms: Mapping[str, Any] = field(default_factory=dict)
    translator: Any = None
    _managed_resources: tuple[Any, ...] = field(default_factory=tuple, repr=False, compare=False)

    def llm_for(self, role: str) -> Any:
        return self.role_llms.get(role, self.llm)

    def release_resources_not_used_by(self, remaining_roles: set[str]) -> None:
        keep_ids: set[int] = set()
        for provider in (
            self.llm,
            *(self.role_llms.get(role) for role in remaining_roles),
        ):
            if provider is None:
                continue
            keep_ids.add(id(provider))
            manager = getattr(provider, "manager", None)
            if manager is not None:
                keep_ids.add(id(manager))
        _close_unique_resources(self._managed_resources, skip_ids=keep_ids)

    def close(self) -> None:
        _close_unique_resources(self._managed_resources)


def llm_for_role(bundle: object, role: str) -> object:
    resolver = getattr(bundle, "llm_for", None)
    if callable(resolver):
        return resolver(role)
    return getattr(bundle, "llm", None)


def validate_provider_config(config: DubberConfig) -> None:
    missing: list[str] = []
    for prefix, service in (
        ("asr_service", config.asr_service),
        ("llm_service", config.llm_service),
        ("tts_service", config.tts_service),
    ):
        if service.provider != LLMProviderKind.OPENAI_COMPATIBLE.value:
            raise ProviderConfigError(f"Unsupported {prefix}.provider: {service.provider}")
        if _is_missing(service.base_url):
            missing.append(f"{prefix}.base_url")
        if _is_missing(service.api_key):
            missing.append(f"{prefix}.api_key")
    if missing:
        raise ProviderConfigError("provider config invalid; missing " + ", ".join(missing))

    for role in config.stage_models:
        try:
            resolved = config.resolve_stage_model(role)
        except ValueError as exc:
            raise ProviderConfigError(str(exc)) from exc
        if resolved.provider == LLMProviderKind.OPENAI_COMPATIBLE.value:
            stage_missing: list[str] = []
            if _is_missing(resolved.base_url):
                stage_missing.append(f"stage_models.{role}.base_url")
            if _is_missing(resolved.api_key):
                stage_missing.append(f"stage_models.{role}.api_key")
            if stage_missing:
                raise ProviderConfigError("provider config invalid; missing " + ", ".join(stage_missing))
        elif resolved.provider == LLMProviderKind.LLAMA_CPP_SERVER.value:
            try:
                resolve_gguf_model_path(resolved.model_path, resolved.model)
                resolve_llama_server_binary(resolved.server_binary)
            except ValueError as exc:
                raise ProviderConfigError(f"stage_models.{role}: {exc}") from exc
        else:
            raise ProviderConfigError(f"Unsupported stage_models.{role}.provider: {resolved.provider}")


def build_provider_bundle(config: DubberConfig) -> ProviderBundle:
    validate_provider_config(config)
    from dubber.translation.backends import build_translation_backend

    default_llm = OpenAICompatibleLLMProvider(
        base_url=config.llm_service.base_url,
        api_key=config.llm_service.api_key,
        model=config.llm_service.model,
        max_attempts=config.runtime.retry_max_attempts,
        retry_delay_sec=config.runtime.retry_backoff_sec,
        request_timeout_sec=config.runtime.request_timeout_sec,
    )

    openai_cache: dict[tuple[str, str, str], OpenAICompatibleLLMProvider] = {
        (
            config.llm_service.base_url.rstrip("/"),
            config.llm_service.api_key,
            config.llm_service.model,
        ): default_llm
    }
    llama_managers: dict[tuple[Any, ...], LlamaCppServerManager] = {}
    role_llms: dict[str, Any] = {}
    managed_resources: list[Any] = []

    for role in config.stage_models:
        resolved = config.resolve_stage_model(role)
        if resolved.provider == LLMProviderKind.OPENAI_COMPATIBLE.value:
            key = (resolved.base_url.rstrip("/"), resolved.api_key, resolved.model)
            provider = openai_cache.get(key)
            if provider is None:
                provider = OpenAICompatibleLLMProvider(
                    base_url=resolved.base_url,
                    api_key=resolved.api_key,
                    model=resolved.model,
                    max_attempts=config.runtime.retry_max_attempts,
                    retry_delay_sec=config.runtime.retry_backoff_sec,
                    request_timeout_sec=config.runtime.request_timeout_sec,
                )
                openai_cache[key] = provider
            role_llms[role] = provider
        elif resolved.provider == LLMProviderKind.LLAMA_CPP_SERVER.value:
            gguf_path = resolve_gguf_model_path(resolved.model_path, resolved.model)
            manager_key = (
                str(gguf_path.resolve()),
                resolved.server_binary,
                resolved.host,
                resolved.port,
                resolved.ctx_size,
                resolved.gpu_layers,
                resolved.parallel,
                resolved.extra_args,
            )
            manager = llama_managers.get(manager_key)
            if manager is None:
                manager = LlamaCppServerManager(
                    gguf_path=gguf_path,
                    server_binary=resolved.server_binary,
                    host=resolved.host,
                    port=resolved.port,
                    ctx_size=resolved.ctx_size,
                    gpu_layers=resolved.gpu_layers,
                    parallel=resolved.parallel,
                    startup_timeout_sec=resolved.startup_timeout_sec,
                    extra_args=resolved.extra_args,
                )
                llama_managers[manager_key] = manager
                managed_resources.append(manager)
            role_llms[role] = LlamaCppServerLLMProvider(
                model=resolved.model or gguf_path.name,
                manager=manager,
                max_attempts=config.runtime.retry_max_attempts,
                retry_delay_sec=config.runtime.retry_backoff_sec,
                request_timeout_sec=config.runtime.request_timeout_sec,
            )

    translator = build_translation_backend(config.resolve_stage_model(LLMRole.TRANSLATION.value))
    return ProviderBundle(
        asr=OpenAICompatibleASRProvider(
            base_url=config.asr_service.base_url,
            api_key=config.asr_service.api_key,
            model=config.asr_service.model,
            max_attempts=config.runtime.retry_max_attempts,
            retry_delay_sec=config.runtime.retry_backoff_sec,
            request_timeout_sec=config.runtime.request_timeout_sec,
            timestamp_mode=config.asr_service.timestamp_mode,
            vad_filter=config.asr_service.vad_filter,
        ),
        llm=default_llm,
        tts=OpenAICompatibleTTSProvider(
            base_url=config.tts_service.base_url,
            api_key=config.tts_service.api_key,
            model=config.tts_service.model,
            voice=config.tts_service.voice,
            max_attempts=config.runtime.retry_max_attempts,
            retry_delay_sec=config.runtime.retry_backoff_sec,
            request_timeout_sec=config.runtime.request_timeout_sec,
        ),
        role_llms=role_llms,
        translator=translator,
        _managed_resources=tuple(managed_resources),
    )


def _is_missing(value: str) -> bool:
    stripped = value.strip()
    return not stripped or (stripped.startswith("${") and stripped.endswith("}"))

"""Public model/voice choices from the providers configured on the server."""
import asyncio
import re
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dubber.core.enums import LLMProviderKind
from dubber.core.models import DubberConfig, LLM_STAGE_ROLES
from dubber.providers.llama_cpp_server import list_gguf_models


NAME_PATTERN = r"^\S(?:[^\r\n]*\S)?$"
_NAME_RE = re.compile(NAME_PATTERN)
_CATALOG_STAGE_ROLES: tuple[str, ...] = (
    "translation",
    "semantic_gate",
    "glossary",
    "boundary",
    "semantic_retry",
    "tts_rephrase",
    "tts_semantic_gate",
    "source_normalization",
)


class SpeechOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    voice: str = Field("", max_length=200)
    emotion: Literal["", "[cười]", "[thở dài]", "[hắng giọng]"] = ""
    speaker: str = Field("", max_length=100)
    phoneme_dict: dict[str, str] = Field(default_factory=dict, max_length=100)

    @field_validator("phoneme_dict")
    @classmethod
    def validate_terms(cls, values):
        if any(not term.strip() or not ipa.strip() or len(term) > 100 or len(ipa) > 200 for term, ipa in values.items()):
            raise ValueError("Invalid pronunciation")
        return values


class SpeechPreview(BaseModel):
    stream: bool = False
    speech: SpeechOptions = Field(default_factory=SpeechOptions)
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1000)
    model: str | None = Field(None, max_length=200)
    voice: str | None = Field(None, max_length=200)
    job_id: str | None = Field(None, min_length=1, max_length=200)


class ProviderSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asr_model: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    llm_model: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    tts_model: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    tts_voice: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    stage_models: dict[str, str] | None = None

    @field_validator("stage_models")
    @classmethod
    def validate_stage_models(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        cleaned: dict[str, str] = {}
        for role, model in value.items():
            if role not in LLM_STAGE_ROLES:
                raise ValueError(f"Unsupported stage model role: {role}")
            if not isinstance(model, str) or not 1 <= len(model) <= 200 or not _NAME_RE.match(model):
                raise ValueError(f"Invalid model name for {role}")
            cleaned[role] = model
        return cleaned

    def stage_model_overrides(self) -> tuple[tuple[str, str], ...]:
        return tuple((role, model) for role, model in (self.stage_models or {}).items() if model)


async def provider_catalog(config: DubberConfig) -> dict:
    errors: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
        async def fetch_resource(
            base_url: str,
            api_key: str,
            resource: str,
            *,
            error_key: str | None = None,
        ) -> tuple[list[dict], str | None]:
            try:
                if urlsplit(base_url).scheme not in {"http", "https"}:
                    message = "Chưa cấu hình địa chỉ server."
                    if error_key:
                        errors[error_key] = message
                    return [], message
                response = await client.get(
                    f"{base_url.rstrip('/')}/{resource}",
                    headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                )
                response.raise_for_status()
                rows = response.json().get("data")
                if not isinstance(rows, list) or any(
                    not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or not 1 <= len(row["id"]) <= 200 for row in rows
                ):
                    raise ValueError("Invalid catalog")
                return rows, None
            except httpx.HTTPStatusError as exc:
                message = f"Server trả HTTP {exc.response.status_code}."
            except (httpx.HTTPError, httpx.InvalidURL):
                message = "Không kết nối được server; hãy kiểm tra rồi tải lại danh sách."
            except (ValueError, AttributeError):
                message = "Danh sách server trả về không hợp lệ."
            if error_key:
                errors[error_key] = message
            return [], message

        (asr, _), (llm, _), (tts, _), (voices, _) = await asyncio.gather(
            fetch_resource(config.asr_service.base_url, config.asr_service.api_key, "models", error_key="asr_models"),
            fetch_resource(config.llm_service.base_url, config.llm_service.api_key, "models", error_key="llm_models"),
            fetch_resource(config.tts_service.base_url, config.tts_service.api_key, "models", error_key="tts_models"),
            fetch_resource(config.tts_service.base_url, config.tts_service.api_key, "voices", error_key="tts_voices"),
        )

        llm_ids = list(dict.fromkeys(row["id"] for row in llm))
        default_endpoint = (config.llm_service.base_url.rstrip("/"), config.llm_service.api_key)
        endpoint_cache: dict[tuple[str, str], tuple[list[str], str | None]] = {
            default_endpoint: (llm_ids, errors.get("llm_models")),
        }

        stage_roles = list(dict.fromkeys([*_CATALOG_STAGE_ROLES, *LLM_STAGE_ROLES]))
        distinct_endpoints: list[tuple[str, str]] = []
        for role in stage_roles:
            resolved = config.resolve_stage_model(role)
            if resolved.provider == LLMProviderKind.OPENAI_COMPATIBLE.value:
                ep = (resolved.base_url.rstrip("/"), resolved.api_key)
                if ep not in endpoint_cache and ep not in distinct_endpoints:
                    distinct_endpoints.append(ep)

        if distinct_endpoints:
            fetched = await asyncio.gather(*(
                fetch_resource(base_url, api_key, "models")
                for base_url, api_key in distinct_endpoints
            ))
            for ep, (rows, err) in zip(distinct_endpoints, fetched):
                endpoint_cache[ep] = (list(dict.fromkeys(row["id"] for row in rows)), err)

        stage_models_payload: dict[str, dict] = {}
        for role in stage_roles:
            resolved = config.resolve_stage_model(role)
            if resolved.provider == LLMProviderKind.LLAMA_CPP_SERVER.value:
                models_list = list_gguf_models(resolved.model_path)
                err = None
                if resolved.model_path and not models_list:
                    err = "Không tìm thấy file .gguf trong đường dẫn cấu hình."
            else:
                ep = (resolved.base_url.rstrip("/"), resolved.api_key)
                models_list, err = endpoint_cache.get(ep, (llm_ids, None))
            entry: dict[str, object] = {
                "provider": resolved.provider,
                "mode": resolved.mode,
                "model": resolved.model,
                "inherited": resolved.inherited,
                "models": models_list,
            }
            if err:
                entry["error"] = err
            stage_models_payload[role] = entry

    return {
        "defaults": {
            "asr_model": config.asr_service.model,
            "llm_model": config.llm_service.model,
            "tts_model": config.tts_service.model,
            "tts_voice": config.tts_service.voice,
        },
        "models": {
            "asr": list(dict.fromkeys(row["id"] for row in asr)),
            "llm": llm_ids,
            "tts": list(dict.fromkeys(row["id"] for row in tts)),
        },
        "tts_capabilities": {
            row["id"]: {
                key: row[key] for key in ("mode", "sample_rate", "sample_rates", "max_batch_size", "capabilities", "emotion_tags")
                if key in row
            } for row in tts
        },
        "voices": [
            {
                "id": row["id"],
                "name": str(row.get("name") or row["id"]),
                "source": "cloned" if row.get("source") in ("custom", "cloned") else "preset",
                "description": str(row.get("description") or ""),
            }
            for row in voices
        ],
        "stage_models": stage_models_payload,
        "errors": errors,
    }

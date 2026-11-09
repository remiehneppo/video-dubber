"""Public model/voice choices from the providers configured on the server."""
import asyncio
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from dubber.core.models import DubberConfig


NAME_PATTERN = r"^\S(?:[^\r\n]*\S)?$"


class ProviderSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asr_model: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    llm_model: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    tts_model: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    tts_voice: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)


async def provider_catalog(config: DubberConfig) -> dict:
    errors = {}
    async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
        async def fetch(key, service, resource):
            try:
                if urlsplit(service.base_url).scheme not in {"http", "https"}:
                    errors[key] = "Chưa cấu hình địa chỉ server."
                    return []
                response = await client.get(
                    f"{service.base_url.rstrip('/')}/{resource}",
                    headers={"Authorization": f"Bearer {service.api_key}"} if service.api_key else {},
                )
                response.raise_for_status()
                rows = response.json().get("data")
                if not isinstance(rows, list) or any(
                    not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or not 1 <= len(row["id"]) <= 200 for row in rows
                ):
                    raise ValueError("Invalid catalog")
                return rows
            except httpx.HTTPStatusError as exc:
                errors[key] = f"Server trả HTTP {exc.response.status_code}."
            except (httpx.HTTPError, httpx.InvalidURL):
                errors[key] = "Không kết nối được server; hãy kiểm tra rồi tải lại danh sách."
            except (ValueError, AttributeError):
                errors[key] = "Danh sách server trả về không hợp lệ."
            return []

        asr, llm, tts, voices = await asyncio.gather(
            fetch("asr_models", config.asr_service, "models"),
            fetch("llm_models", config.llm_service, "models"),
            fetch("tts_models", config.tts_service, "models"),
            fetch("tts_voices", config.tts_service, "voices"),
        )
    return {
        "defaults": {
            "asr_model": config.asr_service.model,
            "llm_model": config.llm_service.model,
            "tts_model": config.tts_service.model,
            "tts_voice": config.tts_service.voice,
        },
        "models": {"asr": list(dict.fromkeys(row["id"] for row in asr)),
                   "llm": list(dict.fromkeys(row["id"] for row in llm)),
                   "tts": list(dict.fromkeys(row["id"] for row in tts))},
        "voices": [{"id": row["id"], "name": str(row.get("name") or row["id"]),
                    "source": "cloned" if row.get("source") == "cloned" else "preset",
                    "description": str(row.get("description") or "")} for row in voices],
        "errors": errors,
    }

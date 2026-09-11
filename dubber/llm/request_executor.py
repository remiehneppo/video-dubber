from __future__ import annotations

import inspect
import json
from collections import defaultdict
from pathlib import Path
from threading import Lock
from typing import Any

from dubber.core.io import read_json, write_json_atomic
from dubber.core.models import LLMOptimizationConfig


FLOW_MAX_TOKENS = {
    "glossary": 4_096,
    "translation": 4_096,
    "semantic_gate": 2_048,
    "semantic_retry": 2_048,
    "boundary": 512,
    "source_normalization": 2_048,
    "tts_rephrase": 1_024,
    "tts_semantic_gate": 1_024,
}


class LLMRequestBudgetError(ValueError):
    def __init__(
        self,
        flow: str,
        *,
        prompt_chars: int,
        request_bytes: int,
        unit_ids: list[str] | None = None,
    ) -> None:
        super().__init__(
            f"{flow} LLM request exceeds budget: prompt_chars={prompt_chars}, request_bytes={request_bytes}"
        )
        self.flow = flow
        self.prompt_chars = prompt_chars
        self.request_bytes = request_bytes
        self.unit_ids = list(unit_ids or [])


class LLMRequestExecutor:
    def __init__(
        self,
        provider: object,
        config: LLMOptimizationConfig,
        *,
        artifacts_dir: Path | None = None,
        raw_dir: Path | None = None,
    ) -> None:
        self.provider = provider
        self.config = config
        self.artifacts_dir = artifacts_dir
        self.raw_dir = raw_dir
        self._lock = Lock()
        self._ledger = self._load_ledger()

    async def execute(
        self,
        flow: str,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        response_name: str,
        response_description: str,
        unit_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        max_tokens = FLOW_MAX_TOKENS.get(flow, 2_048)
        prompt_chars = len(system_prompt) + len(user_prompt)
        embedded_system_prompt = self._embedded_schema_prompt(system_prompt, schema, response_name)
        effective_schema_mode = self.config.schema_mode if self.config.enabled else "embedded"
        budget_system_prompt = (
            embedded_system_prompt
            if effective_schema_mode in {"lean_fallback", "embedded"}
            else system_prompt
        )
        budget_prompt_chars = len(budget_system_prompt) + len(user_prompt)

        def request_shape(prompt: str) -> dict[str, object]:
            return {
                "model": str(getattr(self.provider, "model", "")),
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_name,
                        "description": response_description,
                        "schema": schema,
                        "strict": True,
                    },
                },
                "max_tokens": max_tokens,
            }

        lean_request_bytes = len(
            json.dumps(request_shape(system_prompt), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        budget_request_bytes = len(
            json.dumps(
                request_shape(budget_system_prompt),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if self.config.enabled and (
            budget_prompt_chars > self.config.max_prompt_chars
            or budget_request_bytes > self.config.max_request_bytes
        ):
            error = LLMRequestBudgetError(
                flow,
                prompt_chars=budget_prompt_chars,
                request_bytes=budget_request_bytes,
                unit_ids=unit_ids,
            )
            self._record(
                flow=flow,
                prompt_chars=budget_prompt_chars,
                request_bytes=budget_request_bytes,
                max_tokens=max_tokens,
                usage={},
                schema_fallback=False,
                unit_ids=unit_ids or [],
                network_attempts=0,
                status="failed",
                error_type=type(error).__name__,
            )
            raise error

        kwargs = {
            "response_name": response_name,
            "response_description": response_description,
            "max_tokens": max_tokens,
            "schema_mode": effective_schema_mode,
        }
        try:
            result = await self._call_provider(system_prompt, user_prompt, schema, kwargs)
        except BaseException as exc:
            self._record(
                flow=flow,
                prompt_chars=budget_prompt_chars if effective_schema_mode == "embedded" else prompt_chars,
                request_bytes=budget_request_bytes if effective_schema_mode == "embedded" else lean_request_bytes,
                max_tokens=max_tokens,
                usage={},
                schema_fallback=False,
                unit_ids=unit_ids or [],
                network_attempts=max(1, int(getattr(exc, "network_attempts", 1))),
                status="failed",
                error_type=type(exc).__name__,
            )
            raise
        fallback = bool(getattr(result, "schema_fallback", False))
        # The concrete provider validates the full schema and exposes fallback
        # metadata. Legacy/custom providers are intentionally kept compatible:
        # their callers already validate optional business fields and retries.
        recorded_prompt_chars = prompt_chars
        recorded_request_bytes = lean_request_bytes
        network_attempts = max(1, int(getattr(result, "network_attempts", 1)))
        if effective_schema_mode == "embedded":
            recorded_prompt_chars = budget_prompt_chars
            recorded_request_bytes = budget_request_bytes
            if fallback:
                recorded_prompt_chars *= network_attempts
                recorded_request_bytes *= network_attempts
        elif fallback:
            recorded_prompt_chars += budget_prompt_chars
            recorded_request_bytes += budget_request_bytes
            network_attempts = max(2, network_attempts)
        self._record(
            flow=flow,
            prompt_chars=recorded_prompt_chars,
            request_bytes=recorded_request_bytes,
            max_tokens=max_tokens,
            usage=dict(getattr(result, "usage", {}) or {}),
            schema_fallback=fallback,
            unit_ids=unit_ids or [],
            network_attempts=network_attempts,
            status="completed",
            error_type="",
        )
        return dict(result)

    async def _call_provider(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        if hasattr(self.provider, "complete_structured_json"):
            method = self.provider.complete_structured_json
            signature = inspect.signature(method)
            accepted = {name: value for name, value in kwargs.items() if name in signature.parameters}
            result = await method(system_prompt, user_prompt, schema, **accepted)
        elif hasattr(self.provider, "complete_json"):
            result = await self.provider.complete_json(system_prompt, user_prompt, schema=schema)
        else:
            raise AttributeError("LLM provider does not support structured JSON completion")
        if not isinstance(result, dict):
            from dubber.providers.llm_openai_compatible import LLMStructuredOutputError

            raise LLMStructuredOutputError(
                f"LLM JSON response must be an object, got {type(result).__name__}",
                content=str(result),
                body="",
            )
        return result

    def _record(
        self,
        *,
        flow: str,
        prompt_chars: int,
        request_bytes: int,
        max_tokens: int,
        usage: dict[str, Any],
        schema_fallback: bool,
        unit_ids: list[str],
        network_attempts: int,
        status: str,
        error_type: str,
    ) -> None:
        if not self.config.usage_telemetry:
            return
        prompt_tokens = _int_usage(usage, "prompt_tokens", "input_tokens")
        completion_tokens = _int_usage(usage, "completion_tokens", "output_tokens")
        cached_tokens = _cached_tokens(usage)
        entry: dict[str, object] = {
            "flow": flow,
            "prompt_chars": prompt_chars,
            "request_bytes": request_bytes,
            "max_tokens": max_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "cache_hit": cached_tokens > 0,
            "schema_fallback": schema_fallback,
            "reported_tokens_available": prompt_tokens is not None,
            "unit_ids": list(unit_ids),
            "network_attempts": network_attempts,
            "status": status,
            "error_type": error_type,
        }
        with self._lock:
            self._ledger.append(entry)
            self._persist()

    def _persist(self) -> None:
        if self.raw_dir is not None:
            write_json_atomic(
                self.raw_dir / "llm_usage.ledger.v1.json",
                {"schema_version": "1.0", "requests": list(self._ledger)},
            )
        if self.artifacts_dir is None:
            return
        totals: dict[str, dict[str, object]] = defaultdict(
            lambda: {
                "request_count": 0,
                "logical_request_count": 0,
                "prompt_chars": 0,
                "request_bytes": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "cache_hits": 0,
                "schema_fallbacks": 0,
                "reported_tokens_unavailable": 0,
                "failed_logical_requests": 0,
            }
        )
        for item in self._ledger:
            flow = str(item["flow"])
            row = totals[flow]
            row["request_count"] = int(row["request_count"]) + int(item.get("network_attempts", 1))
            row["logical_request_count"] = int(row["logical_request_count"]) + 1
            for key in ("prompt_chars", "request_bytes", "prompt_tokens", "completion_tokens", "cached_tokens"):
                row[key] = int(row[key]) + int(item.get(key) or 0)
            row["cache_hits"] = int(row["cache_hits"]) + int(bool(item.get("cache_hit", False)))
            row["schema_fallbacks"] = int(row["schema_fallbacks"]) + int(bool(item.get("schema_fallback", False)))
            row["reported_tokens_unavailable"] = int(row["reported_tokens_unavailable"]) + int(
                not bool(item.get("reported_tokens_available", False))
            )
            row["failed_logical_requests"] = int(row["failed_logical_requests"]) + int(
                item.get("status") == "failed"
            )
        write_json_atomic(
            self.artifacts_dir / "llm_usage.v1.json",
            {
                "schema_version": "1.0",
                "request_count": sum(int(item.get("network_attempts", 1)) for item in self._ledger),
                "logical_request_count": len(self._ledger),
                "failed_logical_request_count": sum(
                    int(item.get("status") == "failed") for item in self._ledger
                ),
                "flows": {key: totals[key] for key in sorted(totals)},
            },
        )

    def _load_ledger(self) -> list[dict[str, object]]:
        if self.raw_dir is None:
            return []
        path = self.raw_dir / "llm_usage.ledger.v1.json"
        if not path.exists():
            return []
        try:
            payload = read_json(path)
            requests = payload.get("requests")
            if not isinstance(requests, list) or not all(isinstance(item, dict) for item in requests):
                raise ValueError("requests must be an object array")
            return [dict(item) for item in requests]
        except (OSError, ValueError, TypeError):
            # Telemetry must never prevent a job from resuming. A malformed
            # optional ledger starts a new in-memory sequence and is replaced
            # atomically on the next record.
            return []

    @staticmethod
    def _embedded_schema_prompt(system_prompt: str, schema: dict[str, Any], response_name: str) -> str:
        return (
            f"{system_prompt}\n\nJSON Schema ({response_name}):"
            + json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )


def _int_usage(usage: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _cached_tokens(usage: dict[str, Any]) -> int:
    direct = _int_usage(usage, "cached_tokens")
    if direct is not None:
        return direct
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    if isinstance(details, dict):
        value = details.get("cached_tokens") or details.get("cached_tokens_count")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from dubber.core.models import LLMSamplingParams
from dubber.providers.retry import request_with_retries
from dubber.llm.schema import schema_errors

logger = logging.getLogger(__name__)


class LLMStructuredOutputError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        content: str,
        body: str,
        kind: str = "structured_output",
        validation_errors: list[str] | None = None,
        network_attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.content = content
        self.body = body
        self.kind = kind
        self.validation_errors = list(validation_errors or [])
        self.network_attempts = network_attempts


class LLMStructuredResult(dict[str, Any]):
    def __init__(
        self,
        value: dict[str, Any],
        *,
        usage: dict[str, Any] | None = None,
        schema_fallback: bool = False,
        network_attempts: int = 1,
    ) -> None:
        super().__init__(value)
        self.usage = usage or {}
        self.schema_fallback = schema_fallback
        self.network_attempts = network_attempts


class LLMTextResult(str):
    usage: dict[str, Any]
    network_attempts: int

    def __new__(
        cls,
        value: str,
        *,
        usage: dict[str, Any] | None = None,
        network_attempts: int = 1,
    ) -> LLMTextResult:
        instance = super().__new__(cls, value)
        instance.usage = usage or {}
        instance.network_attempts = network_attempts
        return instance


class OpenAICompatibleLLMProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        client: httpx.AsyncClient | None = None,
        max_attempts: int = 5,
        retry_delay_sec: float = 0.5,
        request_timeout_sec: float = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.client = client
        self.request_timeout_sec = request_timeout_sec
        self.max_attempts = max_attempts
        self.retry_delay_sec = retry_delay_sec

    async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        return await self.complete_structured_json(
            system_prompt,
            user_prompt,
            schema,
            response_name="structured_output",
            response_description="Structured JSON response",
        )

    async def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        max_tokens: int | None = None,
        sampling: LLMSamplingParams | None = None,
    ) -> LLMTextResult:
        client = self.client or httpx.AsyncClient(timeout=self.request_timeout_sec)
        created_client = self.client is None
        try:
            effective_sampling = sampling or LLMSamplingParams(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                max_tokens=max_tokens,
            )
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                **effective_sampling.to_payload_dict(
                    default_temperature=0.0,
                    default_max_tokens=max_tokens,
                ),
            }

            async def request() -> httpx.Response:
                return await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )

            response = await request_with_retries(
                request,
                provider="llm",
                max_attempts=self.max_attempts,
                retry_delay_sec=self.retry_delay_sec,
            )
            content = self._extract_content(response).strip()
            usage = self._extract_usage(response)
            return LLMTextResult(content, usage=usage, network_attempts=1)
        finally:
            if created_client:
                await client.aclose()

    async def complete_structured_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        *,
        response_name: str,
        response_description: str,
        max_tokens: int | None = None,
        schema_mode: str = "lean_fallback",
        sampling: LLMSamplingParams | None = None,
    ) -> dict[str, Any]:
        client = self.client or httpx.AsyncClient(timeout=self.request_timeout_sec)
        created_client = self.client is None
        try:
            embedded = schema_mode == "embedded"
            fallback = False
            response = await self._request_structured(
                client,
                system_prompt=self._structured_system_prompt(
                    system_prompt, schema=schema, response_name=response_name
                ) if embedded else system_prompt,
                user_prompt=user_prompt,
                schema=schema,
                response_name=response_name,
                response_description=response_description,
                max_tokens=max_tokens,
                sampling=sampling,
            )
            usage = self._extract_usage(response)
            try:
                normalized = self._parse_structured_response(response, schema=schema)
            except LLMStructuredOutputError as first_error:
                fallback = True
                response = await self._request_structured(
                    client,
                    system_prompt=self._structured_system_prompt(
                        system_prompt, schema=schema, response_name=response_name
                    ),
                    user_prompt=self._repair_user_prompt(user_prompt, first_error),
                    schema=schema,
                    response_name=response_name,
                    response_description=response_description,
                    max_tokens=max_tokens,
                    sampling=sampling,
                )
                usage = self._merge_usage(usage, self._extract_usage(response))
                try:
                    normalized = self._parse_structured_response(response, schema=schema)
                except LLMStructuredOutputError as second_error:
                    second_error.network_attempts = 2
                    raise
        finally:
            if created_client:
                await client.aclose()
        return LLMStructuredResult(
            normalized,
            usage=usage,
            schema_fallback=fallback,
            network_attempts=2 if fallback else 1,
        )

    async def _request_structured(
        self,
        client: httpx.AsyncClient,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any],
        response_name: str,
        response_description: str,
        max_tokens: int | None,
        sampling: LLMSamplingParams | None = None,
    ) -> httpx.Response:
        effective_sampling = sampling or LLMSamplingParams(max_tokens=max_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **effective_sampling.to_payload_dict(
                default_temperature=0.0,
                default_max_tokens=max_tokens,
            ),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response_name,
                    "description": response_description,
                    "schema": schema,
                    "strict": True,
                },
            },
        }

        async def request() -> httpx.Response:
            return await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )

        return await request_with_retries(
            request,
            provider="llm",
            max_attempts=self.max_attempts,
            retry_delay_sec=self.retry_delay_sec,
        )

    def _parse_structured_response(
        self,
        response: httpx.Response,
        *,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        content = self._extract_content(response)
        try:
            parsed = self._loads_json(content)
        except (json.JSONDecodeError, ValueError) as exc:
            preview = self._preview(content)
            body_preview = self._preview(response.text)
            logger.error("llm response was not parseable JSON content_preview=%r body_preview=%r", preview, body_preview)
            raise LLMStructuredOutputError(
                f"LLM response was not parseable JSON: {preview}",
                content=content,
                body=response.text,
                kind="json_parse",
            ) from exc
        normalized = self._normalize_structured_json(parsed, schema=schema)
        if normalized is None:
            preview = self._preview(content)
            body_preview = self._preview(response.text)
            logger.error(
                "llm json response was not an object type=%s content_preview=%r body_preview=%r",
                type(parsed).__name__,
                preview,
                body_preview,
            )
            raise LLMStructuredOutputError(
                f"LLM JSON response must be an object: {preview}",
                content=content,
                body=response.text,
                kind="json_shape",
            )
        errors = schema_errors(normalized, schema)
        if errors:
            raise LLMStructuredOutputError(
                "LLM JSON response failed schema validation: " + "; ".join(errors[:5]),
                content=content,
                body=response.text,
                kind="schema_validation",
                validation_errors=errors[:5],
            )
        return normalized

    @staticmethod
    def _repair_user_prompt(user_prompt: str, error: LLMStructuredOutputError) -> str:
        issues = error.validation_errors or [str(error)]
        invalid = error.content[:12_000]
        return (
            f"{user_prompt}\n\n"
            "REPAIR ONLY: The previous JSON output failed validation. Correct its shape/fields "
            "without changing the requested meaning or segment identities. Return JSON only.\n"
            f"Validation issues: {'; '.join(issues[:5])}\n"
            f"Previous invalid JSON/output:\n{invalid}"
        )

    def _normalize_structured_json(self, parsed: Any, *, schema: dict[str, Any]) -> dict[str, Any] | None:
        if isinstance(parsed, dict):
            array_property = self._single_required_array_property(schema)
            if array_property is not None and schema_errors(parsed, schema):
                properties = schema.get("properties")
                property_schema = properties.get(array_property) if isinstance(properties, dict) else None
                item_schema = property_schema.get("items") if isinstance(property_schema, dict) else None
                if isinstance(item_schema, dict) and not schema_errors(parsed, item_schema):
                    logger.warning(
                        "llm returned one array item as the top-level JSON object; wrapping it in schema property %s",
                        array_property,
                    )
                    return {array_property: [parsed]}
            return parsed
        array_property = self._single_required_array_property(schema)
        if isinstance(parsed, list) and array_property is not None:
            logger.warning(
                "llm returned a top-level JSON array; wrapping it in schema property %s",
                array_property,
            )
            return {array_property: parsed}
        return None

    def _single_required_array_property(self, schema: dict[str, Any]) -> str | None:
        if schema.get("type") != "object":
            return None
        required = schema.get("required")
        properties = schema.get("properties")
        if not isinstance(required, list) or len(required) != 1 or not isinstance(properties, dict):
            return None
        property_name = required[0]
        if not isinstance(property_name, str):
            return None
        property_schema = properties.get(property_name)
        if not isinstance(property_schema, dict) or property_schema.get("type") != "array":
            return None
        return property_name

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()

    def _extract_content(self, response: httpx.Response) -> str:
        content_type = response.headers.get("content-type", "")
        if "text/event-stream" not in content_type and not response.text.lstrip().startswith("data:"):
            try:
                payload = response.json()
                if not isinstance(payload, dict):
                    raise TypeError(f"top-level {type(payload).__name__}")
                choices = payload.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise TypeError("choices must be a non-empty object array")
                choice = choices[0]
                message = choice.get("message", {})
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise LLMStructuredOutputError(
                    "LLM response envelope is invalid",
                    content="",
                    body=response.text,
                    kind="response_envelope",
                ) from exc
            if isinstance(message, dict):
                parsed = message.get("parsed")
                if parsed is not None:
                    return json.dumps(parsed, ensure_ascii=False)
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return "".join(self._content_part_text(part) for part in content)
            return ""

        chunks: list[str] = []
        for event in response.text.split("\n\n"):
            event = event.strip()
            if not event:
                continue
            data_lines = [line.removeprefix("data:").strip() for line in event.splitlines() if line.startswith("data:")]
            for data in data_lines:
                if data == "[DONE]":
                    continue
                payload = json.loads(data)
                choices = payload.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                if isinstance(delta, dict) and delta.get("content"):
                    chunks.append(str(delta["content"]))
                message = choices[0].get("message", {})
                if isinstance(message, dict) and message.get("content"):
                    chunks.append(str(message["content"]))
        content = "".join(chunks).strip()
        if not content:
            logger.error("llm stream response did not include completion content body_preview=%r", self._preview(response.text))
            raise ValueError("LLM stream response did not include completion content")
        return content

    def _extract_usage(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError:
            return {}
        if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
            return dict(payload["usage"])
        return {}

    def _merge_usage(self, first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
        merged = dict(second)
        for key in ("prompt_tokens", "input_tokens", "completion_tokens", "output_tokens", "total_tokens"):
            values = [value for value in (first.get(key), second.get(key)) if isinstance(value, int)]
            if values:
                merged[key] = sum(values)
        for key in ("prompt_tokens_details", "input_tokens_details"):
            first_details = first.get(key)
            second_details = second.get(key)
            if not isinstance(first_details, dict) and not isinstance(second_details, dict):
                continue
            details = {**(first_details or {}), **(second_details or {})}
            for detail_key in ("cached_tokens", "cached_tokens_count"):
                values = [
                    value
                    for value in (
                        (first_details or {}).get(detail_key),
                        (second_details or {}).get(detail_key),
                    )
                    if isinstance(value, int)
                ]
                if values:
                    details[detail_key] = sum(values)
            merged[key] = details
        return merged

    def _loads_json(self, content: str) -> Any:
        content = content.strip()
        if not content:
            raise ValueError("LLM response content is empty")
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            fenced = self._extract_fenced_json(content)
            if fenced is not None:
                return json.loads(fenced)
            embedded = self._extract_embedded_json(content)
            if embedded is not None:
                return embedded
            raise

    def _extract_fenced_json(self, content: str) -> str | None:
        stripped = content.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 3:
                body = "\n".join(lines[1:-1]).strip()
                if body.startswith("json"):
                    body = body[4:].lstrip()
                return body or None
        return None

    def _extract_embedded_json(self, content: str) -> Any | None:
        decoder = json.JSONDecoder()
        for index, char in enumerate(content):
            if char not in "[{":
                continue
            try:
                parsed, _ = decoder.raw_decode(content[index:])
            except json.JSONDecodeError:
                continue
            return parsed
        return None

    def _content_part_text(self, part: object) -> str:
        if isinstance(part, str):
            return part
        if not isinstance(part, dict):
            return ""
        text = part.get("text")
        if isinstance(text, str):
            return text
        if isinstance(text, dict) and isinstance(text.get("value"), str):
            return str(text["value"])
        return ""

    def _preview(self, value: str, limit: int = 500) -> str:
        normalized = " ".join(value.split())
        if len(normalized) <= limit:
            return normalized
        return f"{normalized[:limit]}..."

    def _structured_system_prompt(self, system_prompt: str, *, schema: dict[str, Any], response_name: str) -> str:
        schema_text = json.dumps(schema, ensure_ascii=False)
        return f"{system_prompt}\n\nJSON Schema ({response_name}):\n{schema_text}"

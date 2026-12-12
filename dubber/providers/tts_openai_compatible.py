from __future__ import annotations

from pathlib import Path
import wave
import base64
import io

import httpx

from dubber.providers.base import TTSResult
from dubber.providers.retry import ProviderRequestError, request_with_retries


class OpenAICompatibleTTSProvider:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        voice: str = "default",
        client: httpx.AsyncClient | None = None,
        max_attempts: int = 5,
        retry_delay_sec: float = 0.5,
        request_timeout_sec: float = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.client = client
        self.request_timeout_sec = request_timeout_sec
        self.max_attempts = max_attempts
        self.retry_delay_sec = retry_delay_sec

    async def synthesize(self, text: str, voice: str, output_path: Path, *, phoneme_dict: dict[str, str] | None = None, check_pause=None) -> TTSResult:
        client = self.client or httpx.AsyncClient(timeout=self.request_timeout_sec)
        created_client = self.client is None

        async def request() -> httpx.Response:
            if check_pause:
                check_pause()
            return await client.post(
                f"{self.base_url}/audio/speech",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": text, "voice": voice, **({"phoneme_dict": phoneme_dict} if phoneme_dict else {})},
            )

        try:
            response = await request_with_retries(
                request,
                provider="tts",
                max_attempts=self.max_attempts,
                retry_delay_sec=self.retry_delay_sec,
            )
        finally:
            if created_client:
                await client.aclose()
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if not content_type.startswith("audio/"):
            raise ValueError(f"TTS response has invalid audio content type: {content_type or 'missing'}")
        if not response.content:
            raise ValueError("TTS response body is empty")
        return self.write_audio(response.content, output_path)

    @staticmethod
    def write_audio(audio: bytes, output_path: Path) -> TTSResult:
        duration_ms = validate_wav(audio)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        attempt_path = output_path.with_name(f".{output_path.name}.provider-attempt")
        attempt_path.write_bytes(audio)
        attempt_path.replace(output_path)
        return TTSResult(
            audio_path=output_path,
            duration_ms=duration_ms,
            provider_metadata={
                "content_type": "audio/wav",
                "response_bytes": len(audio),
                "duration_ms": duration_ms,
            },
        )

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()

    async def batch_audio(self, texts: list[str], *, voice: str = "", phoneme_dict: dict | None = None, check_pause=None) -> dict[int, bytes]:
        async with httpx.AsyncClient(timeout=self.request_timeout_sec) as client:
            async def request():
                if check_pause:
                    check_pause()
                return await client.post(
                    f"{self.base_url}/audio/speech/batch",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"inputs": texts, "voice": voice or self.voice, "response_format": "wav", "batch_size": len(texts),
                          **({"phoneme_dict": phoneme_dict} if phoneme_dict else {})},
                )

            if len(texts) < 2:
                return {}
            try:
                response = await request_with_retries(request, provider="tts", max_attempts=self.max_attempts,
                                                      retry_delay_sec=self.retry_delay_sec)
            except ProviderRequestError as exc:
                if not isinstance(exc.cause, httpx.HTTPStatusError) or exc.cause.response.status_code != 413:
                    raise
                mid = len(texts) // 2
                left = await self.batch_audio(texts[:mid], voice=voice, phoneme_dict=phoneme_dict, check_pause=check_pause)
                right = await self.batch_audio(texts[mid:], voice=voice, phoneme_dict=phoneme_dict, check_pause=check_pause)
                return left | {mid + i: audio for i, audio in right.items()}
            return decode_batch(response.json(), texts)


def validate_wav(audio: bytes) -> int:
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav:
            frames = wav.getnframes()
            if wav.getsampwidth() != 2 or wav.getframerate() <= 0 or frames <= 0:
                raise ValueError
            wav.setpos(frames - 1)
            if len(wav.readframes(1)) != 2 * wav.getnchannels():
                raise ValueError
            return int(frames * 1000 / wav.getframerate())
    except (wave.Error, EOFError, ValueError, OSError) as exc:
        raise ValueError("TTS response is not a decodable WAV") from exc


def decode_batch(payload: dict, texts: list[str]) -> dict[int, bytes]:
    result = {}
    seen = set()
    for item in payload["items"]:
        i = item.get("index")
        if type(i) is not int or not 0 <= i < len(texts) or i in seen:
            raise ValueError("Invalid batch index")
        seen.add(i)
        if item.get("text") != texts[i].strip():
            continue
        try:
            audio = base64.b64decode(item["audio_base64"], validate=True)
            validate_wav(audio)
        except (ValueError, KeyError, TypeError):
            continue
        result[i] = audio
    return result


async def speech_catalog(service, selections):
    """Validate the effective voices and features once per render or preview."""
    headers = {"Authorization": f"Bearer {service.api_key}"} if service.api_key else {}
    strict = "vieneu" in service.model.casefold()
    info = {}
    async with httpx.AsyncClient(timeout=5) as client:
        try:
            response = await client.get(f"{service.base_url.rstrip('/')}/models", headers=headers)
            models = response.raise_for_status().json()["data"]
            info = next((m for m in models if m["id"].casefold() == service.model.casefold()), {})
            strict |= any(m.get("owned_by") == "vieneu" for m in models)
        except httpx.HTTPStatusError as exc:
            if strict or exc.response.status_code not in (404, 405, 501):
                raise
        except (httpx.TransportError, ValueError, KeyError, TypeError, AttributeError):
            if strict:
                raise ValueError("Không xác minh được model VieNeu.")
        caps = info.get("capabilities") or {}
        if not isinstance(caps, dict):
            raise ValueError("Thông tin model không hợp lệ.")
        if strict or caps.get("voice_enrollment") or any(s.get("voice") for s in selections):
            response = await client.get(f"{service.base_url.rstrip('/')}/voices", headers=headers)
            ids = {v["id"] for v in response.raise_for_status().json()["data"]}
            for speech in selections:
                voice = speech.get("voice") or service.voice
                if voice not in ids:
                    raise ValueError(f"Giọng không có trong danh sách. Hãy chọn lại ID giọng ({voice}).")
        for speech in selections:
            if speech.get("emotion") and not caps.get("emotion_cues"):
                raise ValueError("Model không hỗ trợ biểu cảm.")
            if speech.get("phoneme_dict") and not caps.get("phoneme_dict"):
                raise ValueError("Model không hỗ trợ IPA.")
        return info

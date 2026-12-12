"""VieNeu voice management for trusted operators."""
import base64
import os
import re
import secrets
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Header, HTTPException, Response, Request

from dubber.providers.tts_openai_compatible import validate_wav


def register_voices(app: FastAPI, service_for_request):
    async def request(method, path, **kwargs):
        service = service_for_request()
        try:
            async with httpx.AsyncClient(timeout=60) as client:
                result = await client.request(
                    method, f"{service.base_url.rstrip('/')}/{path}",
                    headers={"Authorization": f"Bearer {service.api_key}"} if service.api_key else {},
                    **kwargs,
                )
                result.raise_for_status()
                return result
        except httpx.HTTPStatusError as exc:
            raise HTTPException(exc.response.status_code, "VieNeu từ chối yêu cầu.") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Không kết nối được VieNeu.") from exc

    def authorize(key):
        expected = os.getenv("VIDEO_DUBBER_VOICE_ADMIN_KEY")
        if not expected or not secrets.compare_digest(expected.encode(), key.encode()):
            raise HTTPException(403, "Quản lý giọng chưa bật hoặc khóa quản trị không đúng.")

    async def sample(file):
        audio = bytearray()
        async for chunk in file.stream():
            if len(audio) + len(chunk) > 4_000_000:
                raise HTTPException(413, "Mẫu tối đa 4 MB.")
            audio.extend(chunk)
        try:
            duration = validate_wav(audio)
        except ValueError as exc:
            raise HTTPException(422, "Cần file WAV PCM 16-bit.") from exc
        if not 3000 <= duration <= 8000:
            raise HTTPException(422, "Chọn đoạn âm thanh dài 3–8 giây.")
        return {"ref_audio_base64": base64.b64encode(audio).decode()}

    @app.get("/api/voices")
    async def voices():
        rows = (await request("GET", "voices")).json()["data"]
        return [{"id": v["id"], "name": v["name"], "source": v.get("source", "preset")} for v in rows]

    @app.post("/api/voices/denoise")
    async def denoise(file: Request, x_voice_key: str = Header("")):
        authorize(x_voice_key)
        result = await request("POST", "audio/denoise", json=await sample(file))
        return Response(result.content, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/api/voices", status_code=201)
    async def enroll(file: Request, name: str, consent: bool, denoise: bool = True, x_voice_key: str = Header("")):
        authorize(x_voice_key)
        if not consent:
            raise HTTPException(422, "Cần xác nhận quyền sử dụng giọng.")
        name = name.strip()
        if not re.fullmatch(r"[^\W_][\w .-]{0,63}", name):
            raise HTTPException(422, "Tên giọng không hợp lệ.")
        files = await sample(file)
        if any(name.casefold() in (v["id"].casefold(), v["name"].casefold()) for v in await voices()):
            raise HTTPException(409, "Tên giọng đã tồn tại.")
        await request("POST", "voices", json={**files, "name": name, "denoise": denoise})
        return {"name": name}

    @app.delete("/api/voices/{name}", status_code=204)
    async def delete(name: str, x_voice_key: str = Header("")):
        authorize(x_voice_key)
        if not re.fullmatch(r"[^\W_][\w .-]{0,63}", name) or not any(v["id"] == name and v["source"] in ("custom", "cloned") for v in await voices()):
            raise HTTPException(409, "Chỉ được xóa giọng tùy chỉnh.")
        await request("DELETE", "voices/" + quote(name, safe=""))

from pathlib import Path
import json
import shutil
import subprocess

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from dubber.core.io import read_json
from dubber.core.paths import WorkspacePaths
from dubber.pipeline.job_manager import JobManager
from dubber.providers.factory import build_provider_bundle
from web import app as web_app
from web import provider_settings
from web.app import create_app


@pytest.fixture
def provider_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "asr_service": {"base_url": "https://asr.test/v1", "api_key": "secret-asr", "model": "asr-default"},
        "llm_service": {"base_url": "https://llm.test/v1", "api_key": "secret-llm", "model": "llm-default"},
        "tts_service": {"base_url": "https://tts.test/v1", "api_key": "secret-tts", "model": "tts-default", "voice": "CDY"},
    }), encoding="utf-8")
    return path


def mock_catalog(monkeypatch, handler):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(provider_settings.httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handler), **kwargs,
    ))


def test_catalog_lists_models_and_both_voice_types_without_secrets(tmp_path, provider_config, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        name = request.url.host.split(".")[0]
        assert request.headers["Authorization"] == f"Bearer secret-{name}"
        if request.url.path == "/v1/voices":
            return httpx.Response(200, json={"data": [
                {"id": "Minh Đức", "name": "Minh Đức", "source": "preset", "description": "Giọng Bắc"},
                {"id": "CDY", "name": "Giọng của tôi", "source": "cloned", "description": "Cloned voice"},
            ]})
        return httpx.Response(200, json={"data": [{"id": f"{name}-available"}]})

    mock_catalog(monkeypatch, handler)
    response = TestClient(create_app(tmp_path / "workspace", config_path=provider_config)).get("/api/provider-settings")
    assert response.status_code == 200
    data = response.json()
    assert data["defaults"] == {"asr_model": "asr-default", "llm_model": "llm-default", "tts_model": "tts-default", "tts_voice": "CDY"}
    assert data["models"] == {kind: [f"{kind}-available"] for kind in ("asr", "llm", "tts")}
    assert [voice["source"] for voice in data["voices"]] == ["preset", "cloned"]
    assert data["voices"][1]["id"] == "CDY"
    assert data["errors"] == {} and len(requests) == 4
    assert "secret-" not in response.text and ".test" not in response.text


@pytest.mark.parametrize("failure", ["offline", "http", "malformed"])
def test_catalog_failure_preserves_defaults_and_other_providers(tmp_path, provider_config, monkeypatch, failure):
    def handler(request):
        if request.url.path == "/v1/voices":
            if failure == "offline":
                raise httpx.ConnectError("secret-tts must not leak", request=request)
            if failure == "http":
                return httpx.Response(401, text="secret-tts must not leak")
            return httpx.Response(200, json={"data": [{"name": "missing id"}]})
        return httpx.Response(200, json={"data": [{"id": "available"}]})

    mock_catalog(monkeypatch, handler)
    response = TestClient(create_app(tmp_path / "workspace", config_path=provider_config)).get("/api/provider-settings")
    data = response.json()
    assert response.status_code == 200
    assert data["voices"] == [] and data["errors"].keys() == {"tts_voices"}
    assert data["defaults"]["tts_voice"] == "CDY"
    assert data["models"]["tts"] == ["available"]
    assert "secret-" not in response.text


@pytest.mark.parametrize("source", ["upload", "trusted", "youtube"])
def test_job_selection_is_applied_and_persisted_for_resume(tmp_path, provider_config, monkeypatch, source):
    video = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
    ], check=True)
    workspace = tmp_path / "workspace"
    client = TestClient(create_app(workspace, trusted_dirs=[tmp_path], config_path=provider_config))
    selection = {"asr_model": "asr-chosen", "llm_model": "llm-chosen", "tts_model": "tts-chosen", "tts_voice": "Giọng clone của tôi"}
    if source == "upload":
        response = client.post("/api/jobs", params={"filename": video.name, **selection}, content=video.read_bytes(), headers={"content-type": "video/mp4"})
    elif source == "trusted":
        response = client.post("/api/jobs/from-source", json={"root_id": 0, "relative_path": video.name, **selection})
    else:
        def download(url, directory, max_bytes):
            target = directory / video.name
            shutil.copyfile(video, target)
            return target
        monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")
        monkeypatch.setattr(web_app, "download_youtube", download)
        response = client.post("/api/jobs/from-url", json={"url": "https://youtu.be/BaW_jenozKc", **selection})
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert client.get(f"/api/jobs/{job_id}").json()["review_kind"] == "source"
    resolved = read_json(workspace / job_id / "config.resolved.json")
    snapshot = resolved["config_snapshot"]
    for kind in ("asr", "llm", "tts"):
        assert snapshot[f"{kind}_service"]["model"] == selection[f"{kind}_model"]
        assert "api_key" not in snapshot[f"{kind}_service"]
    assert snapshot["tts_service"]["voice"] == selection["tts_voice"]
    original = provider_config.read_text(encoding="utf-8")
    provider_config.write_text(original.replace("-default", "-changed"), encoding="utf-8")
    paths = WorkspacePaths.create(workspace, job_id, create_dirs=False)
    restored = JobManager()._load_resolved_config(paths)
    bundle = build_provider_bundle(restored)
    assert bundle.asr.model == selection["asr_model"]
    assert bundle.llm.model == selection["llm_model"]
    assert bundle.tts.model == selection["tts_model"] and bundle.tts.voice == selection["tts_voice"]
    assert restored.tts_service.api_key == "secret-tts"
    assert "secret-" not in json.dumps(resolved)


@pytest.mark.parametrize("selection", [{"tts_voice": ""}, {"tts_voice": "bad\nvoice"}, {"llm_model": "x" * 201}, {"api_key": "forbidden"}])
def test_invalid_selections_do_not_create_jobs(tmp_path, selection):
    workspace = tmp_path / "workspace"
    response = TestClient(create_app(workspace)).post("/api/jobs/from-url", json={"url": "https://youtu.be/BaW_jenozKc", **selection})
    assert response.status_code == 422
    assert not list(workspace.glob("*/job_state.json"))


def test_catalog_includes_stage_models_for_gguf_and_distinct_http(tmp_path, monkeypatch):
    gguf_dir = tmp_path / "hy-mt"
    gguf_dir.mkdir()
    (gguf_dir / "Hy-MT3-1.8B-en-vi-Q8_0.gguf").write_bytes(b"GGUF")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "asr_service": {"base_url": "https://asr.test/v1", "api_key": "secret-asr", "model": "asr-default"},
        "llm_service": {"base_url": "https://llm.test/v1", "api_key": "secret-llm", "model": "flash"},
        "tts_service": {"base_url": "https://tts.test/v1", "api_key": "secret-tts", "model": "tts-default", "voice": "CDY"},
        "stage_models": {
            "translation": {
                "provider": "llama_cpp_server",
                "mode": "mt_plain",
                "model_path": str(gguf_dir),
                "model": "Hy-MT3-1.8B-en-vi-Q8_0.gguf",
            },
            "semantic_gate": {
                "provider": "openai_compatible",
                "base_url": "https://gate.test/v1",
                "api_key": "secret-gate",
                "model": "gate-default",
            },
        },
    }), encoding="utf-8")

    def handler(request):
        if request.url.path == "/v1/voices":
            return httpx.Response(200, json={"data": [{"id": "CDY", "name": "CDY", "source": "cloned"}]})
        if request.url.host == "gate.test":
            assert request.headers["Authorization"] == "Bearer secret-gate"
            return httpx.Response(200, json={"data": [{"id": "gate-default"}, {"id": "gate-pro"}]})
        return httpx.Response(200, json={"data": [{"id": f"{request.url.host.split('.')[0]}-model"}]})

    mock_catalog(monkeypatch, handler)
    response = TestClient(create_app(tmp_path / "workspace", config_path=config_path)).get("/api/provider-settings")
    assert response.status_code == 200
    data = response.json()
    assert data["stage_models"]["translation"] == {
        "provider": "llama_cpp_server",
        "mode": "mt_plain",
        "model": "Hy-MT3-1.8B-en-vi-Q8_0.gguf",
        "inherited": False,
        "models": ["Hy-MT3-1.8B-en-vi-Q8_0.gguf"],
    }
    assert data["stage_models"]["semantic_gate"] == {
        "provider": "openai_compatible",
        "mode": "llm_json",
        "model": "gate-default",
        "inherited": False,
        "models": ["gate-default", "gate-pro"],
    }
    assert set(data["stage_models"]) == {
        "translation",
        "semantic_gate",
        "glossary",
        "boundary",
        "semantic_retry",
        "tts_rephrase",
        "tts_semantic_gate",
        "source_normalization",
    }
    assert data["stage_models"]["glossary"]["inherited"] is True
    assert data["stage_models"]["glossary"]["model"] == "flash"
    assert str(gguf_dir) not in response.text
    assert "secret-" not in response.text


@pytest.mark.parametrize("source", ["upload", "trusted", "youtube"])
def test_job_stage_model_selection_persisted_and_restored(tmp_path, provider_config, monkeypatch, source):
    video = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video),
    ], check=True)
    workspace = tmp_path / "workspace"
    client = TestClient(create_app(workspace, trusted_dirs=[tmp_path], config_path=provider_config))
    stage_models = {
        "translation": "hy-mt3-chosen",
        "semantic_gate": "validator-chosen",
        "tts_rephrase": "rephrase-chosen",
    }
    if source == "upload":
        response = client.post(
            "/api/jobs",
            params={"filename": video.name, "llm_model": "llm-chosen", "stage_models": json.dumps(stage_models)},
            content=video.read_bytes(),
            headers={"content-type": "video/mp4"},
        )
    elif source == "trusted":
        response = client.post(
            "/api/jobs/from-source",
            json={"root_id": 0, "relative_path": video.name, "llm_model": "llm-chosen", "stage_models": stage_models},
        )
    else:
        def download(url, directory, max_bytes):
            target = directory / video.name
            shutil.copyfile(video, target)
            return target
        monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")
        monkeypatch.setattr(web_app, "download_youtube", download)
        response = client.post(
            "/api/jobs/from-url",
            json={"url": "https://youtu.be/BaW_jenozKc", "llm_model": "llm-chosen", "stage_models": stage_models},
        )

    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    paths = WorkspacePaths.create(workspace, job_id, create_dirs=False)
    restored = JobManager()._load_resolved_config(paths)
    bundle = build_provider_bundle(restored)
    assert bundle.llm.model == "llm-chosen"
    assert bundle.llm_for("translation").model == "hy-mt3-chosen"
    assert bundle.llm_for("semantic_gate").model == "validator-chosen"
    assert bundle.llm_for("tts_rephrase").model == "rephrase-chosen"
    assert bundle.llm_for("glossary").model == "llm-chosen"


def test_preflight_validates_stage_model_overrides_and_rejects_bad_gguf(tmp_path, monkeypatch):
    gguf_dir = tmp_path / "hy-mt"
    gguf_dir.mkdir()
    (gguf_dir / "good.gguf").write_bytes(b"GGUF")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "asr_service": {"base_url": "https://asr.test/v1", "api_key": "secret-asr", "model": "asr-default"},
        "llm_service": {"base_url": "https://llm.test/v1", "api_key": "secret-llm", "model": "flash"},
        "tts_service": {"base_url": "https://tts.test/v1", "api_key": "secret-tts", "model": "tts-default", "voice": "CDY"},
        "stage_models": {
            "translation": {
                "provider": "llama_cpp_server",
                "mode": "mt_plain",
                "model_path": str(gguf_dir),
                "model": "good.gguf",
            }
        },
    }), encoding="utf-8")
    monkeypatch.setattr("dubber.providers.llama_cpp_server.resolve_llama_server_binary", lambda *_: "/usr/bin/llama-server")
    monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")

    workspace = tmp_path / "workspace"
    client = TestClient(create_app(workspace, config_path=config_path))

    bad_role = client.post(
        "/api/jobs/from-url",
        json={
            "url": "https://youtu.be/BaW_jenozKc",
            "provider_mode": "openai_compatible",
            "stage_models": {"unknown_role": "x"},
        },
    )
    assert bad_role.status_code == 422

    bad_gguf = client.post(
        "/api/jobs/from-url",
        json={
            "url": "https://youtu.be/BaW_jenozKc",
            "provider_mode": "openai_compatible",
            "stage_models": {"translation": "missing.gguf"},
        },
    )
    assert bad_gguf.status_code == 400
    assert "missing.gguf" in bad_gguf.json()["detail"]


def test_vieneu_capabilities_and_preview(tmp_path, provider_config, monkeypatch):
    from dubber.tts.mock import synthesize_tone_wav
    wav = tmp_path / "sample.wav"
    synthesize_tone_wav(wav, 200)

    def handler(request):
        if request.url.path.endswith("/voices"):
            return httpx.Response(200, json={"data": [{"id": "Mai", "source": "custom"}]})
        if request.url.path.endswith("/speech"):
            assert json.loads(request.content)["voice"] == "Mai"
            return httpx.Response(200, content=wav.read_bytes())
        return httpx.Response(200, json={"data": [{"id": "tts-default", "capabilities": {"batching": True}}]})

    mock_catalog(monkeypatch, handler)
    client = TestClient(create_app(tmp_path / "workspace", config_path=provider_config))
    data = client.get("/api/provider-settings").json()
    assert data["voices"][0]["source"] == "cloned"
    assert data["tts_capabilities"]["tts-default"]["capabilities"]["batching"]
    assert client.post("/api/tts/preview", json={"text": "Xin chào", "voice": "Mai"}).content == wav.read_bytes()
    assert client.post("/api/tts/preview", json={"text": " "}).status_code == 422


def test_voice_management_guard_and_upload(tmp_path, provider_config, monkeypatch):
    from dubber.tts.mock import synthesize_tone_wav
    import base64
    sample = tmp_path / "sample.wav"
    synthesize_tone_wav(sample, 3300)

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "Mai", "name": "Mai", "source": "preset"}]})
        data = json.loads(request.content)
        assert base64.b64decode(data["ref_audio_base64"]) == sample.read_bytes()
        assert "ref_audio" not in data
        return httpx.Response(201, json={"name": "Lan"})

    mock_catalog(monkeypatch, handler)
    monkeypatch.setenv("VIDEO_DUBBER_VOICE_ADMIN_KEY", "test-key")
    client = TestClient(create_app(tmp_path / "workspace", config_path=provider_config))
    url = "/api/voices?name=Lan&consent=true"
    assert client.post(url).status_code == 403
    client.headers["X-Voice-Key"] = "test-key"
    assert client.delete("/api/voices/Mai").status_code == 409
    assert client.post(url, content=b"broken").status_code == 422
    assert client.post(url.replace("Lan", "Mai"), content=sample.read_bytes()).status_code == 409
    assert client.post(url, content=sample.read_bytes()).status_code == 201


def test_preview_checks_exact_voice_features_and_backpressure(tmp_path, provider_config, monkeypatch):
    calls = []

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{
                "id": "tts-default", "owned_by": "vieneu", "sample_rates": [24000],
                "capabilities": {"streaming": True},
            }]})
        if request.url.path.endswith("/voices"):
            return httpx.Response(200, json={"data": [{"id": "Mai Anh"}]})
        calls.append(json.loads(request.content))
        return httpx.Response(429, headers={"Retry-After": "7"})

    mock_catalog(monkeypatch, handler)
    client = TestClient(create_app(tmp_path / "workspace", config_path=provider_config))
    url = "/api/tts/preview"
    sample = {"text": "Xin chào", "voice": "Mai Anh", "stream": True}
    assert client.post(url, json={**sample, "voice": "Mai"}).status_code == 422
    for options in ({"emotion": "[cười]"}, {"phoneme_dict": {"AI": "ai"}}):
        assert client.post(url, json={**sample, "speech": options}).status_code == 422
    assert not calls
    result = client.post(url, json=sample)
    assert result.status_code == 429 and result.headers["Retry-After"] == "7"
    assert len(calls) == 1 and calls[0]["stream"] is True

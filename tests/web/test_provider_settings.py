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

import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dubber.core.io import read_json
from web import app as web_app
from web import video_download
from web.app import create_app


VIDEO_ID = "BaW_jenozKc"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"


@pytest.mark.parametrize("url", [
    f"https://youtu.be/{VIDEO_ID}?si=shared",
    f"https://www.youtube.com/watch?v={VIDEO_ID}&list=playlist",
    f"https://m.youtube.com/shorts/{VIDEO_ID}",
    f"https://youtube.com/embed/{VIDEO_ID}",
])
def test_normalizes_single_youtube_video(url):
    assert video_download.normalize_youtube_url(url) == VIDEO_URL


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "http://127.0.0.1/video.mp4",
    f"https://youtube.com.evil.test/watch?v={VIDEO_ID}",
    f"https://youtube.com@127.0.0.1/watch?v={VIDEO_ID}",
    f"https://youtube.com:8080/watch?v={VIDEO_ID}",
    "https://www.youtube.com/playlist?list=playlist", "https://youtube.com/@channel",
    "https://youtu.be/invalid", "--exec=command",
])
def test_rejects_non_video_urls_before_creating_job(tmp_path, url, monkeypatch):
    def unexpected_download(*args, **kwargs):
        pytest.fail("Invalid URL must not reach yt-dlp")

    monkeypatch.setattr(web_app, "download_youtube", unexpected_download)
    workspace = tmp_path / "workspace"
    response = TestClient(create_app(workspace)).post("/api/jobs/from-url", json={"url": url})
    assert response.status_code == 422
    assert not list(workspace.glob("*/job_state.json"))


def test_downloader_uses_bounded_single_video_command(tmp_path, monkeypatch):
    output = tmp_path / f"youtube_{VIDEO_ID}.mp4"

    def run(command, **kwargs):
        assert command[0] == "yt-dlp"
        assert command[-2:] == ["--", VIDEO_URL]
        assert "--ignore-config" in command and "--no-plugin-dirs" in command
        assert "--no-playlist" in command
        assert command[command.index("--match-filters") + 1] == "!is_live & !is_upcoming"
        assert command[command.index("--max-filesize") + 1] == "100"
        assert command[command.index("--remux-video") + 1] == "mp4"
        assert kwargs["timeout"] == 3600
        assert not kwargs.get("shell")
        output.write_bytes(b"downloaded-video")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(video_download.subprocess, "run", run)
    assert video_download.download_youtube(VIDEO_URL, tmp_path, 100) == output


@pytest.mark.parametrize("failure", ["process", "missing", "empty", "oversized", "timeout"])
def test_downloader_rejects_incomplete_or_failed_downloads(tmp_path, monkeypatch, failure):
    def run(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("yt-dlp", 3600)
        if failure in {"empty", "oversized"}:
            (tmp_path / f"youtube_{VIDEO_ID}.mp4").write_bytes(b"" if failure == "empty" else b"too large")
        return SimpleNamespace(returncode=1 if failure == "process" else 0, stderr="Video unavailable")

    monkeypatch.setattr(video_download.subprocess, "run", run)
    with pytest.raises((RuntimeError, ValueError)):
        video_download.download_youtube(VIDEO_URL, tmp_path, 5)


def test_url_job_downloads_then_runs_review_workflow_and_cleans_temp(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
    ], check=True)
    workspace = tmp_path / "workspace"
    temporary_paths = []

    def download(url, directory, max_bytes):
        assert url == VIDEO_URL
        assert max_bytes == 1000000
        assert read_json(next(workspace.glob("*/job_state.json")))["status"] == "pending"
        target = directory / f"youtube_{VIDEO_ID}.mp4"
        shutil.copyfile(source, target)
        temporary_paths.append(target)
        return target

    monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")
    monkeypatch.setattr(web_app, "download_youtube", download)
    monkeypatch.setenv("VIDEO_DUBBER_MAX_UPLOAD_BYTES", "1000000")
    client = TestClient(create_app(workspace))
    response = client.post("/api/jobs/from-url", json={
        "url": f"https://youtu.be/{VIDEO_ID}", "domain": "calculus", "glossary_review": True,
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    state = client.get(f"/api/jobs/{job_id}").json()
    assert state["status"] == "waiting_review" and state["review_kind"] == "source"
    config = read_json(workspace / job_id / "config.resolved.json")
    assert config["review_workflow"] and config["glossary_review"]
    assert config["domain"] == "calculus"
    assert client.get(f"/api/jobs/{job_id}/source").content == source.read_bytes()
    assert temporary_paths and not temporary_paths[0].parent.exists()


def test_failed_url_download_reports_error_and_removes_partial_files(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"

    def download(url, directory, max_bytes):
        (directory / "video.part").write_bytes(b"partial")
        raise RuntimeError("YouTube video unavailable")

    monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")
    monkeypatch.setattr(web_app, "download_youtube", download)
    client = TestClient(create_app(workspace))
    response = client.post("/api/jobs/from-url", json={"url": VIDEO_URL})
    assert response.status_code == 202
    state = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert state["status"] == "failed"
    assert "YouTube video unavailable" in state["last_error"]
    assert not list((workspace / "_downloads").iterdir())


def test_url_job_requires_downloader_before_creating_job(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(web_app.shutil, "which", lambda executable: None)
    response = TestClient(create_app(workspace)).post("/api/jobs/from-url", json={"url": VIDEO_URL})
    assert response.status_code == 503
    assert not list(workspace.glob("*/job_state.json"))

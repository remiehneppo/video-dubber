from pathlib import Path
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


def test_extract_and_sanitize_youtube_titles():
    assert video_download.extract_youtube_video_id(f"https://youtu.be/{VIDEO_ID}") == VIDEO_ID
    assert video_download.extract_youtube_video_id(f"https://www.youtube.com/shorts/{VIDEO_ID}") == VIDEO_ID
    assert video_download.sanitize_video_title("  Title \n with   spaces\t ") == "Title with spaces"
    assert video_download.sanitize_video_title("") is None
    assert video_download.sanitize_video_title(None) is None


def test_fetch_youtube_title_oembed_and_fallback(monkeypatch):
    class FakeResponse:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"title": "Sample OEmbed Title"}'

    monkeypatch.setattr(video_download, "urlopen", lambda req, timeout: FakeResponse())
    assert video_download.fetch_youtube_title(VIDEO_URL) == "Sample OEmbed Title"

    def fail_urlopen(req, timeout): raise OSError("Network down")
    monkeypatch.setattr(video_download, "urlopen", fail_urlopen)

    def fake_subprocess_run(cmd, **kwargs):
        assert cmd[0] == "yt-dlp" and "--print" in cmd
        return SimpleNamespace(returncode=0, stdout="Sample YTDLP Title\n", stderr="")

    monkeypatch.setattr(video_download.subprocess, "run", fake_subprocess_run)
    assert video_download.fetch_youtube_title(VIDEO_URL) == "Sample YTDLP Title"


def test_download_youtube_captures_stdout_title_sidecar(tmp_path, monkeypatch):
    output = tmp_path / f"youtube_{VIDEO_ID}.mp4"

    def run(command, **kwargs):
        output.write_bytes(b"video-bytes")
        return SimpleNamespace(returncode=0, stdout="My Lecture Title\n", stderr="")

    monkeypatch.setattr(video_download.subprocess, "run", run)
    result = video_download.download_youtube(VIDEO_URL, tmp_path, 1000)
    assert result == output
    assert video_download.read_youtube_title_sidecar(result) == "My Lecture Title"


def test_url_job_persists_and_surfaces_real_video_title_across_api(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
    ], check=True)
    workspace = tmp_path / "workspace"

    expected_title = "Gilbert Strang: Linear Algebra vs Calculus"

    def download(url, directory, max_bytes):
        target = directory / f"youtube_{VIDEO_ID}.mp4"
        shutil.copyfile(source, target)
        video_download.youtube_title_sidecar(target).write_text(expected_title, encoding="utf-8")
        return target

    monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")
    monkeypatch.setattr(web_app, "download_youtube", download)
    monkeypatch.setattr(web_app, "fetch_youtube_title", lambda url: expected_title)
    monkeypatch.setenv("VIDEO_DUBBER_MAX_UPLOAD_BYTES", "10000000")

    client = TestClient(create_app(workspace))
    response = client.post("/api/jobs/from-url", json={
        "url": VIDEO_URL, "domain": "math", "glossary_review": False,
    })
    assert response.status_code == 202
    data = response.json()
    job_id = data["job_id"]
    assert data["video_name"] == expected_title

    job_state = read_json(workspace / job_id / "job_state.json")
    assert job_state.get("video_title") == expected_title
    assert Path(job_state["input_file"]).name == f"youtube_{VIDEO_ID}.mp4"

    jobs = client.get("/api/jobs").json()["jobs"]
    assert len(jobs) == 1
    assert jobs[0]["video_name"] == expected_title

    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["video_name"] == expected_title


def test_video_name_resolution_priorities_and_cache(tmp_path):
    job_dir = tmp_path / "workspace" / "job_mock"
    job_dir.mkdir(parents=True)

    state = {"input_file": f"input/youtube_{VIDEO_ID}.mp4"}
    assert web_app._video_name(job_dir, state) == f"youtube_{VIDEO_ID}.mp4"

    web_app._cache_youtube_title(tmp_path / "workspace", VIDEO_ID, "Cached Title")
    assert web_app._video_name(job_dir, state) == "Cached Title"

    input_dir = job_dir / "input"
    input_dir.mkdir()
    (input_dir / "input_metadata.v1.json").write_text(f'{{"video_title": "Metadata Title"}}', encoding="utf-8")
    assert web_app._video_name(job_dir, state) == "Metadata Title"

    (job_dir / "video_title.txt").write_text("Sidecar Title", encoding="utf-8")
    assert web_app._video_name(job_dir, state) == "Sidecar Title"

    state["video_title"] = "State Title"
    assert web_app._video_name(job_dir, state) == "State Title"


def test_hydrate_workspace_youtube_titles(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    job_dir = workspace / "job_legacy"
    job_dir.mkdir()

    paths = web_app.WorkspacePaths.create(workspace, "job_legacy")
    store = web_app.CheckpointStore.create(paths.job_state_file, job_id="job_legacy", input_file=Path(f"input/youtube_{VIDEO_ID}.mp4"))
    store.mark_job(web_app.JobStatus.COMPLETED)
    store.save()

    monkeypatch.setattr(web_app, "fetch_youtube_title", lambda url: "Hydrated Legacy Title")
    hydrated = web_app.hydrate_workspace_youtube_titles(workspace)
    assert hydrated == 1

    reloaded = read_json(paths.job_state_file)
    assert reloaded["video_title"] == "Hydrated Legacy Title"
    assert web_app._video_name(job_dir, reloaded) == "Hydrated Legacy Title"


def test_fetch_youtube_metadata_captures_channel_from_oembed_and_ytdlp(monkeypatch):
    class FakeResponse:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'{"title": "Essence of Linear Algebra", "author_name": "3Blue1Brown"}'

    monkeypatch.setattr(video_download, "urlopen", lambda req, timeout: FakeResponse())
    meta = video_download.fetch_youtube_metadata(VIDEO_URL)
    assert meta.title == "Essence of Linear Algebra"
    assert meta.channel == "3Blue1Brown"

    monkeypatch.setattr(video_download, "urlopen", lambda req, timeout: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(
        video_download.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(returncode=0, stdout="Fallback Title\tMIT OpenCourseWare\n", stderr=""),
    )
    fallback = video_download.fetch_youtube_metadata(VIDEO_URL)
    assert fallback.title == "Fallback Title"
    assert fallback.channel == "MIT OpenCourseWare"


def test_url_job_preserves_custom_title_tags_and_slugged_job_id(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=2",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
    ], check=True)
    workspace = tmp_path / "workspace"

    def download(url, directory, max_bytes):
        target = directory / f"youtube_{VIDEO_ID}.mp4"
        shutil.copyfile(source, target)
        video_download.youtube_title_sidecar(target).write_text("Original YT Title", encoding="utf-8")
        video_download.youtube_meta_sidecar(target).write_text(
            '{"title": "Original YT Title", "channel": "MIT OpenCourseWare"}',
            encoding="utf-8",
        )
        return target

    monkeypatch.setattr(web_app.shutil, "which", lambda executable: "/usr/bin/yt-dlp")
    monkeypatch.setattr(web_app, "download_youtube", download)
    monkeypatch.setattr(
        web_app,
        "fetch_youtube_metadata",
        lambda url: video_download.YouTubeMetadata(
            video_id=VIDEO_ID,
            url=VIDEO_URL,
            title="Original YT Title",
            channel="MIT OpenCourseWare",
        ),
    )

    client = TestClient(create_app(workspace))
    response = client.post("/api/jobs/from-url", json={
        "url": VIDEO_URL,
        "title": "Bài 1: Đại số tuyến tính",
        "tags": ["đại số", "mit"],
        "notes": "Xem kỹ phần ma trận",
    })
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert "_bai-1-dai-so-tuyen-tinh_" in job_id

    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["video_name"] == "Bài 1: Đại số tuyến tính"
    assert detail["title_source"] == "user"
    assert detail["source_channel"] == "MIT OpenCourseWare"
    assert detail["source_type"] == "youtube"
    assert detail["tags"] == ["đại số", "mit"]
    assert detail["notes"] == "Xem kỹ phần ma trận"


def test_hydrate_workspace_youtube_titles_populates_channel(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    paths = web_app.WorkspacePaths.create(workspace, "job_legacy_channel")
    store = web_app.CheckpointStore.create(
        paths.job_state_file,
        job_id="job_legacy_channel",
        input_file=Path(f"input/youtube_{VIDEO_ID}.mp4"),
    )
    store.mark_job(web_app.JobStatus.COMPLETED)
    store.save()

    monkeypatch.setattr(
        web_app,
        "fetch_youtube_metadata",
        lambda url: video_download.YouTubeMetadata(
            video_id=VIDEO_ID,
            url=VIDEO_URL,
            title="Hydrated Title",
            channel="3Blue1Brown",
        ),
    )
    hydrated = web_app.hydrate_workspace_youtube_titles(workspace)
    assert hydrated == 1
    reloaded = read_json(paths.job_state_file)
    assert reloaded["video_title"] == "Hydrated Title"
    assert reloaded["source_channel"] == "3Blue1Brown"
    assert reloaded["source_type"] == "youtube"


def test_hydrate_does_not_pollute_youtube_cache_with_user_title(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    paths = web_app.WorkspacePaths.create(workspace, "job_user_named")
    store = web_app.CheckpointStore.create(
        paths.job_state_file,
        job_id="job_user_named",
        input_file=Path(f"input/youtube_{VIDEO_ID}.mp4"),
        video_title="Custom User Name",
        title_source="user",
    )
    store.mark_job(web_app.JobStatus.COMPLETED)
    store.save()

    monkeypatch.setattr(
        web_app,
        "fetch_youtube_metadata",
        lambda url: video_download.YouTubeMetadata(
            video_id=VIDEO_ID,
            url=VIDEO_URL,
            title="Real YouTube Title",
            channel="Real Channel",
        ),
    )
    hydrated = web_app.hydrate_workspace_youtube_titles(workspace)
    assert hydrated == 1
    reloaded = read_json(paths.job_state_file)
    assert reloaded["video_title"] == "Custom User Name"
    assert reloaded["source_channel"] == "Real Channel"
    cache = read_json(workspace / ".youtube_titles.json")
    assert cache[VIDEO_ID]["title"] == "Real YouTube Title"
    assert cache[VIDEO_ID]["channel"] == "Real Channel"




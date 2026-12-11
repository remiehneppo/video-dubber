from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from cli import build_parser, main
from dubber.core.enums import JobStatus, StageName, StageStatus
from web import app as web_app
from web.app import create_app


def test_web_api_lists_job_status_qa_and_output(tmp_path: Path, capsys) -> None:
    input_video = tmp_path / "web.mp4"
    workspace = tmp_path / "workspace"
    _make_sample_video(input_video)

    assert main(["run", "--input", str(input_video), "--workspace", str(workspace), "--provider-mode", "mock", "--no-glossary-review"]) == 0
    summary = json.loads(capsys.readouterr().out)
    job_id = summary["job_id"]

    client = TestClient(create_app(workspace))

    jobs = client.get("/api/jobs")
    assert jobs.status_code == 200
    assert jobs.json()["jobs"][0]["job_id"] == job_id
    assert jobs.json()["jobs"][0]["video_name"] == "web.mp4"

    status = client.get(f"/api/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["video_name"] == "web.mp4"
    assert status.json()["status"] == "completed"
    assert status.json()["stages"]["mixing"]["status"] == "completed"

    qa = client.get(f"/api/jobs/{job_id}/qa")
    assert qa.status_code == 200
    assert qa.json()["segments_total"] >= 1

    output = client.get(f"/api/jobs/{job_id}/output")
    assert output.status_code == 200
    assert output.headers["content-type"].startswith("video/mp4")
    assert output.content


def test_web_api_returns_404_for_missing_job(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "workspace"))

    response = client.get("/api/jobs/missing")

    assert response.status_code == 404


def test_websocket_progress_returns_job_state(tmp_path: Path, capsys) -> None:
    input_video = tmp_path / "ws.mp4"
    workspace = tmp_path / "workspace"
    _make_sample_video(input_video)

    assert main(["run", "--input", str(input_video), "--workspace", str(workspace), "--provider-mode", "mock", "--no-glossary-review"]) == 0
    summary = json.loads(capsys.readouterr().out)
    client = TestClient(create_app(workspace))

    with client.websocket_connect(f"/ws/jobs/{summary['job_id']}") as websocket:
        message = websocket.receive_json()

    assert message["job_id"] == summary["job_id"]
    assert message["status"] == "completed"
    assert message["stages"]["mixing"]["status"] == "completed"


def test_web_api_lists_batch_and_resolves_nested_job(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    batch = workspace / "batch_demo"
    job = batch / "jobs" / "job_nested"
    job.mkdir(parents=True)
    state = {
        "schema_version": "1.0",
        "batch_id": "batch_demo",
        "status": "running",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "jobs": [{"job_id": "job_nested", "status": "running"}],
    }
    (batch / "batch_state.json").write_text(json.dumps(state), encoding="utf-8")
    (job / "job_state.json").write_text(json.dumps({
        "job_id": "job_nested",
        "status": "running",
        "current_stage": "asr",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    client = TestClient(create_app(workspace))

    assert client.get("/api/batches").json()["batches"][0]["batch_id"] == "batch_demo"
    assert client.get("/api/batches/batch_demo").json()["status"] == "running"
    assert client.get("/api/jobs/job_nested").json()["current_stage"] == "asr"


def test_web_api_gets_and_locks_review_for_nested_job(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    job = workspace / "batch_demo" / "jobs" / "job_review"
    artifacts = job / "artifacts"
    artifacts.mkdir(parents=True)
    (job / "job_state.json").write_text(
        json.dumps({
            "job_id": "job_review",
            "status": "waiting_review",
            "current_stage": "translation",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }),
        encoding="utf-8",
    )
    required = {
        "schema_version": "1.0",
        "domain_profile": "generic@1",
        "cue_set_checksum": "a" * 64,
        "status": "required",
        "review_scope": "high_risk_cues",
        "cues": [
            {
                "cue_id": "cue_001",
                "source_text_raw": "thickness doctor",
                "source_text_normalized": "thickness dr",
                "display_text": "độ dày dr",
                "spoken_text": "độ dày d r",
                "protected_spans": [],
                "review_trigger_ids": ["risk:semantic_validation_failed"],
                "review_overrides": {"spoken_text": "độ dày d r"},
            }
        ],
    }
    (artifacts / "review.required.json").write_text(json.dumps(required), encoding="utf-8")
    client = TestClient(create_app(workspace))

    review = client.get("/api/jobs/job_review/review")

    assert review.status_code == 200
    assert review.json()["status"] == "required"
    assert review.json()["required"]["cues"][0]["cue_id"] == "cue_001"
    assert review.json()["locked"] is None

    locked_payload = {
        "schema_version": "1.0",
        "status": "locked",
        "cues": [
            {
                "cue_id": "cue_001",
                "review_overrides": {
                    "source_text_normalized": "thickness dr",
                    "display_text": "độ dày dr",
                    "spoken_text": "độ dày d r",
                    "protected_spans": [],
                    "start_ms": 120,
                    "end_ms": 1880,
                },
            }
        ],
    }

    locked = client.put("/api/jobs/job_review/review", json=locked_payload)

    assert locked.status_code == 200
    assert locked.json()["status"] == "locked"
    saved = json.loads((artifacts / "review.locked.json").read_text(encoding="utf-8"))
    assert saved["domain_profile"] == "generic@1"
    assert saved["cue_set_checksum"] == "a" * 64
    assert saved["cues"][0]["review_trigger_ids"] == ["risk:semantic_validation_failed"]
    assert saved["cues"][0]["review_overrides"]["spoken_text"] == "độ dày d r"
    assert saved["cues"][0]["review_overrides"]["source_text_normalized"] == "thickness dr"
    assert saved["cues"][0]["review_overrides"]["start_ms"] == 120
    assert saved["cues"][0]["review_overrides"]["end_ms"] == 1880
    current_review = client.get("/api/jobs/job_review/review").json()
    assert current_review["status"] == "locked"
    assert current_review["locked_covers_required"] is True
    assert current_review["locked"]["status"] == "locked"




def test_web_review_exposes_timing_only_items_as_advisories(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "job_timing_advisory" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts.parent / "job_state.json").write_text(json.dumps({
        "job_id": "job_timing_advisory",
        "status": "waiting_review",
        "current_stage": "translation",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    required = {
        "schema_version": "1.0",
        "status": "required",
        "cue_set_checksum": "a" * 64,
        "cues": [{
            "cue_id": "cue_timing",
            "risk_flags": ["tts_timing_density_high"],
            "review_trigger_ids": ["risk:tts_timing_density_high"],
            "review_overrides": {"display_text": "Dài.", "spoken_text": "Dài."},
        }],
    }
    (artifacts / "review.required.json").write_text(json.dumps(required), encoding="utf-8")
    client = TestClient(create_app(workspace))

    response = client.get("/api/jobs/job_timing_advisory/review")

    assert response.status_code == 200
    assert response.json()["status"] == "advisory"
    assert response.json()["required"]["cues"] == []
    assert [cue["cue_id"] for cue in response.json()["advisories"]] == ["cue_timing"]

def test_web_review_treats_stale_lock_as_editable_required_review(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "job_stale_review_lock" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts.parent / "job_state.json").write_text(json.dumps({
        "job_id": "job_stale_review_lock",
        "status": "waiting_review",
        "current_stage": "translation",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    required = {
        "schema_version": "1.0",
        "status": "required",
        "cue_set_checksum": "a" * 64,
        "cues": [{
            "cue_id": "cue_001",
            "review_trigger_ids": ["risk:semantic_validation_failed", "risk:tts_timing_density_high"],
            "review_overrides": {"display_text": "Bản dịch mới.", "spoken_text": "Bản dịch mới."},
        }],
    }
    stale_locked = {
        "schema_version": "1.0",
        "status": "locked",
        "cue_set_checksum": "a" * 64,
        "cues": [{
            "cue_id": "cue_001",
            "review_trigger_ids": ["risk:tts_timing_density_high"],
            "review_overrides": {"display_text": "Bản dịch cũ.", "spoken_text": "Bản dịch cũ."},
        }],
    }
    (artifacts / "review.required.json").write_text(json.dumps(required), encoding="utf-8")
    (artifacts / "review.locked.json").write_text(json.dumps(stale_locked), encoding="utf-8")
    client = TestClient(create_app(workspace))

    response = client.get("/api/jobs/job_stale_review_lock/review")

    assert response.status_code == 200
    assert response.json()["status"] == "required"
    assert response.json()["locked_covers_required"] is False
    assert response.json()["required"]["cues"][0]["review_overrides"]["display_text"] == "Bản dịch mới."

def test_web_review_lock_drops_unchanged_timing_fields(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    artifacts = workspace / "job_review_noop_timing" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts.parent / "job_state.json").write_text(json.dumps({
        "job_id": "job_review_noop_timing",
        "status": "waiting_review",
        "current_stage": "translation",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }), encoding="utf-8")
    required = {
        "schema_version": "1.0",
        "status": "required",
        "cues": [{
            "cue_id": "cue_001",
            "review_trigger_ids": ["risk:tts_timing_density_high"],
            "review_overrides": {
                "source_text_normalized": "Source.",
                "display_text": "Bản dịch.",
                "spoken_text": "Bản dịch.",
                "start_ms": 90_344,
                "end_ms": 94_964,
            },
        }],
    }
    (artifacts / "review.required.json").write_text(json.dumps(required), encoding="utf-8")
    client = TestClient(create_app(workspace))

    response = client.put("/api/jobs/job_review_noop_timing/review", json=required)

    assert response.status_code == 200
    overrides = response.json()["locked"]["cues"][0]["review_overrides"]
    assert "start_ms" not in overrides
    assert "end_ms" not in overrides
    assert overrides["display_text"] == "Bản dịch."


def test_web_studio_serves_ui_assets_and_meta(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "workspace"))

    root = client.get("/")
    css = client.get("/static/app.css")
    script = client.get("/static/app.js")
    meta = client.get("/api/meta")

    assert root.status_code == 200
    assert "Video Dubber Studio" in root.text
    assert css.status_code == 200
    assert "--blue:#0878d1" in css.text
    assert script.status_code == 200
    assert "refreshAll" in script.text
    assert "quality_attempts" in script.text
    assert "Văn bản thực tế đã dùng để tạo audio (final_text)" in script.text
    assert "Bản sẽ khóa để tạo giọng" in script.text
    assert "Cần kiểm tra" in script.text
    assert "Nguồn đã chuẩn hóa (source_text_normalized)" in script.text
    assert "Chưa đạt kiểm tra ngữ nghĩa" in script.text
    assert "Ước tính nguy cơ quá thời lượng" in script.text
    assert "Không cần duyệt bản dịch" in script.text
    assert 'state.review.status === "locked"' in script.text
    assert 'new URLSearchParams({no_cache: "false"})' in script.text
    assert "Có thể tiếp tục ngay với checkpoint và cache hợp lệ" in script.text
    assert "Pipeline chỉ tạo final_text thực tế ở bước tạo giọng" in script.text
    assert "resume-plan" in script.text
    assert "glossary-review" in script.text
    assert "Lưu & khóa glossary" in script.text
    assert meta.status_code == 200
    assert meta.json()["stages"] == [stage.value for stage in StageName]


def test_web_api_lists_enriched_job_progress(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    job = workspace / "job_progress"
    job.mkdir(parents=True)
    (job / "job_state.json").write_text(
        json.dumps({
            "job_id": "job_progress",
            "status": "running",
            "current_stage": "asr",
            "input_file": "input/linear-algebra.mp4",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "stages": {
                "job_init": {"status": "completed"},
                "audio_extract": {"status": "completed"},
                "vad": {"status": "running"},
            },
        }),
        encoding="utf-8",
    )

    listed = TestClient(create_app(workspace)).get("/api/jobs").json()["jobs"][0]

    assert listed["progress"] == 25
    assert listed["completed_stages"] == 2
    assert listed["total_stages"] == len(StageName)
    assert listed["has_output"] is False
    assert listed["batch_id"] is None
    assert listed["video_name"] == "linear-algebra.mp4"


def test_web_api_accepts_raw_video_upload_and_queues_job(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    queued: dict[str, object] = {}

    def fake_run(
        workspace_arg: Path,
        upload_path: Path,
        job_id: str,
        provider_mode: str,
        domain: str | None,
        domain_profile: str | None,
        glossary_review: bool,
        config_path: Path | None,
        selection=None,
    ) -> None:
        queued.update({
            "workspace": workspace_arg,
            "upload_path": upload_path,
            "job_id": job_id,
            "provider_mode": provider_mode,
            "domain": domain,
            "domain_profile": domain_profile,
            "glossary_review": glossary_review,
            "config_path": config_path,
            "content": upload_path.read_bytes(),
        })
        upload_path.unlink()

    monkeypatch.setattr(web_app, "_run_uploaded_job", fake_run)
    client = TestClient(create_app(workspace))

    response = client.post(
        "/api/jobs?filename=lesson.mp4&provider_mode=mock&domain=calculus&glossary_review=true",
        content=b"video-bytes",
        headers={"content-type": "video/mp4"},
    )

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert queued["job_id"] == response.json()["job_id"]
    assert queued["workspace"] == workspace
    assert queued["provider_mode"] == "mock"
    assert queued["domain"] == "calculus"
    assert queued["glossary_review"] is True
    assert queued["config_path"] is None
    assert queued["content"] == b"video-bytes"


def test_web_api_rejects_unsafe_upload_filename(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "workspace"))

    response = client.post(
        "/api/jobs?filename=../lesson.mp4",
        content=b"video-bytes",
        headers={"content-type": "video/mp4"},
    )

    assert response.status_code == 400


def test_web_api_previews_and_queues_resume(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    job = workspace / "job_resume"
    job.mkdir(parents=True)
    from dubber.orchestrator.checkpoint_store import CheckpointStore
    from dubber.core.enums import JobStatus
    store = CheckpointStore.create(job / "job_state.json", job_id="job_resume", input_file=Path("input/video.mp4"))
    store.mark_job(JobStatus.FAILED)
    store.save()
    calls: list[tuple[str, StageName | None, bool]] = []

    class FakePlan:
        def to_dict(self) -> dict[str, object]:
            return {
                "job_id": "job_resume",
                "start_stage": "tts",
                "from_stage": "tts",
                "no_cache": True,
                "preserve_checkpoints": False,
                "already_completed": False,
                "reason": "explicit stage",
            }

    class FakeManager:
        def plan_resume(
            self,
            workspace_arg: Path,
            job_id: str,
            *,
            from_stage: StageName | None,
            no_cache: bool,
        ) -> FakePlan:
            calls.append(("plan", from_stage, no_cache))
            return FakePlan()

        def resume(
            self,
            workspace_arg: Path,
            job_id: str,
            *,
            from_stage: StageName | None,
            no_cache: bool,
        ) -> None:
            calls.append(("resume", from_stage, no_cache))

    monkeypatch.setattr(web_app, "JobManager", FakeManager)
    client = TestClient(create_app(workspace))

    plan = client.get("/api/jobs/job_resume/resume-plan?from_stage=tts&no_cache=true")
    resumed = client.post("/api/jobs/job_resume/resume?from_stage=tts&no_cache=true")

    assert plan.status_code == 200
    assert plan.json()["start_stage"] == "tts"
    assert resumed.status_code == 202
    assert calls == [
        ("plan", StageName.TTS, True),
        ("resume", StageName.TTS, True),
    ]




def test_background_resume_marks_job_failed_when_worker_raises(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    paths = web_app.WorkspacePaths.create(workspace, "job_resume_failure")
    store = web_app.CheckpointStore.create(
        paths.job_state_file,
        job_id="job_resume_failure",
        input_file=Path("input/lesson.mp4"),
    )
    store.mark_stage(StageName.TRANSLATION, StageStatus.WAITING_REVIEW, done=0, total=1)
    store.mark_job(JobStatus.WAITING_REVIEW)
    store.save()

    class BrokenManager:
        def resume(self, *args, **kwargs) -> None:
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(web_app, "_web_job_manager", lambda: BrokenManager())

    web_app._resume_job(workspace, "job_resume_failure", None, False)

    saved = json.loads(paths.job_state_file.read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert saved["last_error"] == "RuntimeError: provider unavailable"

def test_web_api_recovers_interrupted_running_job_without_changing_checkpoint(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    paths = web_app.WorkspacePaths.create(workspace, "job_interrupted")
    store = web_app.CheckpointStore.create(
        paths.job_state_file,
        job_id="job_interrupted",
        input_file=Path("input/lesson.mp4"),
    )
    for stage in (StageName.JOB_INIT, StageName.AUDIO_EXTRACT, StageName.VAD, StageName.ASR, StageName.GLOSSARY, StageName.TRANSLATION):
        store.mark_stage(stage, StageStatus.COMPLETED, artifact=f"artifacts/{stage.value}.json")
    store.mark_stage(StageName.TTS, StageStatus.RUNNING, done=578, total=643)
    store.mark_job(JobStatus.RUNNING)
    store.save()
    checkpoint = paths.artifact_path("tts_segments.v1.json")
    checkpoint.write_text(json.dumps({"done": 578, "total": 643, "segments": [{"segment_id": "cue_1", "status": "completed"}]}), encoding="utf-8")
    checkpoint_before = checkpoint.read_bytes()
    client = TestClient(create_app(workspace))

    listed = client.get("/api/jobs").json()["jobs"][0]
    status = client.get("/api/jobs/job_interrupted")
    recovered = client.post("/api/jobs/job_interrupted/recover-interrupted")
    saved = json.loads(paths.job_state_file.read_text(encoding="utf-8"))

    assert listed["interrupted_recoverable"] is True
    assert status.json()["interrupted_recoverable"] is True
    assert recovered.status_code == 200
    assert recovered.json()["checkpoint_preserved"] is True
    assert saved["status"] == "failed"
    assert saved["current_stage"] == "tts"
    assert saved["stages"]["tts"]["status"] == "failed"
    assert saved["stages"]["tts"]["done"] == 578
    assert saved["stages"]["tts"]["total"] == 643
    assert "Interrupted during tts" in saved["last_error"]
    assert checkpoint.read_bytes() == checkpoint_before


def test_web_api_does_not_recover_job_started_after_app(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    app = create_app(workspace)
    paths = web_app.WorkspacePaths.create(workspace, "job_active")
    store = web_app.CheckpointStore.create(
        paths.job_state_file,
        job_id="job_active",
        input_file=Path("input/lesson.mp4"),
    )
    store.mark_stage(StageName.TTS, StageStatus.RUNNING, done=1, total=2)
    store.mark_job(JobStatus.RUNNING)
    store.save()
    client = TestClient(app)

    listed = client.get("/api/jobs").json()["jobs"][0]
    recovered = client.post("/api/jobs/job_active/recover-interrupted")

    assert listed["interrupted_recoverable"] is False
    assert recovered.status_code == 409
    assert "may still be running" in recovered.json()["detail"]


def test_web_api_browses_only_supported_videos_in_trusted_dir(tmp_path: Path) -> None:
    trusted = tmp_path / "videos"
    course = trusted / "course"
    course.mkdir(parents=True)
    (course / "lesson.mp4").write_bytes(b"video")
    (course / "notes.txt").write_text("private notes", encoding="utf-8")
    client = TestClient(create_app(tmp_path / "workspace", trusted_dirs=[trusted]))

    meta = client.get("/api/meta")
    root = client.get("/api/sources")
    nested = client.get("/api/sources", params={"root_id": 0, "path": "course"})

    assert meta.json()["trusted_dirs"] == [{"id": 0, "name": "videos"}]
    assert root.status_code == 200
    assert root.json()["entries"] == [{"type": "directory", "name": "course", "path": "course"}]
    assert nested.status_code == 200
    assert nested.json()["path"] == "course"
    assert nested.json()["parent"] == "."
    assert [entry["name"] for entry in nested.json()["entries"]] == ["lesson.mp4"]
    assert nested.json()["entries"][0]["type"] == "video"
    assert nested.json()["entries"][0]["size"] == 5


def test_web_api_blocks_traversal_and_symlink_escape_from_trusted_dir(tmp_path: Path) -> None:
    trusted = tmp_path / "videos"
    trusted.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (trusted / "escape.mp4").symlink_to(outside)
    client = TestClient(create_app(tmp_path / "workspace", trusted_dirs=[trusted]))

    listing = client.get("/api/sources")
    traversal = client.get("/api/sources", params={"root_id": 0, "path": "../"})
    symlink_job = client.post("/api/jobs/from-source", json={
        "root_id": 0,
        "relative_path": "escape.mp4",
        "provider_mode": "mock",
    })

    assert listing.status_code == 200
    assert listing.json()["entries"] == []
    assert traversal.status_code == 400
    assert symlink_job.status_code == 400


def test_web_api_queues_job_from_trusted_video_without_upload(tmp_path: Path, monkeypatch) -> None:
    trusted = tmp_path / "videos"
    trusted.mkdir()
    video = trusted / "lesson.mkv"
    video.write_bytes(b"host-video")
    queued: dict[str, object] = {}

    def fake_run(
        workspace_arg: Path,
        input_path: Path,
        job_id: str,
        provider_mode: str,
        domain: str | None,
        domain_profile: str | None,
        glossary_review: bool,
        config_path: Path | None,
        selection=None,
    ) -> None:
        queued.update({
            "workspace": workspace_arg,
            "input_path": input_path,
            "job_id": job_id,
            "provider_mode": provider_mode,
            "domain": domain,
            "domain_profile": domain_profile,
            "glossary_review": glossary_review,
            "config_path": config_path,
        })

    monkeypatch.setattr(web_app, "_run_source_job", fake_run)
    monkeypatch.setattr(web_app, "_preflight_provider", lambda provider_mode, config_path: None)
    workspace = tmp_path / "workspace"
    config_path = tmp_path / "config.local.yaml"
    client = TestClient(create_app(workspace, trusted_dirs=[trusted], config_path=config_path))

    response = client.post("/api/jobs/from-source", json={
        "root_id": 0,
        "relative_path": "lesson.mkv",
        "provider_mode": "openai_compatible",
        "domain": "ai_programming",
        "domain_profile": "ai_programming@1",
        "glossary_review": True,
    })

    assert response.status_code == 202
    assert response.json()["source"] == "trusted_dir"
    assert queued["workspace"] == workspace
    assert queued["input_path"] == video.resolve()
    assert queued["provider_mode"] == "openai_compatible"
    assert queued["domain"] == "ai_programming"
    assert queued["domain_profile"] == "ai_programming@1"
    assert queued["glossary_review"] is True
    assert queued["config_path"] == config_path
    assert video.read_bytes() == b"host-video"

def test_web_api_rejects_invalid_openai_provider_before_queue(tmp_path: Path, monkeypatch) -> None:
    trusted = tmp_path / "videos"
    trusted.mkdir()
    (trusted / "lesson.mp4").write_bytes(b"host-video")
    for name in (
        "ASR_BASE_URL",
        "ASR_API_KEY",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "TTS_BASE_URL",
        "TTS_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    workspace = tmp_path / "workspace"
    client = TestClient(
        create_app(workspace, trusted_dirs=[trusted]),
        raise_server_exceptions=False,
    )

    response = client.post("/api/jobs/from-source", json={
        "root_id": 0,
        "relative_path": "lesson.mp4",
        "provider_mode": "openai_compatible",
    })

    assert response.status_code == 400
    assert "provider config invalid; missing" in response.json()["detail"]
    assert list(workspace.glob("job_*/job_state.json")) == []


def test_web_api_persists_failed_state_when_background_job_crashes(tmp_path: Path, monkeypatch) -> None:
    trusted = tmp_path / "videos"
    trusted.mkdir()
    (trusted / "lesson.mp4").write_bytes(b"host-video")

    class FailingManager:
        def run(self, options: object) -> None:
            raise RuntimeError("simulated background crash")

    monkeypatch.setattr(web_app, "JobManager", FailingManager)
    workspace = tmp_path / "workspace"
    client = TestClient(
        create_app(workspace, trusted_dirs=[trusted]),
        raise_server_exceptions=False,
    )

    response = client.post("/api/jobs/from-source", json={
        "root_id": 0,
        "relative_path": "lesson.mp4",
        "provider_mode": "mock",
    })

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    state = client.get(f"/api/jobs/{job_id}")
    assert state.status_code == 200
    assert state.json()["status"] == "failed"
    assert "simulated background crash" in state.json()["last_error"]



def test_web_cli_accepts_repeated_trusted_dirs(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    args = build_parser().parse_args([
        "web",
        "--trusted-dir", str(first),
        "--trusted-dir", str(second),
        "--config", "config.local.yaml",
    ])

    assert args.trusted_dirs == [str(first), str(second)]
    assert args.config == "config.local.yaml"


def test_web_app_fails_fast_for_missing_trusted_dir(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    try:
        create_app(tmp_path / "workspace", trusted_dirs=[missing])
    except ValueError as exc:
        assert "Trusted directory does not exist" in str(exc)
    else:
        raise AssertionError("missing trusted directory must be rejected")


def _make_sample_video(path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x90:rate=15:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def test_web_api_gets_and_locks_glossary_review(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    job = workspace / "job_glossary"
    artifacts = job / "artifacts"
    artifacts.mkdir(parents=True)
    (job / "job_state.json").write_text(
        json.dumps({
            "job_id": "job_glossary",
            "status": "waiting_review",
            "current_stage": "glossary",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }),
        encoding="utf-8",
    )
    draft = {
        "schema_version": "1.0",
        "domain": "calculus",
        "domain_profile": "calculus@1",
        "status": "draft",
        "terms": [
            {
                "term_id": "term_0001",
                "original": "derivative",
                "vietnamese": "đạo hàm",
                "category": "math_term",
                "confidence": 0.6,
                "locked": False,
                "source_segments": ["seg_1"],
                "notes": "",
            },
            {
                "term_id": "protected_dr",
                "original": "dr",
                "vietnamese": "d r",
                "category": "symbol",
                "confidence": 1.0,
                "locked": True,
                "protected": True,
                "spoken": "d r",
                "display": "dr",
                "forbidden": ["doctor"],
                "source_segments": ["seg_1"],
                "notes": "Protected domain notation.",
            },
        ],
    }
    (artifacts / "glossary.draft.json").write_text(json.dumps(draft), encoding="utf-8")
    client = TestClient(create_app(workspace))

    listed = client.get("/api/jobs").json()["jobs"][0]
    review = client.get("/api/jobs/job_glossary/glossary-review")

    assert listed["review_kind"] == "glossary"
    assert review.status_code == 200
    assert review.json()["status"] == "draft"
    assert review.json()["draft"]["terms"][0]["term_id"] == "term_0001"

    locked = client.put("/api/jobs/job_glossary/glossary-review", json={
        "schema_version": "1.0",
        "status": "locked",
        "terms": [
            {
                "term_id": "term_0001",
                "original": "derivative",
                "vietnamese": "đạo hàm số",
                "category": "math_term",
                "confidence": 0.95,
                "notes": "Dùng nhất quán trong bài.",
            },
            {
                "term_id": "protected_dr",
                "original": "doctor",
                "vietnamese": "bác sĩ",
                "category": "proper_noun",
                "confidence": 0.1,
                "notes": "attempted override",
            },
        ],
    })

    assert locked.status_code == 200
    payload = locked.json()["locked"]
    assert payload["status"] == "locked"
    assert payload["domain_profile"] == "calculus@1"
    assert payload["terms"][0]["vietnamese"] == "đạo hàm số"
    assert payload["terms"][0]["confidence"] == 0.95
    assert payload["terms"][0]["locked"] is True
    assert payload["terms"][1]["vietnamese"] == "d r"
    assert payload["terms"][1]["protected"] is True
    assert json.loads((artifacts / "glossary.locked.json").read_text(encoding="utf-8"))["status"] == "locked"


def test_web_api_rejects_glossary_term_set_changes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    job = workspace / "job_glossary"
    artifacts = job / "artifacts"
    artifacts.mkdir(parents=True)
    (job / "job_state.json").write_text(
        json.dumps({"job_id": "job_glossary", "status": "waiting_review", "current_stage": "glossary"}),
        encoding="utf-8",
    )
    (artifacts / "glossary.draft.json").write_text(
        json.dumps({"status": "draft", "terms": [{"term_id": "term_1", "original": "x", "vietnamese": "ích", "confidence": 1.0}]}),
        encoding="utf-8",
    )
    client = TestClient(create_app(workspace))

    response = client.put("/api/jobs/job_glossary/glossary-review", json={"terms": []})

    assert response.status_code == 409
    assert "no longer match" in response.json()["detail"]


def test_web_api_accepts_duplicate_glossary_term_ids_in_draft_order(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    job = workspace / "job_duplicate_glossary"
    artifacts = job / "artifacts"
    artifacts.mkdir(parents=True)
    (job / "job_state.json").write_text(
        json.dumps({"job_id": "job_duplicate_glossary", "status": "waiting_review", "current_stage": "glossary"}),
        encoding="utf-8",
    )
    draft_terms = [
        {"term_id": "term_0001", "original": "planning", "vietnamese": "lập kế hoạch", "confidence": 0.9},
        {"term_id": "term_0001", "original": "rollout", "vietnamese": "rollout", "confidence": 0.8},
    ]
    (artifacts / "glossary.draft.json").write_text(
        json.dumps({"schema_version": "1.0", "status": "draft", "terms": draft_terms}),
        encoding="utf-8",
    )
    client = TestClient(create_app(workspace))

    response = client.put("/api/jobs/job_duplicate_glossary/glossary-review", json={
        "terms": [
            {**draft_terms[0], "vietnamese": "hoạch định"},
            {**draft_terms[1], "notes": "Giữ nguyên thuật ngữ tiếng Anh."},
        ],
    })

    assert response.status_code == 200
    locked = response.json()["locked"]["terms"]
    assert [term["term_id"] for term in locked] == ["term_0001", "term_0001"]
    assert locked[0]["vietnamese"] == "hoạch định"
    assert locked[1]["original"] == "rollout"


def test_web_api_upload_uses_clean_title_and_slugged_job_id(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(web_app, "_run_uploaded_job", lambda *args, **kwargs: None)
    client = TestClient(create_app(workspace))

    response = client.post(
        "/api/jobs?filename=Linear%20Algebra%20Part%201.mp4&tags=toan,dai%20so",
        content=b"video-bytes",
        headers={"content-type": "video/mp4"},
    )
    assert response.status_code == 202
    payload = response.json()
    job_id = payload["job_id"]
    assert "_linear-algebra-part-1_" in job_id
    assert payload["video_name"] == "Linear Algebra Part 1.mp4"

    detail = client.get(f"/api/jobs/{job_id}").json()
    assert detail["video_name"] == "Linear Algebra Part 1.mp4"
    assert detail["source_type"] == "upload"
    assert detail["tags"] == ["toan", "dai so"]


def test_web_api_patch_metadata_and_content_search(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    from dubber.core.paths import WorkspacePaths
    from dubber.orchestrator.checkpoint_store import CheckpointStore

    p1 = WorkspacePaths.create(workspace, "job_yt_math")
    s1 = CheckpointStore.create(
        p1.job_state_file,
        job_id="job_yt_math",
        input_file=Path("input/youtube_BaW_jenozKc.mp4"),
        video_title="Essence of Calculus",
        source_type="youtube",
        source_channel="3Blue1Brown",
        youtube_id="BaW_jenozKc",
    )
    s1.mark_job(JobStatus.COMPLETED)
    s1.save()
    (p1.artifact_path("dubbing_cues.v3.json")).write_text(json.dumps({
        "schema_version": "3.0",
        "cues": [{
            "cue_id": "cue_1",
            "start_ms": 72_000,
            "end_ms": 76_000,
            "source_text": "What is an integral in calculus?",
            "display_text": "Tích phân là diện tích dưới đường cong.",
            "spoken_text": "Tích phân là diện tích dưới đường cong.",
        }],
    }), encoding="utf-8")

    p2 = WorkspacePaths.create(workspace, "job_host_ai")
    s2 = CheckpointStore.create(
        p2.job_state_file,
        job_id="job_host_ai",
        input_file=Path("input/attention.mp4"),
        video_title="Attention Is All You Need",
        source_type="host",
    )
    s2.mark_job(JobStatus.COMPLETED)
    s2.save()
    (p2.artifact_path("glossary.locked.json")).write_text(json.dumps({
        "schema_version": "1.0",
        "domain": "ai",
        "status": "locked",
        "terms": [{"term_id": "t1", "original": "self-attention", "vietnamese": "tự chú ý"}],
    }), encoding="utf-8")

    client = TestClient(create_app(workspace))

    # Diacritic-insensitive search matching Vietnamese translation cue
    res_content = client.get("/api/jobs", params={"q": "duong cong"}).json()["jobs"]
    assert [item["job_id"] for item in res_content] == ["job_yt_math"]
    assert res_content[0]["match_source"] == "Bản dịch 01:12"
    assert "đường cong" in res_content[0]["match_snippet"]

    # Glossary search
    res_glossary = client.get("/api/jobs", params={"q": "tu chu y"}).json()["jobs"]
    assert [item["job_id"] for item in res_glossary] == ["job_host_ai"]
    assert res_glossary[0]["match_source"] == "Thuật ngữ"

    # Source filter
    res_yt = client.get("/api/jobs", params={"source_type": "youtube"}).json()["jobs"]
    assert [item["job_id"] for item in res_yt] == ["job_yt_math"]

    # Patch metadata (rename + tags + notes)
    patched = client.patch("/api/jobs/job_yt_math/metadata", json={
        "video_title": "Bản chất của Giải tích",
        "tags": ["giải tích", "3b1b"],
        "notes": "Tập 1 trong chuỗi video",
    })
    assert patched.status_code == 200
    assert patched.json()["video_name"] == "Bản chất của Giải tích"
    assert patched.json()["tags"] == ["giải tích", "3b1b"]
    assert (p1.root / "video_title.txt").read_text(encoding="utf-8") == "Bản chất của Giải tích"

    # Search immediately reflects new title without diacritics
    res_renamed = client.get("/api/jobs", params={"q": "ban chat giai tich"}).json()["jobs"]
    assert [item["job_id"] for item in res_renamed] == ["job_yt_math"]
    assert res_renamed[0]["match_source"] == "Tiêu đề"


def test_web_api_suggest_metadata_heuristic_and_apply(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    from dubber.core.paths import WorkspacePaths
    from dubber.orchestrator.checkpoint_store import CheckpointStore

    paths = WorkspacePaths.create(workspace, "job_suggest")
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_suggest",
        input_file=Path("input/video1.mp4"),
    )
    store.mark_job(JobStatus.COMPLETED)
    store.save()
    (paths.artifact_path("dubbing_cues.v3.json")).write_text(json.dumps({
        "schema_version": "3.0",
        "cues": [{
            "cue_id": "cue_1",
            "start_ms": 0,
            "end_ms": 4000,
            "source_text": "Eigenvalues measure scaling along eigenvectors.",
            "display_text": "Giá trị riêng đo hệ số co giãn dọc theo vectơ riêng.",
            "spoken_text": "Giá trị riêng đo hệ số co giãn dọc theo vectơ riêng.",
        }],
    }), encoding="utf-8")

    client = TestClient(create_app(workspace))
    response = client.post("/api/jobs/job_suggest/suggest-metadata", json={"use_llm": False, "apply_title": True})
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "heuristic"
    assert data["suggestion"]["auto_title_vi"] == "Giá trị riêng đo hệ số co giãn dọc theo vectơ riêng."
    assert data["job"]["video_name"] == "Giá trị riêng đo hệ số co giãn dọc theo vectơ riêng."
    assert data["job"]["title_source"] == "auto"


def test_web_api_lists_heuristic_summary_automatically_and_supports_llm_suggestion(
    tmp_path: Path,
    monkeypatch,
) -> None:
    workspace = tmp_path / "workspace"
    from dubber.core.paths import WorkspacePaths
    from dubber.orchestrator.checkpoint_store import CheckpointStore
    from dubber.providers.factory import ProviderBundle

    paths = WorkspacePaths.create(workspace, "job_auto_heuristic")
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_auto_heuristic",
        input_file=Path("input/youtube_BaW_jenozKc.mp4"),
        video_title="Linear Algebra",
        source_type="youtube",
        youtube_id="BaW_jenozKc",
    )
    store.mark_job(JobStatus.COMPLETED)
    store.save()
    (paths.root / "config.resolved.json").write_text(
        json.dumps({"provider_mode": "openai_compatible", "domain": "math"}),
        encoding="utf-8",
    )
    (paths.artifact_path("glossary.locked.json")).write_text(
        json.dumps({
            "schema_version": "1.0",
            "domain": "math",
            "status": "locked",
            "terms": [{"term_id": "t1", "original": "eigenvalue", "vietnamese": "giá trị riêng"}],
        }),
        encoding="utf-8",
    )
    (paths.artifact_path("dubbing_cues.v3.json")).write_text(
        json.dumps({
            "schema_version": "3.0",
            "cues": [{
                "cue_id": "cue_1",
                "start_ms": 0,
                "end_ms": 3000,
                "source_text": "Eigenvalues stretch eigenvectors.",
                "display_text": "Giá trị riêng làm co giãn vectơ riêng.",
                "spoken_text": "Giá trị riêng làm co giãn vectơ riêng.",
            }],
        }),
        encoding="utf-8",
    )

    client = TestClient(create_app(workspace))

    # Zero-cost heuristic summary & keywords appear automatically without manual suggest call
    listed = client.get("/api/jobs").json()["jobs"][0]
    assert "Giá trị riêng làm co giãn vectơ riêng." in (listed["content_summary"] or "")
    assert "giá trị riêng" in listed["keywords"]

    # Patching only tags must NOT set title_source="user"
    tag_patch = client.patch("/api/jobs/job_auto_heuristic/metadata", json={"tags": ["toán"]})
    assert tag_patch.status_code == 200
    assert tag_patch.json()["title_source"] is None

    # Regression test for 2-arg llm_for_role(bundle, role) inside suggest-metadata LLM path
    class FakeLLM:
        model = "gpt-test"

        async def complete_json(self, system_prompt: str, user_prompt: str, schema: dict) -> dict:
            return {
                "suggested_title_vi": "Đại số tuyến tính: Giá trị riêng",
                "content_summary": "Video giải thích trực quan về giá trị riêng và vectơ riêng.",
                "keywords": ["giá trị riêng", "vectơ riêng", "đại số"],
            }

    monkeypatch.setattr(
        web_app,
        "build_provider_bundle",
        lambda config: ProviderBundle(asr=None, llm=FakeLLM(), tts=None),
    )
    llm_res = client.post("/api/jobs/job_auto_heuristic/suggest-metadata", json={"use_llm": True, "apply_title": False})
    assert llm_res.status_code == 200
    payload = llm_res.json()
    assert payload["mode"] == "llm"
    assert payload["suggestion"]["auto_title_vi"] == "Đại số tuyến tính: Giá trị riêng"
    assert payload["job"]["video_name"] == "Linear Algebra"
    assert payload["job"]["auto_title_vi"] == "Đại số tuyến tính: Giá trị riêng"



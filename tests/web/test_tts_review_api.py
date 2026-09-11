from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.io import write_json_atomic
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
from dubber.tts.interactive_review import TTSReviewRequest
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.web_review import cue_set_checksum, persist_tts_review
from web import app as web_app
from web.app import create_app


def _cue(cue_id: str, start_ms: int) -> dict[str, object]:
    return {
        "cue_id": cue_id,
        "start_ms": start_ms,
        "end_ms": start_ms + 1000,
        "source_text": f"source {cue_id}",
        "display_text": f"display {cue_id}",
        "spoken_text": f"spoken {cue_id}",
    }


def _job(tmp_path: Path, cues: list[dict[str, object]], *, status: JobStatus) -> WorkspacePaths:
    workspace = tmp_path / "workspace"
    paths = WorkspacePaths.create(workspace, "job_tts_web")
    store = CheckpointStore.create(paths.job_state_file, job_id="job_tts_web", input_file=Path("input/video.mp4"))
    store.mark_stage(StageName.TTS, StageStatus.FAILED, done=0, total=len(cues), error="manual TTS failure")
    store.mark_job(status, error="manual TTS failure" if status == JobStatus.FAILED else None)
    store.save()
    checkpoint = SegmentCheckpointStore.create(
        paths.artifact_path("tts_segments.v1.json"),
        stage="tts",
        segment_ids=[str(cue["cue_id"]) for cue in cues],
    )
    for cue in cues:
        checkpoint.mark(str(cue["cue_id"]), StageStatus.FAILED, error="manual TTS failure")
    checkpoint.save()
    return paths


def _review_request(paths: WorkspacePaths, cue: dict[str, object], cues: list[dict[str, object]]) -> TTSReviewRequest:
    cue_id = str(cue["cue_id"])
    audio = paths.tts_dir / f"{cue_id}.attempt.wav"
    synthesize_tone_wav(audio, 500)
    return TTSReviewRequest(
        paths=paths,
        cue=cue,
        all_cues=cues,
        failed_row={
            "cue_id": cue_id,
            "final_error": f"{cue_id}: tts_semantic_quality_failed",
            "quality_attempts": [{
                "audio_path": paths.to_relative(audio),
                "duration_ms": 500,
                "ok": True,
                "semantic_ok": False,
                "asr_transcript": "heard mismatch",
                "cer": 0.5,
                "token_recall": 0.4,
            }],
        },
    )


def test_tts_review_api_queues_only_after_final_idempotent_decision(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cues = [_cue("cue_1", 0), _cue("cue_2", 1000)]
    paths = _job(tmp_path, cues, status=JobStatus.WAITING_REVIEW)
    artifact = persist_tts_review([_review_request(paths, cue, cues) for cue in cues])
    calls: list[str] = []
    monkeypatch.setattr(web_app, "_resume_job", lambda workspace, job_id, from_stage, no_cache: calls.append(job_id))
    client = TestClient(create_app(tmp_path / "workspace"))

    listed = client.get("/api/jobs").json()["jobs"][0]
    assert listed["review_kind"] == "tts"
    assert listed["tts_review_recoverable"] is False
    loaded = client.get("/api/jobs/job_tts_web/tts-review")
    assert loaded.status_code == 200
    attempt = artifact["cues"][1]["attempts"][0]
    audio = client.get(
        f"/api/jobs/job_tts_web/tts-review/audio/cue_2/{attempt['attempt_id']}"
    )
    assert audio.status_code == 200
    assert audio.headers["content-type"].startswith("audio/wav")

    first = client.post("/api/jobs/job_tts_web/tts-review/decisions", json={
        "review_id": artifact["review_id"],
        "cue_id": "cue_1",
        "action": "edit",
        "display_text": "fixed display",
        "spoken_text": "fixed spoken",
    })
    assert first.status_code == 200
    assert first.json()["review_status"] == "pending"
    assert calls == []

    final_payload = {
        "review_id": artifact["review_id"],
        "cue_id": "cue_2",
        "action": "accept_semantic",
        "attempt_id": attempt["attempt_id"],
    }
    final = client.post("/api/jobs/job_tts_web/tts-review/decisions", json=final_payload)
    assert final.status_code == 202
    assert final.json()["resume_queued"] is True
    assert calls == ["job_tts_web"]

    repeated = client.post("/api/jobs/job_tts_web/tts-review/decisions", json=final_payload)
    assert repeated.status_code == 200
    assert repeated.json()["idempotent"] is True
    assert calls == ["job_tts_web"]


def test_tts_review_api_rejects_stale_conflict_and_undeclared_audio(tmp_path: Path, monkeypatch) -> None:
    cues = [_cue("cue_1", 0)]
    paths = _job(tmp_path, cues, status=JobStatus.WAITING_REVIEW)
    artifact = persist_tts_review([_review_request(paths, cues[0], cues)])
    monkeypatch.setattr(web_app, "_resume_job", lambda *args: None)
    client = TestClient(create_app(tmp_path / "workspace"))

    stale = client.post("/api/jobs/job_tts_web/tts-review/decisions", json={
        "review_id": "old-review",
        "cue_id": "cue_1",
        "action": "retry",
    })
    undeclared = client.get("/api/jobs/job_tts_web/tts-review/audio/cue_1/attempt_missing")
    first = client.post("/api/jobs/job_tts_web/tts-review/decisions", json={
        "review_id": artifact["review_id"],
        "cue_id": "cue_1",
        "action": "edit",
        "display_text": "one",
        "spoken_text": "two",
    })
    conflict = client.post("/api/jobs/job_tts_web/tts-review/decisions", json={
        "review_id": artifact["review_id"],
        "cue_id": "cue_1",
        "action": "retry",
    })

    assert stale.status_code == 409
    assert undeclared.status_code == 404
    assert first.status_code == 202
    assert conflict.status_code == 409


def test_tts_review_recovery_is_explicit_and_does_not_run_provider(tmp_path: Path, monkeypatch) -> None:
    cues = [_cue("cue_legacy", 0)]
    paths = _job(tmp_path, cues, status=JobStatus.FAILED)
    request = _review_request(paths, cues[0], cues)
    write_json_atomic(paths.artifact_path("dubbing_cues.v3.json"), {"schema_version": "3.0", "cues": cues})
    write_json_atomic(
        paths.artifact_path("tts_manifest.v2.json"),
        {"schema_version": "2.0", "cue_set_checksum": cue_set_checksum(cues), "segments": []},
    )
    quality_path = paths.raw_dir / "tts" / "cue_legacy.quality.json"
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(quality_path, request.failed_row)

    class ForbiddenManager:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("recovery must not create a provider-backed manager")

    monkeypatch.setattr(web_app, "JobManager", ForbiddenManager)
    client = TestClient(create_app(tmp_path / "workspace"))

    before = client.get("/api/jobs").json()["jobs"][0]
    recovered = client.post("/api/jobs/job_tts_web/tts-review/recover")
    state = json.loads(paths.job_state_file.read_text(encoding="utf-8"))

    assert before["status"] == "failed"
    assert before["tts_review_recoverable"] is True
    assert recovered.status_code == 200
    assert recovered.json()["provider_calls"] == 0
    assert state["status"] == "waiting_review"
    assert state["stages"]["tts"]["status"] == "waiting_review"

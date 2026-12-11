"""HTTP actions for persisted review checkpoints; all execution stays in JobManager."""
from typing import Literal

from fastapi import BackgroundTasks, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline import workflow


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(min_length=1, max_length=128)


class SourceEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    segment_id: str = Field(min_length=1, max_length=200)
    source_text: str = Field(min_length=1, max_length=20000)


class SourceEdits(Approval):
    segments: list[SourceEdit] = Field(min_length=1, max_length=10000)


def register_workflow_routes(app, paths_for, lock, editor, tasks_resume, *, schedule_task=None):
    def snapshot(paths):
        root = paths.root
        phase = workflow.phase(root)
        state = read_json(paths.job_state_file)
        publication = workflow.published(root)
        return {"enabled": workflow.enabled(root), "phase": phase,
                "revision": workflow.revision(root, phase) if phase else None,
                "status": state["status"], "pause_requested": (root / ".pause-requested").exists(),
                "published_revision": publication.get("revision"),
                "output_stale": bool(publication) and publication.get("content_revision") != workflow.audio_revision(root)}

    def require_idle(paths):
        state = read_json(paths.job_state_file)
        if state["status"] in {"running", "pending", "pause_requested"}:
            raise HTTPException(409, "Job is busy")
        return state

    def reserve(paths):
        store = CheckpointStore.load(paths.job_state_file)
        store.mark_job(JobStatus.RUNNING)
        store.save()

    @app.get("/api/jobs/{job_id}/workflow")
    def get_workflow(job_id: str):
        return snapshot(paths_for(job_id))

    @app.get("/api/jobs/{job_id}/source-script")
    def get_source(job_id: str):
        paths = paths_for(job_id)
        raw = workflow.payload(paths.root, "transcript.v1.json")
        return {"revision": workflow.source_revision(paths.root),
                "segments": workflow.effective_transcript(paths.root, raw).get("segments", []),
                "editable": workflow.phase(paths.root) == "source" and read_json(paths.job_state_file)["status"] == "waiting_review"}

    @app.put("/api/jobs/{job_id}/source-script")
    def save_source(job_id: str, edits: SourceEdits):
        paths = paths_for(job_id)
        with lock(paths):
            require_idle(paths)
            if not get_source(job_id)["editable"] or edits.revision != workflow.source_revision(paths.root):
                raise HTTPException(409, "Source review is not editable or revision changed")
            raw = workflow.payload(paths.root, "transcript.v1.json")
            known = {str(row["segment_id"]) for row in raw.get("segments", [])}
            ids = [row.segment_id for row in edits.segments]
            if len(set(ids)) != len(ids) or not set(ids) <= known:
                raise HTTPException(400, "Unknown or duplicate source segment")
            previous = workflow.payload(paths.root, "source_edits.v1.json")
            changes = previous.get("segments", {}) if previous.get("base_revision") == workflow.digest(raw) else {}
            changes.update({row.segment_id: row.source_text for row in edits.segments})
            write_json_atomic(paths.artifact_path("source_edits.v1.json"), {"base_revision": workflow.digest(raw), "segments": changes})
            return get_source(job_id)

    @app.post("/api/jobs/{job_id}/workflow/approve/{phase}", status_code=202)
    def approve(job_id: str, phase: Literal["source", "script"], payload: Approval, tasks: BackgroundTasks):
        paths = paths_for(job_id)
        with lock(paths):
            state = require_idle(paths)
            if not workflow.enabled(paths.root) or workflow.phase(paths.root) != phase or state["status"] != "waiting_review":
                raise HTTPException(409, "This review is not active")
            if phase == "script" and state["stages"]["translation"]["status"] != "completed":
                raise HTTPException(409, "Resolve required translation review first")
            if phase == "script" and workflow.payload(paths.root, "tts_review.required.json").get("status") == "pending":
                raise HTTPException(409, "Resolve required audio review first")
            try:
                workflow.approve(paths.root, phase, payload.revision)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            review = workflow.payload(paths.root, "workflow.v1.json")
            review.pop("phase", None)
            write_json_atomic(paths.artifact_path("workflow.v1.json"), review)
            if phase == "script":
                store = CheckpointStore.load(paths.job_state_file)
                store.mark_stage(StageName.TTS, StageStatus.PENDING)
                store.save()
            reserve(paths)
            if schedule_task is not None:
                schedule_task(tasks, tasks_resume, paths)
            else:
                tasks.add_task(tasks_resume, paths)
        return {"status": "queued"}

    @app.post("/api/jobs/{job_id}/workflow/publish", status_code=202)
    def publish(job_id: str, payload: Approval, tasks: BackgroundTasks):
        paths = paths_for(job_id)
        with lock(paths):
            state = require_idle(paths)
            data = editor(paths)
            if workflow.phase(paths.root) != "audio" or state["stages"]["tts"]["status"] != "completed" or data["stale_count"]:
                raise HTTPException(409, "Generate and review all changed audio before publishing")
            if not workflow.approved(paths.root, "script"):
                raise HTTPException(409, "Approve current script before publishing")
            from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
            checkpoint = SegmentCheckpointStore.load(paths.artifact_path("tts_segments.v1.json"))
            checkpoint.invalidate_missing_artifacts(paths.root)
            if checkpoint.incomplete_segment_ids():
                raise HTTPException(409, {"message": "Audio changed or missing; regenerate these cues", "cue_ids": checkpoint.incomplete_segment_ids()})
            try:
                workflow.approve(paths.root, "audio", payload.revision)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            store = CheckpointStore.load(paths.job_state_file)
            store.mark_stage(StageName.MIXING, StageStatus.PENDING)
            store.save()
            reserve(paths)
            if schedule_task is not None:
                schedule_task(tasks, tasks_resume, paths)
            else:
                tasks.add_task(tasks_resume, paths)
        return {"status": "queued"}

    @app.post("/api/jobs/{job_id}/workflow/pause", status_code=202)
    def pause(job_id: str):
        paths = paths_for(job_id)
        state = read_json(paths.job_state_file)
        if state["status"] != "running":
            raise HTTPException(409, "Job is not running")
        (paths.root / ".pause-requested").touch()
        return {"status": "pause_requested"}

    @app.get("/api/jobs/{job_id}/editor/preview")
    def preview(job_id: str):
        from fastapi.responses import FileResponse
        paths = paths_for(job_id)
        path = paths.tts_dir / "mix.wav"
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Audio preview is not ready")
        return FileResponse(path, media_type="audio/wav")

"""Cue editing and media for the existing file-backed job workspace."""
from __future__ import annotations

import mimetypes
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from dubber.pipeline import workflow
from dubber.core.job_control import job_lock, JobBusy
from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.models import utc_now_iso
from dubber.core.paths import WorkspacePaths
from dubber.domain.profiles import protected_translation_errors
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.tts.interactive_review import load_tts_interactive_overrides, OVERRIDES_FILENAME
from dubber.tts.web_review import cue_set_checksum


class CueEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1, max_length=200)
    display_text: str = Field(min_length=1, max_length=20000)
    spoken_text: str = Field(min_length=1, max_length=20000)


class CueEdits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(min_length=1, max_length=64)
    cues: list[CueEdit] = Field(min_length=1, max_length=10000)


class RegenerateCues(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(min_length=1, max_length=64)
    cue_ids: list[str] = Field(default_factory=list, max_length=10000)


def media_response(request: Request, path: Path, media_type: str | None = None):
    """Single byte ranges keep seeking bounded on older Starlette versions too."""
    size = path.stat().st_size
    media_type = media_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    headers = {"Accept-Ranges": "bytes", "Content-Length": str(size), "Cache-Control": "no-cache"}
    if request.method == "HEAD":
        return Response(headers=headers, media_type=media_type)
    requested = request.headers.get("range")
    if not requested or request.headers.get("if-range"):
        return FileResponse(path, media_type=media_type, headers={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"})
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
    if len(requested) > 128 or not match or not any(match.groups()) or size == 0:
        raise HTTPException(416, "Invalid byte range", headers={"Content-Range": f"bytes */{size}"})
    left, right = match.groups()
    start = int(left) if left else max(0, size - int(right))
    end = min(size - 1, int(right)) if left and right else size - 1
    if start > end or start >= size:
        raise HTTPException(416, "Range outside media", headers={"Content-Range": f"bytes */{size}"})

    def chunks():
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers.update({"Content-Length": str(end - start + 1), "Content-Range": f"bytes {start}-{end}/{size}"})
    return StreamingResponse(chunks(), status_code=206, headers=headers, media_type=media_type)


def _safe_file(paths: WorkspacePaths, relative: str) -> Path:
    try:
        candidate = paths.root
        for part in Path(relative).parts:
            candidate /= part
            if candidate.is_symlink():
                raise ValueError("Media symlinks are not allowed")
        resolved = paths.resolve_relative(relative)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not resolved.is_file():
        raise HTTPException(404, "Media not found")
    return resolved


def _base_cues(paths: WorkspacePaths) -> list[dict]:
    for version in (3, 2):
        payload = workflow.payload(paths.root, f"dubbing_cues.v{version}.json")
        if "cues" in payload:
            return payload["cues"]
    return []


def _editor(paths: WorkspacePaths) -> dict:
    state = read_json(paths.job_state_file)
    cues = _base_cues(paths)
    overrides = load_tts_interactive_overrides(paths, expected_cue_set_checksum=cue_set_checksum(cues))
    rows = {str(row.get("cue_id") or row.get("segment_id")): row for row in workflow.payload(paths.root, "tts_manifest.v2.json").get("segments", [])}
    config = read_json(paths.root / "config.resolved.json") if (paths.root / "config.resolved.json").exists() else {}
    settings = config.get("config_snapshot", {}).get("tts_service", {})
    cap = float(settings.get("max_speedup_ratio", 1.2))
    samples = [(len(str(row.get("final_text", "")).split()), float(row.get("tts_duration_ms") or 0)) for row in rows.values()]
    total_ms = sum(ms for count, ms in samples if count and ms > 0)
    rate = sum(count for count, ms in samples if count and ms > 0) / (total_ms / 1000) if total_ms else 3.5
    rate = max(1, min(8, rate))
    result = []
    for index, cue in enumerate(cues):
        cue_id = str(cue["cue_id"])
        override, row = overrides.get(cue_id, {}), rows.get(cue_id, {})
        display = str(override.get("display_text", cue.get("display_text") or cue.get("translated_text") or ""))
        spoken = str(override.get("spoken_text", cue.get("spoken_text") or cue.get("translated_text") or ""))
        next_start = int(cues[index + 1]["start_ms"]) if index + 1 < len(cues) else int(cue["end_ms"])
        silence = min(int(settings.get("max_overflow_ms", 6000)), max(0, next_start - int(cue["end_ms"]) - int(settings.get("overflow_reserve_ms", 120))))
        stale = not row or row.get("spoken_text") != spoken or not (paths.root / str(row.get("audio_path", "missing"))).is_file()
        result.append({
            **cue, "display_text": display, "spoken_text": spoken,
            "final_text": row.get("final_text", ""), "stale": stale,
            "has_audio": bool(row.get("audio_path")),
            "tts_duration_ms": row.get("tts_duration_ms"),
            "overflow_ms": row.get("overflow_ms", 0),
            "warnings": row.get("warnings", []),
            "estimated_duration_ms": round(len(spoken.split()) / rate * 1000),
            "fit_warning": len(spoken.split()) / rate * 1000 > (int(cue["end_ms"]) - int(cue["start_ms"]) + silence) * cap,
        })
    return {
        "job_id": state["job_id"], "revision": workflow.digest([cues, workflow.payload(paths.root, OVERRIDES_FILENAME)]), "cues": result,
        "editable": state.get("status") == "completed" or (state.get("status") == "waiting_review" and workflow.phase(paths.root) in {"script", "audio"} and state.get("stages", {}).get("tts", {}).get("status") != "waiting_review"),
        "workflow": {"enabled": workflow.enabled(paths.root), "phase": workflow.phase(paths.root),
                     "revision": workflow.revision(paths.root, workflow.phase(paths.root)) if workflow.phase(paths.root) else None,
                     "output_stale": bool(workflow.published(paths.root)) and workflow.published(paths.root).get("content_revision") != workflow.audio_revision(paths.root)},
        "stale_count": sum(cue["stale"] for cue in result),
        "downloads": {"subtitles": bool(workflow.published_file(paths.root, "subtitles")) or paths.artifact_path("subtitles.ass").is_file(), "audio": bool(workflow.published_file(paths.root, "audio")) or (paths.audio_dir / "final_mix.wav").is_file()},
        "output_revision": workflow.published(paths.root).get("revision") or str(max((path.stat().st_mtime_ns for path in paths.output_dir.glob("*_vi.mp4")), default=0)),
        "provider_mode": read_json(paths.root / "config.resolved.json").get("provider_mode", "unknown") if (paths.root / "config.resolved.json").exists() else "unknown",
    }


@contextmanager
def _write_lock(paths: WorkspacePaths):
    try:
        with job_lock(paths.root):
            yield
    except JobBusy as exc:
        raise HTTPException(409, str(exc)) from exc


def register_studio_routes(app: FastAPI, workspace: Path, resolve_job, manager_factory) -> None:
    def paths_for(job_id: str) -> WorkspacePaths:
        job = resolve_job(workspace, job_id)
        candidate = workspace
        for part in job.relative_to(workspace).parts:
            candidate /= part
            if candidate.is_symlink():
                raise HTTPException(400, "Job symlinks are not allowed")
        if not (job / "job_state.json").is_file():
            raise HTTPException(404, "Job not found")
        return WorkspacePaths.create(job.parent, job.name, create_dirs=False)

    def require_editable(paths: WorkspacePaths, revision: str) -> dict:
        editor = _editor(paths)
        if not editor["editable"]:
            raise HTTPException(409, "Finish the pipeline and any pending review before editing completed cues")
        if revision != editor["revision"]:
            raise HTTPException(409, "Cue content changed; reload before saving")
        return editor

    @app.get("/api/jobs/{job_id}/editor")
    def get_editor(job_id: str) -> dict:
        return _editor(paths_for(job_id))

    @app.put("/api/jobs/{job_id}/editor")
    def save_editor(job_id: str, payload: CueEdits) -> dict:
        paths = paths_for(job_id)
        with _write_lock(paths):
            editor = require_editable(paths, payload.revision)
            by_id = {str(cue["cue_id"]): cue for cue in editor["cues"]}
            ids = [edit.cue_id for edit in payload.cues]
            if len(set(ids)) != len(ids) or not set(ids).issubset(by_id):
                raise HTTPException(400, "Unknown or duplicate cue ids")
            for edit in payload.cues:
                cue = by_id[edit.cue_id]
                errors = protected_translation_errors(cue.get("source_text", ""), edit.display_text, cue.get("protected_spans", []))
                errors += protected_translation_errors(cue.get("source_text", ""), edit.spoken_text, cue.get("protected_spans", []))
                if errors:
                    raise HTTPException(400, {"cue_id": edit.cue_id, "errors": errors})
            checksum = cue_set_checksum(_base_cues(paths))
            overrides = load_tts_interactive_overrides(paths, expected_cue_set_checksum=checksum)
            for edit in payload.cues:
                overrides[edit.cue_id] = {**edit.model_dump(), "action": "edit", "updated_at": utc_now_iso()}
            write_json_atomic(paths.artifact_path(OVERRIDES_FILENAME), {
                "schema_version": "2.0", "cue_set_checksum": checksum, "overrides": overrides,
            })
            if workflow.enabled(paths.root):
                current = workflow.payload(paths.root, "workflow.v1.json")
                current["phase"] = "script"
                write_json_atomic(paths.artifact_path("workflow.v1.json"), current)
                store = CheckpointStore.load(paths.job_state_file)
                store.mark_job(JobStatus.WAITING_REVIEW)
                store.save()
            return _editor(paths)

    @app.post("/api/jobs/{job_id}/editor/regenerate", status_code=202)
    def regenerate(job_id: str, payload: RegenerateCues, tasks: BackgroundTasks) -> dict:
        paths = paths_for(job_id)
        with _write_lock(paths):
            editor = require_editable(paths, payload.revision)
            if workflow.enabled(paths.root) and not workflow.approved(paths.root, "script"):
                raise HTTPException(409, "Approve saved script before generation")
            ids = list(dict.fromkeys(payload.cue_ids or [cue["cue_id"] for cue in editor["cues"] if cue["stale"]]))
            known = {cue["cue_id"] for cue in editor["cues"]}
            if not ids or not set(ids).issubset(known):
                raise HTTPException(400, "No changed cues or unknown cue ids")
            # Reserve before scheduling so a second HTTP request cannot queue another render.
            store = CheckpointStore.load(paths.job_state_file)
            store.mark_stage(StageName.TTS, StageStatus.PENDING)
            store.mark_job(JobStatus.RUNNING)
            store.save()
            tasks.add_task(run_regeneration, paths, ids)
        return {"job_id": job_id, "status": "queued", "cue_ids": ids}

    def run_regeneration(paths: WorkspacePaths, ids: list[str]) -> None:
        try:
            manager_factory().rerun_segments(paths.root.parent, paths.root.name, ids)
        except JobBusy:
            return
        except Exception as exc:
            store = CheckpointStore.load(paths.job_state_file)
            store.mark_job(JobStatus.FAILED, error=str(exc)[:1000])
            store.save()

    @app.api_route("/api/jobs/{job_id}/source", methods=["GET", "HEAD"])
    def source_media(job_id: str, request: Request):
        paths = paths_for(job_id)
        relative = str(read_json(paths.job_state_file).get("input_file", ""))
        if not relative.startswith("input/"):
            raise HTTPException(404, "Source video not available yet")
        source = _safe_file(paths, relative)
        return media_response(request, source)

    @app.get("/api/jobs/{job_id}/editor/audio/{cue_id}")
    def cue_audio(job_id: str, cue_id: str, request: Request):
        paths = paths_for(job_id)
        row = next((row for row in workflow.payload(paths.root, "tts_manifest.v2.json").get("segments", []) if str(row.get("cue_id") or row.get("segment_id")) == cue_id), None)
        if row is None or not row.get("audio_path"):
            raise HTTPException(404, "Cue audio not available")
        path = _safe_file(paths, str(row["audio_path"]))
        if path.suffix.lower() != ".wav":
            raise HTTPException(400, "Expected WAV audio")
        return media_response(request, path, "audio/wav")

    @app.get("/api/jobs/{job_id}/download/{kind}")
    def download(job_id: str, kind: Literal["subtitles", "audio"]):
        paths = paths_for(job_id)
        relative = {"subtitles": "artifacts/subtitles.ass", "audio": "audio/final_mix.wav"}[kind]
        published = workflow.published_file(paths.root, kind)
        path = _safe_file(paths, paths.to_relative(published) if published else relative)
        return FileResponse(path, media_type="text/plain; charset=utf-8" if kind == "subtitles" else "audio/wav", filename=path.name)

    def resume_workflow(paths):
        try:
            manager_factory().resume(paths.root.parent, paths.root.name)
        except JobBusy:
            return
        except Exception as exc:
            store = CheckpointStore.load(paths.job_state_file)
            store.mark_job(JobStatus.FAILED, error=str(exc)[:1000])
            store.save()

    from web.workflow import register_workflow_routes
    register_workflow_routes(app, paths_for, _write_lock, _editor, resume_workflow)

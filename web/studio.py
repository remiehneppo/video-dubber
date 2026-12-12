"""Cue editing and media for the existing file-backed job workspace."""
from __future__ import annotations

import mimetypes
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
import wave

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dubber.pipeline import workflow
from dubber.core.job_control import job_lock, JobBusy
from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.models import utc_now_iso
from dubber.core.paths import WorkspacePaths
from dubber.domain.profiles import protected_translation_errors
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.transcript.syllables import compute_syllable_budget, count_vietnamese_syllables
from dubber.translation.compressor import shorten_vietnamese_for_budget
from dubber.tts.interactive_review import load_tts_interactive_overrides, OVERRIDES_FILENAME
from dubber.tts.web_review import cue_set_checksum


from web.provider_settings import SpeechOptions
from dubber.domain import load_domain_profile
from dubber.tts.speech import audio_settings, resolve_speech


class SpeechDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    speakers: dict[str, str] = Field(default_factory=dict, max_length=200)
    phoneme_dict: dict[str, str] = Field(default_factory=dict, max_length=100)

    @field_validator("phoneme_dict")
    @classmethod
    def validate_terms(cls, values):
        return SpeechOptions(phoneme_dict=values).phoneme_dict

    @field_validator("speakers")
    @classmethod
    def validate_speakers(cls, values):
        for speaker, voice in values.items():
            if not speaker or not voice:
                raise ValueError("Missing speaker or voice")
            SpeechOptions(speaker=speaker, voice=voice)
        return values


class PronunciationEdits(BaseModel):
    revision: str
    cues: dict[str, dict[str, str]] = Field(min_length=1, max_length=10000)


class SpeakerAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    speaker: str = Field("", max_length=100)
    voice: str = Field("", max_length=200)


class SpeakerEdits(BaseModel):
    revision: str
    cues: dict[str, SpeakerAssignment] = Field(min_length=1, max_length=10000)


class CueEdit(BaseModel):
    speech: SpeechOptions | None = None
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1, max_length=200)
    display_text: str = Field(min_length=1, max_length=20000)
    spoken_text: str = Field(min_length=1, max_length=20000)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)


class ShortenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    cue_id: str = Field(min_length=1, max_length=200)
    text: str | None = Field(default=None, max_length=20000)
    target_syllables: int | None = Field(default=None, ge=1, le=500)


class CueEdits(BaseModel):
    defaults: SpeechDefaults | None = None
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(min_length=1, max_length=64)
    cues: list[CueEdit] = Field(max_length=10000)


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
    review = workflow.payload(paths.root, "tts_review.required.json")
    review_pending = (state.get("status") == "waiting_review"
                      and state.get("stages", {}).get("tts", {}).get("status") == "waiting_review"
                      and review.get("status") == "pending")
    review_ids = {str(cue["cue_id"]) for cue in review.get("cues", [])} if review_pending else set()
    review_required = {str(cue["cue_id"]) for cue in review.get("cues", [])
                       if cue.get("status") != "resolved"} if review_pending else set()
    review_by_id = {
        str(cue["cue_id"]): cue
        for cue in review.get("cues", [])
        if isinstance(cue, dict) and cue.get("cue_id") is not None
    } if review_pending else {}
    overrides_raw = workflow.payload(paths.root, OVERRIDES_FILENAME)
    overrides = load_tts_interactive_overrides(paths, expected_cue_set_checksum=cue_set_checksum(cues))
    tts_manifest = workflow.payload(paths.root, "tts_manifest.v2.json")
    rows = {str(row.get("cue_id") or row.get("segment_id")): row for row in tts_manifest.get("segments", [])}
    config = read_json(paths.root / "config.resolved.json") if (paths.root / "config.resolved.json").exists() else {}
    wf = workflow.editor_snapshot(
        paths.root,
        config=config,
        cues=cues,
        overrides_raw=overrides_raw,
        tts_manifest=tts_manifest,
    )
    wf_phase = wf["phase"]
    pub_data = wf["published"]
    editable = (state.get("status") == "completed"
                or (state.get("status") == "waiting_review" and wf_phase in {"script", "audio"}
                    and state.get("stages", {}).get("tts", {}).get("status") != "waiting_review")
                or (review_pending and any(str(cue["cue_id"]) not in review_ids for cue in cues)))
    settings = config.get("config_snapshot", {}).get("tts_service", {})
    cap = float(settings.get("max_speedup_ratio", 1.2))
    defaults = overrides_raw.get("defaults", {})
    project = config.get("config_snapshot", {}).get("project", {})
    domain_terms = load_domain_profile(project.get("domain", ""), project.get("domain_profile", "")).phoneme_dict
    rates = {}
    for row in rows.values():
        duration = float(row.get("tts_duration_ms") or 0)
        count = count_vietnamese_syllables(str(row.get("final_text") or ""))
        if duration <= 0 or not count or not row.get("audio_path") or row.get("final_error"):
            continue
        voice = row.get("speech", {}).get("voice") or settings.get("voice")
        total, ms = rates.get(voice, (0, 0))
        rates[voice] = (total + count, ms + duration)
    result = []
    for index, cue in enumerate(cues):
        cue_id = str(cue["cue_id"])
        override, row = overrides.get(cue_id, {}), rows.get(cue_id, {})
        display = str(override.get("display_text", cue.get("display_text") or cue.get("translated_text") or ""))
        spoken = str(override.get("spoken_text", cue.get("spoken_text") or cue.get("translated_text") or ""))
        effective_start = int(override["start_ms"]) if override.get("start_ms") is not None else int(cue["start_ms"])
        effective_end = int(override["end_ms"]) if override.get("end_ms") is not None else int(cue["end_ms"])
        effective_dur = max(1, effective_end - effective_start)
        next_start = int(cues[index + 1]["start_ms"]) if index + 1 < len(cues) else effective_end
        silence = min(int(settings.get("max_overflow_ms", 6000)), max(0, next_start - effective_end - int(settings.get("overflow_reserve_ms", 120))))
        speech = resolve_speech(cue, override, defaults, domain_terms)
        count, ms = rates.get(speech.get("voice") or settings.get("voice"), (0, 0))
        rate = max(1, min(8, count * 1000 / ms)) if ms else 3.5
        stale = (
            not row or row.get("spoken_text") != spoken
            or audio_settings(row.get("speech", {}), settings.get("voice")) != audio_settings(speech, settings.get("voice"))
            or row.get("original_start_ms", cue["start_ms"]) != effective_start
            or row.get("original_end_ms", cue["end_ms"]) != effective_end
            or not (paths.root / str(row.get("audio_path", "missing"))).is_file()
        )
        spoken_syllables = count_vietnamese_syllables(spoken)
        budget = compute_syllable_budget(
            effective_dur,
            next_start - effective_end,
            sps=rate,
            max_speedup=cap,
            max_borrow_silence_ms=int(settings.get("max_overflow_ms", 6000)),
            reserve_ms=int(settings.get("overflow_reserve_ms", 120)),
        )
        review_cue = review_by_id.get(cue_id) if cue_id in review_required else None
        review_suggestion = ""
        if review_cue:
            ft = str(review_cue.get("final_text") or "").strip()
            if ft and ft != spoken:
                review_suggestion = ft
            for att in review_cue.get("quality_attempts", []) or []:
                if isinstance(att, dict) and att.get("suggested_spoken_text"):
                    review_suggestion = str(att["suggested_spoken_text"])
        result.append({
            **cue,
            "start_ms": effective_start,
            "end_ms": effective_end,
            "duration_ms": effective_dur,
            "display_text": display,
            "spoken_text": spoken,
            "speech": speech,
            "speech_override": override.get("speech", {}),
            "editable": editable and cue_id not in review_ids,
            "needs_review": cue_id in review_required,
            "review_id": str(review.get("review_id", "")) if review_cue else None,
            "review_error_code": str(review_cue.get("error_code", "")) if review_cue else None,
            "review_final_error": str(review_cue.get("final_error", "")) if review_cue else None,
            "review_suggestion": review_suggestion or None,
            "final_text": row.get("final_text", ""), "stale": stale,
            "has_audio": bool(row.get("audio_path")),
            "tts_duration_ms": row.get("tts_duration_ms"),
            "overflow_ms": row.get("overflow_ms", 0),
            "warnings": row.get("warnings", []),
            "estimated_duration_ms": round(spoken_syllables / rate * 1000),
            "fit_warning": spoken_syllables / rate * 1000 > (effective_dur + silence) * cap,
            "spoken_syllables": spoken_syllables,
            "available_silence_ms": int(budget["available_silence_ms"]),
            "effective_window_ms": int(budget["effective_window_ms"]),
            "target_syllables": int(budget["target_syllables"]),
            "max_syllables": int(budget["max_syllables"]),
            "speech_rate_sps": round(spoken_syllables / max(0.2, effective_dur / 1000.0), 2),
        })
    script_rev = wf["script_revision"]
    pub_files = pub_data.get("files", {}) if isinstance(pub_data, dict) else {}
    return {
        "job_id": state["job_id"], "revision": script_rev, "cues": result,
        "editable": editable, "tts_review_pending": review_pending,
        "workflow": {"enabled": wf["enabled"], "phase": wf_phase,
                     "revision": wf["revision"],
                     "output_stale": wf["output_stale"]},
        "stale_count": sum(cue["stale"] for cue in result),
        "downloads": {"subtitles": bool(pub_files.get("subtitles") and workflow.published_file(paths.root, "subtitles")) or paths.artifact_path("subtitles.ass").is_file(), "audio": bool(pub_files.get("audio") and workflow.published_file(paths.root, "audio")) or (paths.audio_dir / "final_mix.wav").is_file()},
        "output_revision": pub_data.get("revision") or str(max((path.stat().st_mtime_ns for path in paths.output_dir.glob("*_vi.mp4")), default=0)),
        "tts_voice": settings.get("voice"),
        "tts_model": settings.get("model"),
        "defaults": defaults,
        "domain_terms": domain_terms,
        "provider_mode": config.get("provider_mode", "unknown"),
    }


@contextmanager
def _write_lock(paths: WorkspacePaths):
    try:
        with job_lock(paths.root):
            yield
    except JobBusy as exc:
        raise HTTPException(409, str(exc)) from exc


def register_studio_routes(app: FastAPI, workspace: Path, resolve_job, manager_factory, *, schedule_job=None) -> None:
    def _dispatch(tasks: BackgroundTasks, fn, *args, **kwargs) -> None:
        if schedule_job is not None:
            schedule_job(tasks, fn, *args, **kwargs)
        else:
            tasks.add_task(fn, *args, **kwargs)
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

    @app.get("/api/jobs/{job_id}/tts-metrics")
    def tts_metrics(job_id: str):
        paths = paths_for(job_id)
        manifest = paths.artifact_path("tts_manifest.v2.json")
        rows = read_json(manifest)["segments"] if manifest.exists() else []
        return {
            "segments": len(rows),
            "audio_ms": sum(row.get("tts_duration_ms") or 0 for row in rows),
            "retries": sum(max(0, int(row.get("synthesis_attempts", 1)) - 1) for row in rows),
            "batch_segments": sum(bool((row.get("provider_metadata") or {}).get("batch")) for row in rows),
        }

    @app.get("/api/jobs/{job_id}/editor")
    def get_editor(job_id: str) -> dict:
        return _editor(paths_for(job_id))

    @app.put("/api/jobs/{job_id}/editor")
    def save_editor(job_id: str, payload: CueEdits) -> dict:
        paths = paths_for(job_id)
        with _write_lock(paths):
            editor = require_editable(paths, payload.revision)
            if not payload.cues and payload.defaults is None:
                raise HTTPException(422, "No edits")
            defaults = editor["defaults"]
            if payload.defaults is not None:
                if editor["tts_review_pending"]:
                    raise HTTPException(409, "Finish the active review before editing defaults")
                defaults = payload.defaults.model_dump()
            by_id = {str(cue["cue_id"]): cue for cue in editor["cues"]}
            ids = [edit.cue_id for edit in payload.cues]
            if len(set(ids)) != len(ids) or not set(ids).issubset(by_id):
                raise HTTPException(400, "Unknown or duplicate cue ids")
            if any(not by_id[cue_id]["editable"] for cue_id in ids):
                raise HTTPException(409, "These cues belong to the active TTS review; edit them through the review decision")
            for edit in payload.cues:
                cue = by_id[edit.cue_id]
                errors = protected_translation_errors(cue.get("source_text", ""), edit.display_text, cue.get("protected_spans", []))
                errors += protected_translation_errors(cue.get("source_text", ""), edit.spoken_text, cue.get("protected_spans", []))
                if errors:
                    raise HTTPException(400, {"cue_id": edit.cue_id, "errors": errors})
            new_timings: list[tuple[str, int, int]] = []
            for c in editor["cues"]:
                e_match = next((e for e in payload.cues if e.cue_id == c["cue_id"]), None)
                s_val = e_match.start_ms if e_match and e_match.start_ms is not None else int(c["start_ms"])
                e_val = e_match.end_ms if e_match and e_match.end_ms is not None else int(c["end_ms"])
                new_timings.append((c["cue_id"], s_val, e_val))

            for idx, (cid, s_ms, e_ms) in enumerate(new_timings):
                if e_ms <= s_ms or s_ms < 0:
                    raise HTTPException(400, f"Invalid timing {s_ms} -> {e_ms} for cue {cid}")
                if idx > 0:
                    prev_cid, _, prev_e = new_timings[idx - 1]
                    if s_ms < prev_e:
                        raise HTTPException(400, f"Cue {cid} start_ms overlaps previous cue ({s_ms} < {prev_e})")

            checksum = cue_set_checksum(_base_cues(paths))
            overrides = load_tts_interactive_overrides(paths, expected_cue_set_checksum=checksum)
            for edit in payload.cues:
                prev_override = overrides.get(edit.cue_id, {})
                record: dict[str, object] = {
                    "cue_id": edit.cue_id,
                    "display_text": edit.display_text,
                    "spoken_text": edit.spoken_text,
                    "action": "edit",
                    "updated_at": utc_now_iso(),
                }
                speech = edit.speech.model_dump(exclude_defaults=True) if edit.speech else prev_override.get("speech")
                if speech:
                    record["speech"] = speech
                eff_s = edit.start_ms if edit.start_ms is not None else prev_override.get("start_ms")
                eff_e = edit.end_ms if edit.end_ms is not None else prev_override.get("end_ms")
                if eff_s is not None:
                    record["start_ms"] = int(eff_s)
                if eff_e is not None:
                    record["end_ms"] = int(eff_e)
                overrides[edit.cue_id] = record
            write_json_atomic(paths.artifact_path(OVERRIDES_FILENAME), {
                "schema_version": "2.0", "cue_set_checksum": checksum, "overrides": overrides, "defaults": defaults,
            })
            if workflow.enabled(paths.root) and not editor["tts_review_pending"]:
                current = workflow.payload(paths.root, "workflow.v1.json")
                current["phase"] = "script"
                write_json_atomic(paths.artifact_path("workflow.v1.json"), current)
                store = CheckpointStore.load(paths.job_state_file)
                store.mark_job(JobStatus.WAITING_REVIEW)
                store.save()
            return _editor(paths)

    @app.get("/api/jobs/{job_id}/pronunciations")
    def pronunciations(job_id: str):
        editor = _editor(paths_for(job_id))
        return {"revision": editor["revision"], "cues": {
            c["cue_id"]: c["speech"].get("phoneme_dict", {}) for c in editor["cues"]
        }}

    @app.get("/api/jobs/{job_id}/speakers")
    def speakers(job_id: str):
        editor = _editor(paths_for(job_id))
        return {"revision": editor["revision"], "cues": {
            c["cue_id"]: {k: c["speech"].get(k, "") for k in ("speaker", "voice")} for c in editor["cues"]
        }}

    def save_speech(job_id, revision, changes):
        editor = _editor(paths_for(job_id))
        if revision != editor["revision"]:
            raise HTTPException(409, "Dự án đã thay đổi.")
        rows = []
        for cue in editor["cues"]:
            key = cue["cue_id"]
            if key in changes:
                rows.append(CueEdit(cue_id=key, display_text=cue["display_text"], spoken_text=cue["spoken_text"],
                                    speech={**cue["speech_override"], **changes[key]}))
        if not rows or len(rows) != len(changes):
            raise HTTPException(400, "Unknown or empty cue selection")
        return save_editor(job_id, CueEdits(revision=revision, cues=rows))

    @app.put("/api/jobs/{job_id}/pronunciations")
    def set_pronunciations(job_id: str, payload: PronunciationEdits):
        try:
            changes = {k: {"phoneme_dict": SpeechOptions(phoneme_dict=v).phoneme_dict} for k, v in payload.cues.items()}
        except ValueError as exc:
            raise HTTPException(422, "Phiên âm không hợp lệ.") from exc
        return save_speech(job_id, payload.revision, changes)

    @app.put("/api/jobs/{job_id}/speakers")
    def set_speakers(job_id: str, payload: SpeakerEdits):
        return save_speech(job_id, payload.revision, {k: v.model_dump() for k, v in payload.cues.items()})

    @app.post("/api/jobs/{job_id}/editor/regenerate", status_code=202)
    def regenerate(job_id: str, payload: RegenerateCues, tasks: BackgroundTasks) -> dict:
        paths = paths_for(job_id)
        with _write_lock(paths):
            editor = require_editable(paths, payload.revision)
            if editor["tts_review_pending"]:
                raise HTTPException(409, "Resolve the active TTS review before regenerating audio")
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
            _dispatch(tasks, run_regeneration, paths, ids)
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

    @app.get("/api/jobs/{job_id}/editor/peaks")
    def waveform_peaks(job_id: str, buckets: int = 600) -> dict:
        import numpy as np
        paths = paths_for(job_id)
        buckets = max(100, min(2400, int(buckets)))
        cache_path = paths.artifact_path("waveform_peaks.v1.json")
        if cache_path.is_file():
            try:
                cached = read_json(cache_path)
                if len(cached.get("peaks", [])) == buckets:
                    return cached
            except Exception:
                pass

        audio_candidates = [
            paths.audio_dir / "original.wav",
            paths.tts_dir / "mix.wav",
            paths.audio_dir / "final_mix.wav",
        ]
        chosen = next((p for p in audio_candidates if p.is_file() and p.stat().st_size > 44), None)
        peaks: list[float] = []
        duration_ms = 0

        if chosen is not None:
            try:
                with wave.open(str(chosen), "rb") as wf:
                    channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    sr = wf.getframerate()
                    total_frames = wf.getnframes()
                    if sampwidth == 2 and total_frames > 0 and sr > 0:
                        duration_ms = int(total_frames * 1000 / sr)
                        chunk_frames = max(1, total_frames // buckets)
                        max_read_frames = 65_536
                        for _ in range(buckets):
                            remaining = chunk_frames
                            bucket_peak = 0.0
                            had_data = False
                            while remaining > 0:
                                raw = wf.readframes(min(max_read_frames, remaining))
                                if not raw:
                                    break
                                read_count = len(raw) // (channels * sampwidth)
                                if read_count <= 0:
                                    break
                                had_data = True
                                remaining -= read_count
                                pcm = np.frombuffer(raw, dtype="<i2")
                                if channels > 1:
                                    pcm = pcm.reshape(-1, channels).mean(axis=1)
                                peak_val = float(np.max(np.abs(pcm))) / 32768.0
                                if peak_val > bucket_peak:
                                    bucket_peak = peak_val
                            peaks.append(round(min(1.0, bucket_peak), 3) if had_data else 0.0)
            except Exception:
                peaks = []

        if not peaks:
            editor_data = _editor(paths)
            cues = editor_data.get("cues", [])
            total_duration_ms = max((int(c["end_ms"]) for c in cues), default=10000)
            duration_ms = max(1000, total_duration_ms)
            step_ms = duration_ms / buckets
            for b in range(buckets):
                t_mid = (b + 0.5) * step_ms
                in_cue = any(int(c["start_ms"]) <= t_mid <= int(c["end_ms"]) for c in cues)
                peaks.append(round(0.65 if in_cue else 0.05, 2))

        payload = {"schema_version": "1.0", "buckets": len(peaks), "duration_ms": duration_ms, "peaks": peaks}
        try:
            write_json_atomic(cache_path, payload)
        except Exception:
            pass
        return payload

    @app.post("/api/jobs/{job_id}/editor/shorten")
    def shorten_cue(job_id: str, req: ShortenRequest) -> dict:
        paths = paths_for(job_id)
        editor_data = _editor(paths)
        cue = next((c for c in editor_data["cues"] if c["cue_id"] == req.cue_id), None)
        if cue is None:
            raise HTTPException(404, "Cue not found")
        text_to_shorten = (req.text if req.text is not None else str(cue["spoken_text"])).strip()
        target_syl = req.target_syllables if req.target_syllables is not None else int(cue.get("target_syllables", 12))
        max_syl = int(cue.get("max_syllables", target_syl + 2))
        shortened = shorten_vietnamese_for_budget(
            text_to_shorten,
            max_syllables=target_syl,
            source_text=str(cue.get("source_text", "")),
            protected_spans=cue.get("protected_spans", []),
        )
        if shortened == text_to_shorten and cue.get("review_suggestion"):
            cand = str(cue["review_suggestion"]).strip()
            if cand and count_vietnamese_syllables(cand) < count_vietnamese_syllables(text_to_shorten):
                shortened = cand
        return {
            "cue_id": req.cue_id,
            "original_text": text_to_shorten,
            "shortened_text": shortened,
            "original_syllables": count_vietnamese_syllables(text_to_shorten),
            "shortened_syllables": count_vietnamese_syllables(shortened),
            "target_syllables": target_syl,
            "max_syllables": max_syl,
        }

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
    register_workflow_routes(app, paths_for, _write_lock, _editor, resume_workflow, schedule_task=_dispatch)

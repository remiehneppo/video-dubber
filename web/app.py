from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from tempfile import TemporaryDirectory
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Body, FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from web.studio import media_response, register_studio_routes
from web.video_download import (
    YOUTUBE_FILENAME_PATTERN,
    download_youtube,
    extract_youtube_video_id,
    fetch_youtube_metadata,
    fetch_youtube_title,
    normalize_youtube_url,
    read_youtube_meta_sidecar,
    read_youtube_title_sidecar,
    sanitize_video_title,
)
from web.voices import register_voices
from web.provider_settings import NAME_PATTERN, SpeechPreview, ProviderSelection, provider_catalog

from dubber.core.concurrency import ProviderConcurrency, role_concurrency_limits
from dubber.core.config import load_config
from dubber.core.models import DubberConfig
from dubber.core.job_control import JobBusy, job_lock
from dubber.core.job_index import load_or_refresh_search_index, match_job_index
from dubber.core.job_metadata import (
    generate_job_id,
    normalize_search_text,
    sanitize_job_title,
    sanitize_notes,
    sanitize_tags,
    sync_job_title_file,
)
from dubber.pipeline import workflow
from web.job_catalog import (
    build_job_metadata_fields,
    cache_youtube_metadata,
    compute_job_summary_suggestion,
    lookup_youtube_meta_cache,
    persist_job_video_title,
    resolve_job_video_name,
    resolve_youtube_metadata,
    workspace_root_for_job,
)
from web.studio import _write_lock
from dubber.core.enums import JobSourceType, JobStatus, JobTitleSource, StageName, StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.job_manager import JobManager, RunOptions
from dubber.providers.factory import build_provider_bundle, llm_for_role, validate_provider_config
from dubber.tts.web_review import (
    PersistentTTSReviewHandler,
    TTSReviewConflict,
    decide_tts_review,
    is_tts_review_recoverable,
    load_tts_review,
    recover_tts_review,
    resolve_review_audio,
)


STATIC_DIR = Path(__file__).with_name("static")
UPLOAD_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024 * 1024
logger = logging.getLogger(__name__)
_DEFAULT_DOWNLOAD_YOUTUBE = download_youtube
_DEFAULT_FETCH_YOUTUBE_TITLE = fetch_youtube_title
_DEFAULT_FETCH_YOUTUBE_METADATA = fetch_youtube_metadata
_DEFAULT_JOB_MANAGER = JobManager
_ACTIVE_WEB_CONCURRENCY = threading.local()


class WebRuntimeGovernor:
    """Process-wide execution bounds for background web jobs and provider calls."""

    def __init__(self, config_path: Path | None = None, *, inline: bool | None = None) -> None:
        try:
            config = load_config(config_path or Path("config.example.yaml"))
        except (OSError, ValueError):
            config = DubberConfig()
        self.max_parallel_jobs = max(1, int(config.runtime.max_parallel_jobs))
        self.job_slots = threading.BoundedSemaphore(self.max_parallel_jobs)
        self.concurrency = ProviderConcurrency(
            config.runtime,
            role_limits=role_concurrency_limits(config),
        )
        self._inline = bool(os.environ.get("PYTEST_CURRENT_TEST")) if inline is None else bool(inline)
        self._executor_lock = threading.Lock()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None

    def submit(self, fn, *args, **kwargs) -> concurrent.futures.Future:
        with self._executor_lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_parallel_jobs,
                    thread_name_prefix="dubber-job",
                )
            executor = self._executor
        return executor.submit(_run_governed, self, fn, *args, **kwargs)

    def schedule(self, background_tasks: BackgroundTasks, fn, *args, **kwargs) -> None:
        if self._inline:
            background_tasks.add_task(_run_governed, self, fn, *args, **kwargs)
        else:
            background_tasks.add_task(self.submit, fn, *args, **kwargs)

    def shutdown(self, *, wait: bool = False) -> None:
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait)


def _run_governed(governor: WebRuntimeGovernor, fn, *args, **kwargs) -> None:
    previous = getattr(_ACTIVE_WEB_CONCURRENCY, "value", None)
    _ACTIVE_WEB_CONCURRENCY.value = governor.concurrency
    try:
        with governor.job_slots:
            fn(*args, **kwargs)
    finally:
        _ACTIVE_WEB_CONCURRENCY.value = previous


def _cleanup_stale_uploads(workspace: Path, *, max_age_sec: int = 86_400) -> int:
    upload_dir = workspace / "_uploads"
    if not upload_dir.is_dir():
        return 0
    cutoff = time.time() - max_age_sec
    removed = 0
    for entry in upload_dir.iterdir():
        try:
            if entry.is_file() and not entry.is_symlink() and entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
                removed += 1
        except OSError:
            pass
    return removed


def _cache_youtube_title(
    workspace: Path,
    video_id: str,
    title: str | None,
    channel: str | None = None,
) -> None:
    cache_youtube_metadata(workspace, video_id, title, channel)


def _lookup_youtube_meta_cache(workspace: Path, video_id: str) -> tuple[str | None, str | None]:
    return lookup_youtube_meta_cache(workspace, video_id)


def _lookup_youtube_title_cache(workspace: Path, video_id: str) -> str | None:
    title, _ = lookup_youtube_meta_cache(workspace, video_id)
    return title


def _workspace_root_for_job(job_dir: Path) -> Path:
    return workspace_root_for_job(job_dir)


def _persist_job_video_title(
    workspace: Path,
    job_id: str,
    title: str | None,
    *,
    title_source: str | None = None,
    source_channel: str | None = None,
    source_url: str | None = None,
    youtube_id: str | None = None,
) -> None:
    persist_job_video_title(
        _job_dir(workspace, job_id),
        title,
        title_source=title_source,
        source_channel=source_channel,
        source_url=source_url,
        youtube_id=youtube_id,
    )


class TTSReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: str = Field(min_length=1, max_length=128)
    cue_id: str = Field(min_length=1, max_length=200)
    action: Literal["edit", "retry", "accept_semantic"]
    display_text: str | None = Field(default=None, max_length=20000)
    spoken_text: str | None = Field(default=None, max_length=20000)
    attempt_id: str | None = Field(default=None, max_length=128)


class SourceJobRequest(ProviderSelection):
    model_config = ConfigDict(extra="forbid")

    root_id: int = Field(ge=0)
    relative_path: str = Field(min_length=1, max_length=4096)
    provider_mode: Literal["mock", "openai_compatible"] = "mock"
    domain: str | None = Field(default=None, max_length=100)
    domain_profile: str | None = Field(default=None, max_length=200)
    glossary_review: bool = False
    title: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = Field(default=None, max_length=20)
    notes: str | None = Field(default=None, max_length=1000)


class URLJobRequest(ProviderSelection):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=4096)
    provider_mode: Literal["mock", "openai_compatible"] = "mock"
    domain: str | None = Field(default=None, max_length=100)
    domain_profile: str | None = Field(default=None, max_length=200)
    glossary_review: bool = False
    title: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = Field(default=None, max_length=20)
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return normalize_youtube_url(value)


class JobMetadataUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_title: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = Field(default=None, max_length=20)
    notes: str | None = Field(default=None, max_length=1000)


class SuggestMetadataRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    use_llm: bool = True
    apply_title: bool = False


def create_app(
    workspace_dir: str | Path = "workspace",
    trusted_dirs: Sequence[str | Path] | None = None,
    config_path: str | Path | None = None,
    *,
    auto_hydrate: bool = True,
) -> FastAPI:
    workspace = Path(workspace_dir)
    app_started_at = datetime.now(timezone.utc)
    trusted_roots = _resolve_trusted_dirs(trusted_dirs)
    selected_config_path = Path(config_path) if config_path is not None else None
    governor = WebRuntimeGovernor(selected_config_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            _cleanup_stale_uploads(workspace)
        if auto_hydrate and not os.environ.get("PYTEST_CURRENT_TEST"):
            threading.Thread(
                target=hydrate_workspace_youtube_titles,
                args=(workspace,),
                daemon=True,
            ).start()
        try:
            yield
        finally:
            governor.shutdown(wait=False)

    app = FastAPI(title="Video Dubber Studio", lifespan=lifespan)
    app.state.governor = governor

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def studio() -> FileResponse:
        index = STATIC_DIR / "index.html"
        if not index.exists():
            raise HTTPException(status_code=503, detail="Web UI assets are missing")
        return FileResponse(index, media_type="text/html")

    @app.get("/api/meta")
    def get_meta() -> dict[str, Any]:
        return {
            "provider_modes": ["mock", "openai_compatible"],
            "stages": [stage.value for stage in StageName],
            "max_upload_bytes": _max_upload_bytes(),
            "trusted_dirs": [
                {"id": index, "name": root.name or str(root)}
                for index, root in enumerate(trusted_roots)
            ],
        }

    @app.get("/api/provider-settings")
    async def get_provider_settings() -> dict:
        try:
            config = load_config(selected_config_path or Path("config.example.yaml"))
        except (OSError, ValueError) as exc:
            raise HTTPException(503, "Không đọc được cấu hình provider trên máy chủ") from exc
        return await provider_catalog(config)

    register_voices(app, lambda: load_config(selected_config_path or Path("config.example.yaml")).tts_service)

    @app.post("/api/tts/preview")
    async def preview_speech(payload: SpeechPreview):
        import httpx
        from fastapi.responses import Response
        from dataclasses import replace
        from dubber.providers.tts_openai_compatible import validate_wav, speech_catalog
        from dubber.tts.speech import inference_text

        service = load_config(selected_config_path or Path("config.example.yaml")).tts_service
        model, voice = payload.model or service.model, payload.voice or service.voice
        if payload.job_id:
            root = _job_dir(workspace, payload.job_id)
            _ensure_job_exists(root)
            snapshot = read_json(root / "config.resolved.json")["config_snapshot"]["tts_service"]
            model, voice = snapshot["model"], payload.speech.voice or snapshot["voice"]
            if snapshot.get("base_url", service.base_url) != service.base_url:
                raise HTTPException(409, "Địa chỉ TTS đã thay đổi so với dự án.")
        url = f"{service.base_url.rstrip('/')}/audio/speech"
        headers = {"Authorization": f"Bearer {service.api_key}"} if service.api_key else {}
        body = {"input": inference_text(payload.text, payload.speech.model_dump()), "model": model, "voice": voice}
        if payload.speech.phoneme_dict:
            body["phoneme_dict"] = payload.speech.phoneme_dict
        try:
            try:
                info = await speech_catalog(replace(service, model=model, voice=voice), [payload.speech.model_dump()])
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            if payload.stream:
                if not (info.get("capabilities") or {}).get("streaming") or 24000 not in info.get("sample_rates", []):
                    raise HTTPException(415, "Model không hỗ trợ PCM 24 kHz.")
                from fastapi.responses import StreamingResponse

                client = httpx.AsyncClient(timeout=60)
                try:
                    req = client.build_request("POST", url, headers=headers, json={
                        **body, "response_format": "pcm", "sample_rate": 24000, "stream": True,
                    })
                    upstream = await client.send(req, stream=True)
                    upstream.raise_for_status()
                    if upstream.headers.get("x-sample-rate") != "24000" or not upstream.headers.get("content-type", "").startswith("audio/pcm"):
                        raise HTTPException(415, "Định dạng PCM không tương thích.")
                except BaseException:
                    await client.aclose()
                    raise

                async def chunks():
                    try:
                        async for chunk in upstream.aiter_bytes():
                            yield chunk
                    finally:
                        await upstream.aclose()
                        await client.aclose()

                return StreamingResponse(chunks(), media_type="audio/pcm",
                                         headers={"Cache-Control": "no-store", "X-Sample-Rate": "24000"})

            async with httpx.AsyncClient(timeout=60) as client:
                result = await client.post(url, headers=headers, json={**body, "response_format": "wav"})
                result.raise_for_status()
                validate_wav(result.content)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            retry = exc.response.headers.get("Retry-After")
            raise HTTPException(status, "VieNeu từ chối yêu cầu nghe thử.",
                                headers={"Retry-After": retry} if retry else None) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(502, "Không tạo được bản nghe thử. Kiểm tra server và giọng đọc.") from exc
        return Response(result.content, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.get("/api/sources")
    def browse_sources(
        root_id: int = Query(0, ge=0),
        path: str = Query("", max_length=4096),
    ) -> dict[str, Any]:
        directory, root = _trusted_path(trusted_roots, root_id, path, expected="directory")
        entries: list[dict[str, Any]] = []
        try:
            children = list(directory.iterdir())
        except OSError as exc:
            raise HTTPException(status_code=403, detail="Trusted directory cannot be read") from exc
        for child in children:
            if child.name.startswith(".") or child.is_symlink():
                continue
            try:
                resolved = child.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if not _is_within(resolved, root):
                continue
            relative = resolved.relative_to(root).as_posix()
            if resolved.is_dir():
                entries.append({
                    "type": "directory",
                    "name": child.name,
                    "path": relative,
                })
            elif resolved.is_file() and resolved.suffix.lower() in UPLOAD_EXTENSIONS:
                stat = resolved.stat()
                entries.append({
                    "type": "video",
                    "name": child.name,
                    "path": relative,
                    "size": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                })
        entries.sort(key=lambda item: (item["type"] != "directory", str(item["name"]).casefold()))
        current = directory.relative_to(root).as_posix()
        return {
            "root_id": root_id,
            "root_name": root.name or str(root),
            "path": "" if current == "." else current,
            "parent": None if directory == root else directory.parent.relative_to(root).as_posix(),
            "entries": entries,
        }

    @app.post("/api/jobs/from-source", status_code=202)
    def create_job_from_source(
        payload: SourceJobRequest,
        background_tasks: BackgroundTasks,
    ) -> JSONResponse:
        input_path, _ = _trusted_path(
            trusted_roots,
            payload.root_id,
            payload.relative_path,
            expected="video",
        )
        _preflight_provider_with_selection(payload.provider_mode, selected_config_path, payload)
        user_title = sanitize_job_title(payload.title)
        tags = sanitize_tags(payload.tags)
        notes = sanitize_notes(payload.notes)
        job_id = generate_job_id(user_title or input_path.stem)
        _create_pending_job(
            workspace,
            job_id,
            input_path.name,
            video_title=user_title,
            title_source=JobTitleSource.USER.value if user_title else JobTitleSource.HOST.value,
            source_type=JobSourceType.HOST.value,
            tags=tags,
            notes=notes,
        )
        governor.schedule(
            background_tasks,
            _run_source_job,
            workspace,
            input_path,
            job_id,
            payload.provider_mode,
            payload.domain,
            payload.domain_profile,
            payload.glossary_review,
            selected_config_path,
            payload,
        )
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "queued",
                "filename": input_path.name,
                "video_name": user_title or input_path.name,
                "source": "trusted_dir",
            },
        )

    @app.post("/api/jobs/from-url", status_code=202)
    def create_job_from_url(payload: URLJobRequest, background_tasks: BackgroundTasks) -> JSONResponse:
        _preflight_provider_with_selection(payload.provider_mode, selected_config_path, payload)
        if shutil.which("yt-dlp") is None:
            raise HTTPException(503, "Chưa cài yt-dlp trên máy chủ")
        video_id = extract_youtube_video_id(payload.url)
        filename = f"youtube_{video_id}.mp4"
        user_title = sanitize_job_title(payload.title)
        tags = sanitize_tags(payload.tags)
        notes = sanitize_notes(payload.notes)
        yt_title, yt_channel = resolve_youtube_metadata(
            payload.url,
            fetch_title_fn=fetch_youtube_title,
            fetch_meta_fn=fetch_youtube_metadata,
            is_custom_fetch_title=fetch_youtube_title is not _DEFAULT_FETCH_YOUTUBE_TITLE,
            allow_default_network=(
                download_youtube is _DEFAULT_DOWNLOAD_YOUTUBE
                or fetch_youtube_metadata is not _DEFAULT_FETCH_YOUTUBE_METADATA
            ),
        )
        if yt_title or yt_channel:
            _cache_youtube_title(workspace, video_id, yt_title, yt_channel)
        effective_title = user_title or yt_title
        title_source = JobTitleSource.USER.value if user_title else (JobTitleSource.YOUTUBE.value if yt_title else None)
        job_id = generate_job_id(effective_title or f"youtube_{video_id}")
        _create_pending_job(
            workspace,
            job_id,
            filename,
            video_title=effective_title,
            title_source=title_source,
            source_type=JobSourceType.YOUTUBE.value,
            source_url=payload.url,
            source_channel=yt_channel,
            youtube_id=video_id,
            tags=tags,
            notes=notes,
        )
        governor.schedule(
            background_tasks,
            _run_url_job,
            workspace,
            payload,
            job_id,
            selected_config_path,
            _max_upload_bytes(),
            effective_title,
            title_source=title_source,
            initial_channel=yt_channel,
        )
        return JSONResponse(status_code=202, content={
            "job_id": job_id,
            "status": "queued",
            "filename": filename,
            "video_name": effective_title or filename,
            "source_channel": yt_channel,
            "source": "youtube",
        })

    @app.get("/api/jobs")
    def list_jobs(
        q: str | None = Query(None, max_length=300),
        source_type: str | None = Query(None, max_length=32),
        tag: str | None = Query(None, max_length=64),
    ) -> dict[str, list[dict[str, Any]]]:
        jobs: list[dict[str, Any]] = []
        norm_tag_filter = normalize_search_text(tag) if tag else ""
        query_text = (q or "").strip()
        if workspace.exists():
            state_paths = list(workspace.glob("*/job_state.json")) + list(workspace.glob("batch_*/jobs/*/job_state.json"))
            for state_path in sorted(state_paths):
                state = read_json(state_path)
                if state.get("status") == "running" and (state_path.parent / ".pause-requested").exists():
                    state["status"] = JobStatus.PAUSE_REQUESTED.value
                job_dir = state_path.parent
                meta = _job_metadata_fields(workspace, job_dir, state)
                if source_type and meta["source_type"] != source_type:
                    continue
                if norm_tag_filter and not any(normalize_search_text(item) == norm_tag_filter for item in meta["tags"]):
                    continue
                match_info: dict[str, Any] = {}
                if query_text:
                    index_doc = load_or_refresh_search_index(
                        job_dir,
                        video_name=meta["video_name"],
                        state=state,
                        write_disk=(job_dir / "artifacts").is_dir(),
                    )
                    matched = match_job_index(index_doc, query_text)
                    if matched is None:
                        continue
                    match_info = {
                        "match_score": matched.score,
                        "match_source": matched.match_source,
                        "match_snippet": matched.match_snippet,
                    }
                stages = state.get("stages", {})
                completed_stages = sum(
                    1 for stage in stages.values()
                    if isinstance(stage, dict) and stage.get("status") == "completed"
                ) if isinstance(stages, dict) else 0
                total_stages = len(StageName)
                jobs.append({
                    "job_id": state["job_id"],
                    **meta,
                    "status": state["status"],
                    "current_stage": state.get("current_stage"),
                    "updated_at": state["updated_at"],
                    "progress": round((completed_stages / total_stages) * 100),
                    "completed_stages": completed_stages,
                    "total_stages": total_stages,
                    "has_output": bool(workflow.published_file(job_dir, "video")) or bool(list((job_dir / "output").glob("*_vi.mp4"))),
                    "needs_review": state.get("status") == "waiting_review",
                    "review_kind": _job_review_kind(job_dir, state),
                    "interrupted_recoverable": _is_interrupted_running_job(state, app_started_at),
                    "tts_review_recoverable": (
                        state.get("status") == "failed"
                        and state.get("current_stage") == StageName.TTS.value
                        and is_tts_review_recoverable(
                            WorkspacePaths.create(job_dir.parent, job_dir.name, create_dirs=False)
                        )
                    ),
                    "batch_id": _batch_id_for_job(workspace, job_dir),
                    "last_error": state.get("last_error"),
                    **match_info,
                })
        if query_text:
            jobs.sort(key=lambda item: (int(item.get("match_score") or 0), str(item.get("updated_at") or "")), reverse=True)
        return {"jobs": jobs}

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        request: Request,
        background_tasks: BackgroundTasks,
        filename: str = Query(..., min_length=1, max_length=255),
        provider_mode: str = Query("mock", pattern="^(mock|openai_compatible)$"),
        domain: str | None = Query(None, max_length=100),
        domain_profile: str | None = Query(None, max_length=200),
        glossary_review: bool = False,
        title: str | None = Query(None, max_length=500),
        tags: str | None = Query(None, max_length=1000),
        notes: str | None = Query(None, max_length=1000),
        asr_model: str | None = Query(None, min_length=1, max_length=200, pattern=NAME_PATTERN),
        llm_model: str | None = Query(None, min_length=1, max_length=200, pattern=NAME_PATTERN),
        tts_model: str | None = Query(None, min_length=1, max_length=200, pattern=NAME_PATTERN),
        tts_voice: str | None = Query(None, min_length=1, max_length=200, pattern=NAME_PATTERN),
        stage_models: str | None = Query(None, max_length=4000),
    ) -> JSONResponse:
        safe_name = Path(filename).name
        if safe_name != filename or Path(safe_name).suffix.lower() not in UPLOAD_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported or unsafe video filename")
        content_type = request.headers.get("content-type", "")
        if content_type and not (content_type.startswith("video/") or content_type == "application/octet-stream"):
            raise HTTPException(status_code=415, detail="Expected a video or binary request body")

        parsed_stage_models: dict[str, str] | None = None
        if stage_models is not None:
            try:
                decoded = json.loads(stage_models)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid stage_models JSON") from exc
            if not isinstance(decoded, dict):
                raise HTTPException(status_code=422, detail="stage_models must be a JSON object")
            parsed_stage_models = decoded
        try:
            selection = ProviderSelection(
                asr_model=asr_model,
                llm_model=llm_model,
                tts_model=tts_model,
                tts_voice=tts_voice,
                stage_models=parsed_stage_models,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

        _preflight_provider_with_selection(provider_mode, selected_config_path, selection)
        user_title = sanitize_job_title(title)
        parsed_tags = sanitize_tags(tags)
        cleaned_notes = sanitize_notes(notes)
        effective_title = user_title or safe_name
        job_id = generate_job_id(user_title or Path(safe_name).stem)
        upload_dir = workspace / "_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        upload_path = upload_dir / f"{job_id}_{safe_name}"
        partial_path = upload_path.with_suffix(upload_path.suffix + ".part")
        received = 0
        try:
            with partial_path.open("wb") as output:
                async for chunk in request.stream():
                    received += len(chunk)
                    if received > _max_upload_bytes():
                        raise HTTPException(status_code=413, detail="Video exceeds the configured upload limit")
                    output.write(chunk)
            if received == 0:
                raise HTTPException(status_code=400, detail="Uploaded video is empty")
            partial_path.replace(upload_path)
        except Exception:
            partial_path.unlink(missing_ok=True)
            raise

        _create_pending_job(
            workspace,
            job_id,
            safe_name,
            video_title=effective_title,
            title_source=JobTitleSource.USER.value if user_title else JobTitleSource.UPLOAD.value,
            source_type=JobSourceType.UPLOAD.value,
            tags=parsed_tags,
            notes=cleaned_notes,
        )
        governor.schedule(
            background_tasks,
            _run_uploaded_job,
            workspace,
            upload_path,
            job_id,
            provider_mode,
            domain,
            domain_profile,
            glossary_review,
            selected_config_path,
            selection,
        )
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "queued",
                "filename": safe_name,
                "video_name": effective_title,
            },
        )

    @app.get("/api/batches")
    def list_batches() -> dict[str, list[dict[str, Any]]]:
        batches = []
        if workspace.exists():
            for state_path in sorted(workspace.glob("batch_*/batch_state.json")):
                state = read_json(state_path)
                batches.append({
                    "batch_id": state["batch_id"],
                    "status": state["status"],
                    "updated_at": state["updated_at"],
                    "jobs": len(state.get("jobs", [])),
                })
        return {"batches": batches}

    @app.get("/api/batches/{batch_id}")
    def get_batch(batch_id: str) -> dict[str, Any]:
        if "/" in batch_id or ".." in batch_id or not batch_id.startswith("batch_"):
            raise HTTPException(status_code=400, detail="Invalid batch id")
        state_path = workspace / batch_id / "batch_state.json"
        if not state_path.exists():
            raise HTTPException(status_code=404, detail="Batch not found")
        return read_json(state_path)

    @app.websocket("/ws/jobs/{job_id}")
    async def job_progress(websocket: WebSocket, job_id: str) -> None:
        await websocket.accept()
        try:
            await websocket.send_json(_read_job_state(workspace, job_id, app_started_at=app_started_at))
        finally:
            await websocket.close()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        return _read_job_state(workspace, job_id, app_started_at=app_started_at)

    @app.patch("/api/jobs/{job_id}/metadata")
    def update_job_metadata(job_id: str, payload: JobMetadataUpdateRequest) -> dict[str, Any]:
        job_dir = _job_dir(workspace, job_id)
        with _write_lock(_paths_for_job_dir(job_dir)):
            _ensure_job_exists(job_dir)
            store = CheckpointStore.load(job_dir / "job_state.json")
            fields_set = payload.model_fields_set
            updates: dict[str, Any] = {}
            if "video_title" in fields_set:
                cleaned_title = sanitize_job_title(payload.video_title)
                updates["video_title"] = cleaned_title
                updates["title_source"] = JobTitleSource.USER.value if cleaned_title else None
                sync_job_title_file(job_dir, cleaned_title)
            if "tags" in fields_set:
                updates["tags"] = sanitize_tags(payload.tags)
            if "notes" in fields_set:
                updates["notes"] = sanitize_notes(payload.notes)
            if updates:
                store.update_metadata(**updates)
                store.save()
                load_or_refresh_search_index(
                    job_dir,
                    write_disk=(job_dir / "artifacts").is_dir(),
                )
            return _read_job_state(workspace, job_id, app_started_at=app_started_at)

    @app.post("/api/jobs/{job_id}/suggest-metadata")
    def suggest_job_metadata(
        job_id: str,
        payload: SuggestMetadataRequest = Body(default_factory=SuggestMetadataRequest),
    ) -> dict[str, Any]:
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        has_content = any(
            (job_dir / "artifacts" / name).is_file()
            for name in (
                "transcript.v1.json",
                "dubbing_cues.v3.json",
                "dubbing_cues.v2.json",
                "translated.v3.json",
                "translated.v2.json",
                "glossary.locked.json",
                "glossary.draft.json",
            )
        )
        if not has_content:
            raise HTTPException(
                status_code=409,
                detail="Chưa có dữ liệu transcript hoặc bản dịch để gợi ý tóm tắt",
            )
        paths = _paths_for_job_dir(job_dir)
        current_title = CheckpointStore.load(job_dir / "job_state.json").state.video_title
        mode, suggestion = compute_job_summary_suggestion(
            job_dir,
            paths,
            video_title=current_title,
            use_llm=payload.use_llm,
            bundle_factory=build_provider_bundle,
            llm_for_role_fn=llm_for_role,
        )
        with _write_lock(paths):
            _ensure_job_exists(job_dir)
            store = CheckpointStore.load(job_dir / "job_state.json")
            updates: dict[str, Any] = {
                "auto_title_vi": suggestion.get("auto_title_vi"),
                "content_summary": suggestion.get("content_summary"),
                "keywords": suggestion.get("keywords") or (),
            }
            if payload.apply_title and suggestion.get("auto_title_vi"):
                updates["video_title"] = suggestion["auto_title_vi"]
                updates["title_source"] = JobTitleSource.AUTO.value
                sync_job_title_file(job_dir, str(suggestion["auto_title_vi"]))
            store.update_metadata(**updates)
            store.save()
            load_or_refresh_search_index(job_dir, write_disk=(job_dir / "artifacts").is_dir())
            return {
                "job_id": job_id,
                "mode": mode,
                "suggestion": suggestion,
                "job": _read_job_state(workspace, job_id, app_started_at=app_started_at),
            }

    @app.get("/api/jobs/{job_id}/resume-plan")
    def get_resume_plan(
        job_id: str,
        from_stage: StageName | None = None,
        no_cache: bool = False,
    ) -> dict[str, Any]:
        _ensure_job_exists(_job_dir(workspace, job_id))
        try:
            return JobManager().plan_resume(
                workspace,
                job_id,
                from_stage=from_stage,
                no_cache=no_cache,
            ).to_dict()
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/recover-interrupted")
    def recover_interrupted_job(job_id: str) -> dict[str, Any]:
        with _write_lock(_paths_for_job_dir(_job_dir(workspace, job_id))):
            job_dir = _job_dir(workspace, job_id)
            _ensure_job_exists(job_dir)
            state = read_json(job_dir / "job_state.json")
            if state.get("status") != JobStatus.RUNNING.value:
                raise HTTPException(status_code=409, detail="Job is not running")
            if not _is_interrupted_running_job(state, app_started_at):
                raise HTTPException(status_code=409, detail="Job was updated recently and may still be running")
            store = CheckpointStore.load(job_dir / "job_state.json")
            stage = next(
                (
                    candidate
                    for candidate in StageName
                    if store.state.stages[candidate].status != StageStatus.COMPLETED
                ),
                store.state.current_stage,
            )
            progress = store.state.stages[stage]
            error = (
                f"Interrupted during {stage.value} after the Web UI process stopped; "
                "resume from the existing checkpoint."
            )
            store.mark_stage(
                stage,
                StageStatus.FAILED,
                artifact=progress.artifact,
                done=progress.done,
                total=progress.total,
                error=error,
            )
            store.mark_job(JobStatus.FAILED, error=error)
            store.save()
            recovered = _read_job_state(workspace, job_id, app_started_at=app_started_at)
            return {
                "job_id": job_id,
                "status": recovered["status"],
                "current_stage": recovered["current_stage"],
                "checkpoint_preserved": True,
                "job": recovered,
            }

    @app.post("/api/jobs/{job_id}/resume", status_code=202)
    def resume_job(
        job_id: str,
        background_tasks: BackgroundTasks,
        from_stage: StageName | None = None,
        no_cache: bool = False,
    ) -> JSONResponse:
        job_dir = _job_dir(workspace, job_id)
        with _write_lock(_paths_for_job_dir(job_dir)):
            state = _read_job_state(workspace, job_id)
            if state.get("status") in {"running", "pending", "pause_requested"}:
                raise HTTPException(status_code=409, detail="Job is already running")
            phase = workflow.phase(job_dir)
            if state.get("status") == "waiting_review" and phase and not workflow.approved(job_dir, phase):
                raise HTTPException(409, "Approve the active workflow review first")
            store = CheckpointStore.load(job_dir / "job_state.json")
            store.mark_job(JobStatus.RUNNING)
            store.save()
            governor.schedule(background_tasks, _resume_job, workspace, job_id, from_stage, no_cache)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "queued",
                "from_stage": from_stage.value if from_stage else None,
                "no_cache": no_cache,
            },
        )

    @app.get("/api/jobs/{job_id}/qa")
    def get_job_qa(job_id: str) -> dict[str, Any]:
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        published = workflow.published_file(job_dir, "qa")
        qa_files = [published] if published else sorted((job_dir / "output").glob("*.qa.json"))
        if not qa_files:
            raise HTTPException(status_code=404, detail="QA report not found")
        return read_json(qa_files[0])

    @app.api_route("/api/jobs/{job_id}/output", methods=["GET", "HEAD"])
    def get_job_output(job_id: str, request: Request):
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        published = workflow.published_file(job_dir, "video")
        output_files = [published] if published else sorted((job_dir / "output").glob("*_vi.mp4"))
        if not output_files:
            raise HTTPException(status_code=404, detail="Output video not found")
        return media_response(request, output_files[0], "video/mp4")

    @app.get("/api/jobs/{job_id}/review")
    def get_job_review(job_id: str) -> dict[str, Any]:
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        artifacts_dir = job_dir / "artifacts"
        required_path = artifacts_dir / "review.required.json"
        locked_path = artifacts_dir / "review.locked.json"
        if not required_path.exists() and not locked_path.exists():
            raise HTTPException(status_code=404, detail="Review artifact not found")
        raw_required = read_json(required_path) if required_path.exists() else None
        required, advisories = _partition_translation_review(raw_required)
        locked = read_json(locked_path) if locked_path.exists() else None
        has_required_cues = isinstance(required, dict) and bool(required.get("cues"))
        locked_covers_required = has_required_cues and _review_lock_covers_required(required, locked)
        status = (
            "locked" if locked_covers_required
            else "required" if has_required_cues
            else "advisory" if advisories
            else "locked"
        )
        return {
            "job_id": job_id,
            "status": status,
            "required": required,
            "locked": locked,
            "locked_covers_required": locked_covers_required,
            "advisories": advisories,
        }

    @app.get("/api/jobs/{job_id}/glossary-review")
    def get_glossary_review(job_id: str) -> dict[str, Any]:
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        artifacts_dir = job_dir / "artifacts"
        draft_path = artifacts_dir / "glossary.draft.json"
        locked_path = artifacts_dir / "glossary.locked.json"
        if not draft_path.exists() and not locked_path.exists():
            raise HTTPException(status_code=404, detail="Glossary review artifact not found")
        draft = read_json(draft_path) if draft_path.exists() else None
        locked = read_json(locked_path) if locked_path.exists() else None
        return {
            "job_id": job_id,
            "status": "locked" if locked is not None else "draft",
            "draft": draft,
            "locked": locked,
        }

    @app.put("/api/jobs/{job_id}/glossary-review")
    def lock_glossary_review(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with _write_lock(_paths_for_job_dir(_job_dir(workspace, job_id))):
            job_dir = _job_dir(workspace, job_id)
            _ensure_job_exists(job_dir)
            draft_path = job_dir / "artifacts" / "glossary.draft.json"
            if not draft_path.exists():
                raise HTTPException(status_code=404, detail="Glossary draft not found")
            draft = read_json(draft_path)
            if not isinstance(draft, dict):
                raise HTTPException(status_code=409, detail="Glossary draft is invalid")
            locked = _glossary_locked_payload(payload, draft=draft)
            locked_path = job_dir / "artifacts" / "glossary.locked.json"
            write_json_atomic(locked_path, locked)
            return {"job_id": job_id, "status": "locked", "locked": locked}

    @app.put("/api/jobs/{job_id}/review")
    def lock_job_review(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with _write_lock(_paths_for_job_dir(_job_dir(workspace, job_id))):
            job_dir = _job_dir(workspace, job_id)
            _ensure_job_exists(job_dir)
            required_path = job_dir / "artifacts" / "review.required.json"
            required = read_json(required_path) if required_path.exists() else {}
            locked = _review_locked_payload(payload, required=required if isinstance(required, dict) else {})
            locked_path = job_dir / "artifacts" / "review.locked.json"
            write_json_atomic(locked_path, locked)
            return {
                "job_id": job_id,
                "status": "locked",
                "locked": locked,
            }

    @app.get("/api/jobs/{job_id}/tts-review")
    def get_tts_review(job_id: str) -> dict[str, object]:
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        try:
            return load_tts_review(_paths_for_job_dir(job_dir))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/tts-review/decisions")
    def decide_tts_review_api(
        job_id: str,
        payload: TTSReviewDecisionRequest,
        background_tasks: BackgroundTasks,
    ) -> JSONResponse:
        with _write_lock(_paths_for_job_dir(_job_dir(workspace, job_id))):
            job_dir = _job_dir(workspace, job_id)
            _ensure_job_exists(job_dir)
            try:
                artifact, should_resume, newly_decided = decide_tts_review(
                    _paths_for_job_dir(job_dir),
                    review_id=payload.review_id,
                    cue_id=payload.cue_id,
                    action=payload.action,
                    display_text=payload.display_text,
                    spoken_text=payload.spoken_text,
                    attempt_id=payload.attempt_id,
                )
            except TTSReviewConflict as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if should_resume and newly_decided:
                governor.schedule(background_tasks, _resume_job, workspace, job_id, None, False)
            return JSONResponse(
                status_code=202 if should_resume and newly_decided else 200,
                content={
                    "job_id": job_id,
                    "review_id": artifact["review_id"],
                    "review_status": artifact["status"],
                    "resume_queued": bool(should_resume and newly_decided),
                    "idempotent": not newly_decided,
                    "review": artifact,
                },
            )

    @app.get("/api/jobs/{job_id}/tts-review/audio/{cue_id}/{attempt_id}")
    def get_tts_review_audio(job_id: str, cue_id: str, attempt_id: str) -> FileResponse:
        job_dir = _job_dir(workspace, job_id)
        _ensure_job_exists(job_dir)
        try:
            audio_path = resolve_review_audio(_paths_for_job_dir(job_dir), cue_id, attempt_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(audio_path, media_type="audio/wav", filename=audio_path.name)

    @app.post("/api/jobs/{job_id}/tts-review/recover")
    def recover_tts_review_api(job_id: str) -> dict[str, object]:
        with _write_lock(_paths_for_job_dir(_job_dir(workspace, job_id))):
            job_dir = _job_dir(workspace, job_id)
            _ensure_job_exists(job_dir)
            paths = _paths_for_job_dir(job_dir)
            try:
                artifact = recover_tts_review(paths)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            store = CheckpointStore.load(paths.job_state_file)
            progress = store.state.stages[StageName.TTS]
            store.mark_stage(
                StageName.TTS,
                StageStatus.WAITING_REVIEW,
                done=progress.done,
                total=progress.total,
            )
            store.mark_job(JobStatus.WAITING_REVIEW)
            store.save()
            return {"job_id": job_id, "review": artifact, "provider_calls": 0}

    register_studio_routes(
        app,
        workspace,
        _job_dir,
        lambda: _web_job_manager(governor.concurrency),
        schedule_job=governor.schedule,
    )
    return app


def _web_job_manager(concurrency: ProviderConcurrency | None = None) -> JobManager:
    effective_concurrency = (
        concurrency if concurrency is not None else getattr(_ACTIVE_WEB_CONCURRENCY, "value", None)
    )
    if JobManager is _DEFAULT_JOB_MANAGER:
        manager = JobManager(concurrency=effective_concurrency)
    else:
        manager = JobManager()
        if effective_concurrency is not None and getattr(manager, "concurrency", None) is None:
            try:
                manager.concurrency = effective_concurrency
            except AttributeError:
                pass
    manager.tts_review_handler = PersistentTTSReviewHandler()
    return manager


def _run_url_job(
    workspace: Path,
    payload: URLJobRequest,
    job_id: str,
    config_path: Path | None,
    max_bytes: int,
    initial_title: str | None = None,
    *,
    title_source: str | None = None,
    initial_channel: str | None = None,
) -> None:
    video_id = extract_youtube_video_id(payload.url)
    filename = f"youtube_{video_id}.mp4"
    resolved_title = sanitize_video_title(initial_title)
    resolved_channel = sanitize_video_title(initial_channel)
    effective_title_source = title_source
    tags = sanitize_tags(payload.tags)
    notes = sanitize_notes(payload.notes)
    try:
        download_dir = workspace / "_downloads"
        download_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f"{job_id}_", dir=download_dir) as temporary:
            with job_lock(workspace / job_id):
                input_path = download_youtube(payload.url, Path(temporary), max_bytes)
            meta_sidecar = read_youtube_meta_sidecar(input_path)
            sidecar_title = read_youtube_title_sidecar(input_path) or (meta_sidecar or {}).get("title")
            sidecar_channel = (meta_sidecar or {}).get("channel")
            if sidecar_channel:
                resolved_channel = sanitize_video_title(sidecar_channel)

            job_dir = workspace / job_id
            state_file = job_dir / "job_state.json"
            if state_file.is_file():
                try:
                    latest_state = read_json(state_file)
                    if isinstance(latest_state, dict) and latest_state.get("title_source") == JobTitleSource.USER.value:
                        effective_title_source = JobTitleSource.USER.value
                        resolved_title = sanitize_video_title(latest_state.get("video_title")) or resolved_title
                except (OSError, ValueError) as exc:
                    logger.debug("failed reading latest job_state during url download %s: %s", job_id, exc)

            if effective_title_source != JobTitleSource.USER.value:
                if sidecar_title:
                    resolved_title = sanitize_video_title(sidecar_title)
                    effective_title_source = JobTitleSource.YOUTUBE.value
                elif not resolved_title:
                    fetched_title, fetched_channel = resolve_youtube_metadata(
                        payload.url,
                        fetch_title_fn=fetch_youtube_title,
                        fetch_meta_fn=fetch_youtube_metadata,
                        is_custom_fetch_title=fetch_youtube_title is not _DEFAULT_FETCH_YOUTUBE_TITLE,
                        allow_default_network=(
                            download_youtube is _DEFAULT_DOWNLOAD_YOUTUBE
                            or fetch_youtube_metadata is not _DEFAULT_FETCH_YOUTUBE_METADATA
                        ),
                    )
                    resolved_title = fetched_title
                    resolved_channel = resolved_channel or fetched_channel
                    if resolved_title:
                        effective_title_source = JobTitleSource.YOUTUBE.value
            if resolved_title or resolved_channel:
                _persist_job_video_title(
                    workspace,
                    job_id,
                    resolved_title if effective_title_source != JobTitleSource.USER.value else None,
                    title_source=effective_title_source,
                    source_channel=resolved_channel,
                    source_url=payload.url,
                    youtube_id=video_id,
                )
                _cache_youtube_title(
                    workspace,
                    video_id,
                    sidecar_title or (resolved_title if effective_title_source != JobTitleSource.USER.value else None),
                    resolved_channel,
                )
            _run_source_job(
                workspace,
                input_path,
                job_id,
                payload.provider_mode,
                payload.domain,
                payload.domain_profile,
                payload.glossary_review,
                config_path,
                payload,
                video_title=None if effective_title_source == JobTitleSource.USER.value else resolved_title,
                title_source=effective_title_source,
                source_type=JobSourceType.YOUTUBE.value,
                source_url=payload.url,
                source_channel=resolved_channel,
                youtube_id=video_id,
                tags=tags,
                notes=notes,
            )
    except JobBusy:
        return
    except Exception as exc:
        _mark_job_failed(workspace, job_id, filename, exc)


def _run_source_job(
    workspace: Path,
    input_path: Path,
    job_id: str,
    provider_mode: str,
    domain: str | None,
    domain_profile: str | None,
    glossary_review: bool,
    config_path: Path | None,
    selection: ProviderSelection | None = None,
    *,
    video_title: str | None = None,
    title_source: str | None = None,
    source_type: str | None = None,
    source_url: str | None = None,
    source_channel: str | None = None,
    youtube_id: str | None = None,
    tags: tuple[str, ...] = (),
    notes: str | None = None,
) -> None:
    try:
        title = sanitize_video_title(video_title)
        _web_job_manager().run(RunOptions(
            input_path=input_path,
            workspace_dir=workspace,
            config_path=config_path,
            domain=domain or None,
            domain_profile=domain_profile or None,
            provider_mode=provider_mode,
            glossary_review=glossary_review,
            job_id=job_id,
            review_workflow=True,
            asr_model=selection.asr_model if selection else None,
            llm_model=selection.llm_model if selection else None,
            tts_model=selection.tts_model if selection else None,
            tts_voice=selection.tts_voice if selection else None,
            stage_model_overrides=selection.stage_model_overrides() if selection else (),
            video_title=title,
            title_source=title_source,
            source_type=source_type,
            source_url=source_url,
            source_channel=sanitize_video_title(source_channel),
            youtube_id=youtube_id,
            tags=tags,
            notes=sanitize_notes(notes),
        ))
    except JobBusy:
        return
    except Exception as exc:
        _mark_job_failed(workspace, job_id, input_path.name, exc)


def _run_uploaded_job(
    workspace: Path,
    upload_path: Path,
    job_id: str,
    provider_mode: str,
    domain: str | None,
    domain_profile: str | None,
    glossary_review: bool,
    config_path: Path | None,
    selection: ProviderSelection | None = None,
) -> None:
    try:
        _run_source_job(workspace, upload_path, job_id, provider_mode, domain,
                        domain_profile, glossary_review, config_path, selection)
    finally:
        upload_path.unlink(missing_ok=True)


def _preflight_provider(provider_mode: str, config_path: Path | None) -> None:
    if provider_mode != "openai_compatible":
        return
    try:
        validate_provider_config(load_config(config_path or Path("config.example.yaml")))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_DEFAULT_PREFLIGHT_PROVIDER = _preflight_provider


def _preflight_provider_with_selection(
    provider_mode: str,
    config_path: Path | None,
    selection: ProviderSelection | None = None,
) -> None:
    if _preflight_provider is not _DEFAULT_PREFLIGHT_PROVIDER:
        _preflight_provider(provider_mode, config_path)
        return
    if provider_mode != "openai_compatible":
        return
    try:
        config = load_config(config_path or Path("config.example.yaml"))
        if selection is not None:
            config = replace(
                config,
                asr_service=replace(config.asr_service, model=selection.asr_model or config.asr_service.model),
                llm_service=replace(config.llm_service, model=selection.llm_model or config.llm_service.model),
                tts_service=replace(
                    config.tts_service,
                    model=selection.tts_model or config.tts_service.model,
                    voice=selection.tts_voice or config.tts_service.voice,
                ),
            )
            for role, model_name in selection.stage_model_overrides():
                config = config.with_stage_model_override(role, model=model_name)
        validate_provider_config(config)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _create_pending_job(
    workspace: Path,
    job_id: str,
    input_name: str,
    *,
    video_title: str | None = None,
    title_source: str | None = None,
    source_type: str | None = None,
    source_url: str | None = None,
    source_channel: str | None = None,
    youtube_id: str | None = None,
    tags: tuple[str, ...] = (),
    notes: str | None = None,
) -> None:
    paths = WorkspacePaths.create(workspace, job_id)
    title = sanitize_video_title(video_title)
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id=job_id,
        input_file=Path(input_name),
        video_title=title,
        title_source=title_source,
        source_type=source_type,
        source_url=source_url,
        source_channel=sanitize_video_title(source_channel),
        youtube_id=youtube_id,
        tags=tags,
        notes=notes,
    )
    store.mark_job(JobStatus.PENDING)
    store.save()
    if title:
        try:
            (paths.root / "video_title.txt").write_text(title, encoding="utf-8")
        except Exception:
            pass


def _mark_job_failed(workspace: Path, job_id: str, input_name: str, exc: Exception) -> None:
    paths = WorkspacePaths.create(workspace, job_id)
    store = (
        CheckpointStore.load(paths.job_state_file)
        if paths.job_state_file.exists()
        else CheckpointStore.create(paths.job_state_file, job_id=job_id, input_file=Path(input_name))
    )
    error = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:1000]
    store.mark_job(JobStatus.FAILED, error=error)
    store.save()


def _resume_job(workspace: Path, job_id: str, from_stage: StageName | None, no_cache: bool) -> None:
    try:
        _web_job_manager().resume(
            workspace, job_id, from_stage=from_stage, no_cache=no_cache
        )
    except JobBusy:
        return
    except Exception as exc:
        state_path = workspace / job_id / "job_state.json"
        input_name = "input/video.mp4"
        if state_path.exists():
            state = read_json(state_path)
            input_name = str(state.get("input_file") or input_name)
        _mark_job_failed(workspace, job_id, Path(input_name).name, exc)
        logger.exception("background resume failed for job %s", job_id)


def _resolve_trusted_dirs(trusted_dirs: Sequence[str | Path] | None) -> tuple[Path, ...]:
    configured: Sequence[str | Path]
    if trusted_dirs is None:
        configured = tuple(
            item for item in os.environ.get("VIDEO_DUBBER_TRUSTED_DIRS", "").split(os.pathsep)
            if item
        )
    else:
        configured = trusted_dirs
    roots: list[Path] = []
    for configured_dir in configured:
        try:
            root = Path(configured_dir).expanduser().resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Trusted directory does not exist: {configured_dir}") from exc
        if not root.is_dir():
            raise ValueError(f"Trusted directory is not a directory: {configured_dir}")
        if root not in roots:
            roots.append(root)
    return tuple(roots)


def _trusted_path(
    trusted_roots: tuple[Path, ...],
    root_id: int,
    relative_path: str,
    *,
    expected: Literal["directory", "video"],
) -> tuple[Path, Path]:
    if isinstance(root_id, bool) or root_id < 0 or root_id >= len(trusted_roots):
        raise HTTPException(status_code=404, detail="Trusted directory not found")
    if "\x00" in relative_path:
        raise HTTPException(status_code=400, detail="Invalid source path")
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise HTTPException(status_code=400, detail="Source path must stay inside the trusted directory")
    root = trusted_roots[root_id]
    try:
        resolved = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=404, detail="Source path not found") from exc
    if not _is_within(resolved, root):
        raise HTTPException(status_code=400, detail="Source path escapes the trusted directory")
    if expected == "directory" and not resolved.is_dir():
        raise HTTPException(status_code=400, detail="Source path is not a directory")
    if expected == "video":
        if not resolved.is_file() or resolved.suffix.lower() not in UPLOAD_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Source path is not a supported video")
        candidate = root / relative
        if candidate.is_symlink():
            raise HTTPException(status_code=400, detail="Video symlinks are not allowed")
    return resolved, root


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _is_interrupted_running_job(state: dict[str, Any], app_started_at: datetime) -> bool:
    if state.get("status") != JobStatus.RUNNING.value:
        return False
    updated_at = str(state.get("updated_at") or "").strip()
    if not updated_at:
        return False
    try:
        updated = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    return updated.astimezone(timezone.utc) < app_started_at


def _max_upload_bytes() -> int:
    raw = os.environ.get("VIDEO_DUBBER_MAX_UPLOAD_BYTES")
    if raw is None:
        return DEFAULT_MAX_UPLOAD_BYTES
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_UPLOAD_BYTES
    return value if value > 0 else DEFAULT_MAX_UPLOAD_BYTES


def _batch_id_for_job(workspace: Path, job_dir: Path) -> str | None:
    try:
        relative = job_dir.relative_to(workspace)
    except ValueError:
        return None
    if len(relative.parts) >= 3 and relative.parts[0].startswith("batch_") and relative.parts[1] == "jobs":
        return relative.parts[0]
    return None


def _paths_for_job_dir(job_dir: Path) -> WorkspacePaths:
    return WorkspacePaths.create(job_dir.parent, job_dir.name, create_dirs=False)


def _job_review_kind(job_dir: Path, state: dict[str, Any]) -> str | None:
    if state.get("status") == "waiting_review" and workflow.phase(job_dir) in {"source", "script", "audio"}:
        current = workflow.phase(job_dir)
        if current == "source" or (current == "script" and state.get("stages", {}).get("translation", {}).get("status") == "completed" and state.get("stages", {}).get("tts", {}).get("status") != "waiting_review") or (current == "audio" and state.get("stages", {}).get("tts", {}).get("status") == "completed"):
            return current
    tts_path = job_dir / "artifacts" / "tts_review.required.json"
    if tts_path.exists():
        try:
            if read_json(tts_path).get("status") == "pending":
                return "tts"
        except (OSError, ValueError):
            pass
    if state.get("status") == "waiting_review":
        glossary_draft = job_dir / "artifacts" / "glossary.draft.json"
        if state.get("current_stage") == StageName.GLOSSARY.value and glossary_draft.exists():
            return "glossary"
        return "translation"
    return None


def hydrate_workspace_youtube_titles(workspace: Path) -> int:
    if not workspace.exists():
        return 0
    hydrated = 0
    state_paths = list(workspace.glob("*/job_state.json")) + list(workspace.glob("batch_*/jobs/*/job_state.json"))
    for state_path in sorted(state_paths):
        job_dir = state_path.parent
        try:
            state = read_json(state_path)
        except (OSError, ValueError) as exc:
            logger.debug("skipping unreadable job_state %s: %s", state_path, exc)
            continue
        if not isinstance(state, dict):
            continue
        existing_title = sanitize_video_title(state.get("video_title"))
        existing_channel = sanitize_video_title(state.get("source_channel"))
        is_user_title = state.get("title_source") == JobTitleSource.USER.value
        input_file = str(state.get("input_file") or "").strip()
        filename = Path(input_file).name if input_file else ""
        match = YOUTUBE_FILENAME_PATTERN.match(filename)
        video_id = str(state.get("youtube_id") or "").strip() or (match.group(1) if match else "")
        if not video_id:
            continue
        if existing_title and existing_channel:
            continue
        cached_title, cached_channel = _lookup_youtube_meta_cache(workspace, video_id)
        yt_title = cached_title if not existing_title else None
        yt_channel = existing_channel or cached_channel
        need_title = (not existing_title and not yt_title)
        need_channel = (not yt_channel and fetch_youtube_title is _DEFAULT_FETCH_YOUTUBE_TITLE)
        if need_title or need_channel:
            yt_url = f"https://www.youtube.com/watch?v={video_id}"
            fetched_title, fetched_channel = resolve_youtube_metadata(
                yt_url,
                fetch_title_fn=fetch_youtube_title,
                fetch_meta_fn=fetch_youtube_metadata,
                is_custom_fetch_title=fetch_youtube_title is not _DEFAULT_FETCH_YOUTUBE_TITLE,
                allow_default_network=True,
            )
            yt_title = yt_title or fetched_title
            yt_channel = yt_channel or fetched_channel
        if not yt_title and not yt_channel:
            continue
        _cache_youtube_title(workspace, video_id, yt_title, yt_channel)
        if yt_title and not existing_title:
            sync_job_title_file(job_dir, yt_title)
        if state.get("status") not in {"running", "pending", "pause_requested"}:
            try:
                with _write_lock(_paths_for_job_dir(job_dir)):
                    store = CheckpointStore.load(state_path)
                    updates: dict[str, Any] = {}
                    if yt_title and not store.state.video_title and not is_user_title:
                        updates["video_title"] = yt_title
                        updates["title_source"] = JobTitleSource.YOUTUBE.value
                    if yt_channel and not store.state.source_channel:
                        updates["source_channel"] = yt_channel
                    if not store.state.source_type:
                        updates["source_type"] = JobSourceType.YOUTUBE.value
                    if not store.state.youtube_id:
                        updates["youtube_id"] = video_id
                    if not store.state.source_url:
                        updates["source_url"] = f"https://www.youtube.com/watch?v={video_id}"
                    if updates:
                        store.update_metadata(**updates)
                        store.save()
                        load_or_refresh_search_index(job_dir, write_disk=(job_dir / "artifacts").is_dir())
            except (JobBusy, OSError, ValueError) as exc:
                logger.debug("hydration metadata save skipped for %s: %s", job_dir.name, exc)
        hydrated += 1
    return hydrated


def _job_dir(workspace: Path, job_id: str) -> Path:
    if "/" in job_id or ".." in job_id or any(char in job_id for char in "*?[]"):
        raise HTTPException(status_code=400, detail="Invalid job id")
    direct = workspace / job_id
    if (direct / "job_state.json").exists():
        return direct
    matches = sorted(workspace.glob(f"batch_*/jobs/{job_id}"))
    if matches:
        return matches[0]
    return direct


def _ensure_job_exists(job_dir: Path) -> None:
    if not (job_dir / "job_state.json").exists():
        raise HTTPException(status_code=404, detail="Job not found")


def _job_metadata_fields(workspace: Path, job_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    return build_job_metadata_fields(job_dir, state)


def _read_job_state(
    workspace: Path,
    job_id: str,
    *,
    app_started_at: datetime | None = None,
) -> dict[str, Any]:
    job_dir = _job_dir(workspace, job_id)
    _ensure_job_exists(job_dir)
    state = read_json(job_dir / "job_state.json")
    state.update(_job_metadata_fields(workspace, job_dir, state))
    state["interrupted_recoverable"] = (
        _is_interrupted_running_job(state, app_started_at)
        if app_started_at is not None
        else False
    )
    state["has_output"] = bool(workflow.published_file(job_dir, "video")) or bool(list((job_dir / "output").glob("*_vi.mp4")))
    state["review_kind"] = _job_review_kind(job_dir, state)
    if state.get("status") == "running" and (job_dir / ".pause-requested").exists():
        state["status"] = JobStatus.PAUSE_REQUESTED.value
    return state


def _video_name(job_dir: Path, state: dict[str, Any]) -> str | None:
    return resolve_job_video_name(job_dir, state)




def _partition_translation_review(required: Any) -> tuple[Any, list[dict[str, Any]]]:
    if not isinstance(required, dict):
        return required, []
    raw_cues = required.get("cues")
    if not isinstance(raw_cues, list):
        return required, []
    actionable: list[dict[str, Any]] = []
    advisories: list[dict[str, Any]] = []
    for raw_cue in raw_cues:
        if not isinstance(raw_cue, dict):
            actionable.append(raw_cue)
            continue
        trigger_ids = [str(item) for item in raw_cue.get("review_trigger_ids", [])]
        blocking_ids = [item for item in trigger_ids if item != "risk:tts_timing_density_high"]
        if trigger_ids and not blocking_ids:
            advisories.append(dict(raw_cue))
            continue
        cue = dict(raw_cue)
        cue["review_trigger_ids"] = blocking_ids
        actionable.append(cue)
    return {**required, "cues": actionable}, advisories

def _review_lock_covers_required(required: Any, locked: Any) -> bool:
    if not isinstance(locked, dict):
        return False
    if not isinstance(required, dict):
        return True
    required_checksum = str(required.get("cue_set_checksum") or "")
    locked_checksum = str(locked.get("cue_set_checksum") or "")
    if required_checksum and locked_checksum and required_checksum != locked_checksum:
        return False
    required_profile = str(required.get("domain_profile") or "")
    locked_profile = str(locked.get("domain_profile") or "")
    if required_profile and locked_profile and required_profile != locked_profile:
        return False
    required_cues = required.get("cues")
    locked_cues = locked.get("cues")
    if not isinstance(required_cues, list) or not isinstance(locked_cues, list):
        return False
    locked_by_id = {
        str(cue.get("cue_id") or ""): cue
        for cue in locked_cues
        if isinstance(cue, dict) and str(cue.get("cue_id") or "")
    }
    for required_cue in required_cues:
        if not isinstance(required_cue, dict):
            return False
        cue_id = str(required_cue.get("cue_id") or "")
        locked_cue = locked_by_id.get(cue_id)
        if not cue_id or locked_cue is None:
            return False
        required_triggers = {
            str(trigger_id)
            for trigger_id in required_cue.get("review_trigger_ids", [])
            if str(trigger_id).strip()
        }
        approved_triggers = {
            str(trigger_id)
            for trigger_id in locked_cue.get("review_trigger_ids", [])
            if str(trigger_id).strip()
        }
        if not required_triggers.issubset(approved_triggers):
            return False
    return True

def _review_locked_payload(payload: dict[str, Any], *, required: dict[str, Any]) -> dict[str, Any]:
    cues = payload.get("cues")
    if not isinstance(cues, list) or not cues:
        raise HTTPException(status_code=400, detail="Review lock must include a non-empty cues array")
    required_cues = required.get("cues", [])
    required_by_id = {
        str(cue.get("cue_id", "")): cue
        for cue in required_cues
        if isinstance(cue, dict) and str(cue.get("cue_id", ""))
    } if isinstance(required_cues, list) else {}
    locked_cues: list[dict[str, Any]] = []
    for index, cue in enumerate(cues):
        if not isinstance(cue, dict):
            raise HTTPException(status_code=400, detail=f"Review cue at index {index} must be an object")
        cue_id = str(cue.get("cue_id", "")).strip()
        if not cue_id:
            raise HTTPException(status_code=400, detail=f"Review cue at index {index} is missing cue_id")
        overrides = cue.get("review_overrides", cue)
        if not isinstance(overrides, dict):
            raise HTTPException(status_code=400, detail=f"Review cue {cue_id} overrides must be an object")
        allowed_overrides: dict[str, Any] = {}
        for field in ("source_text_normalized", "display_text", "spoken_text"):
            if field in overrides:
                allowed_overrides[field] = str(overrides[field])
        required_cue = required_by_id.get(cue_id, {})
        required_overrides = required_cue.get("review_overrides", required_cue)
        if not isinstance(required_overrides, dict):
            required_overrides = {}
        for field in ("start_ms", "end_ms"):
            if field in overrides:
                value = overrides[field]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise HTTPException(status_code=400, detail=f"Review cue {cue_id} {field} must be a non-negative integer")
                if value != required_overrides.get(field):
                    allowed_overrides[field] = value
        if "protected_spans" in overrides:
            if not isinstance(overrides["protected_spans"], list):
                raise HTTPException(status_code=400, detail=f"Review cue {cue_id} protected_spans must be an array")
            allowed_overrides["protected_spans"] = overrides["protected_spans"]
        if not allowed_overrides:
            raise HTTPException(status_code=400, detail=f"Review cue {cue_id} has no supported overrides")
        locked_cue = {
            "cue_id": cue_id,
            "review_overrides": allowed_overrides,
        }
        review_trigger_ids = required_cue.get("review_trigger_ids", [])
        if isinstance(review_trigger_ids, list):
            locked_cue["review_trigger_ids"] = [
                str(trigger_id) for trigger_id in review_trigger_ids if str(trigger_id).strip()
            ]
        locked_cues.append(locked_cue)
    locked: dict[str, Any] = {
        "schema_version": str(payload.get("schema_version") or "1.0"),
        "status": "locked",
        "cues": locked_cues,
    }
    for field in ("domain_profile", "review_scope", "cue_set_checksum"):
        if field in required and required[field] is not None:
            locked[field] = required[field]
    return locked


def _glossary_locked_payload(payload: dict[str, Any], *, draft: dict[str, Any]) -> dict[str, Any]:
    terms = payload.get("terms")
    if not isinstance(terms, list):
        raise HTTPException(status_code=400, detail="Glossary lock must include a terms array")
    draft_terms = draft.get("terms")
    if not isinstance(draft_terms, list):
        raise HTTPException(status_code=409, detail="Glossary draft terms are invalid")
    if len(terms) != len(draft_terms):
        raise HTTPException(status_code=409, detail="Glossary terms no longer match the draft")

    locked_terms: list[dict[str, Any]] = []
    for index, (draft_term, submitted) in enumerate(zip(draft_terms, terms, strict=True)):
        if not isinstance(draft_term, dict):
            raise HTTPException(status_code=409, detail=f"Glossary draft term at index {index} is invalid")
        if not isinstance(submitted, dict):
            raise HTTPException(status_code=400, detail=f"Glossary term at index {index} must be an object")
        term_id = str(draft_term.get("term_id", "")).strip()
        submitted_term_id = str(submitted.get("term_id", "")).strip()
        if not term_id or submitted_term_id != term_id:
            raise HTTPException(status_code=409, detail=f"Glossary term at index {index} no longer matches the draft")
        if bool(draft_term.get("protected", False)):
            locked_term = dict(draft_term)
        else:
            original = str(submitted.get("original", "")).strip()
            vietnamese = str(submitted.get("vietnamese", "")).strip()
            category = str(submitted.get("category", "term")).strip() or "term"
            notes = str(submitted.get("notes", "")).strip()
            if not original or not vietnamese:
                raise HTTPException(status_code=400, detail=f"Glossary term {term_id} requires original and vietnamese text")
            confidence = submitted.get("confidence", draft_term.get("confidence", 1.0))
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise HTTPException(status_code=400, detail=f"Glossary term {term_id} confidence must be a number")
            if not 0 <= float(confidence) <= 1:
                raise HTTPException(status_code=400, detail=f"Glossary term {term_id} confidence must be between 0 and 1")
            locked_term = {
                **draft_term,
                "original": original,
                "vietnamese": vietnamese,
                "category": category,
                "confidence": float(confidence),
                "notes": notes,
            }
        locked_term["locked"] = True
        locked_terms.append(locked_term)

    locked: dict[str, Any] = {
        "schema_version": str(draft.get("schema_version") or "1.0"),
        "status": "locked",
        "terms": locked_terms,
    }
    for field in ("domain", "domain_profile", "review_reason"):
        if field in draft:
            locked[field] = draft[field]
    return locked


app = create_app(os.environ.get("VIDEO_DUBBER_WORKSPACE", "workspace"))

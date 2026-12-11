"""Job catalog, YouTube metadata cache/hydration, search, and summary helpers."""
from __future__ import annotations

from collections import OrderedDict
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dubber.core.enums import JobSourceType, JobTitleSource
from dubber.core.io import read_json, write_json_atomic
from dubber.core.job_control import JobBusy, job_lock
from dubber.core.job_index import load_job_heuristic_summary
from dubber.core.job_metadata import (
    sanitize_job_title,
    sanitize_notes,
    sanitize_tags,
    sync_job_title_file,
)
from dubber.llm.request_executor import LLMRequestExecutor
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.job_manager import JobManager
from dubber.pipeline.job_summary import generate_heuristic_summary, generate_llm_job_summary
from dubber.providers.factory import build_provider_bundle, llm_for_role
from web.video_download import YOUTUBE_FILENAME_PATTERN, YouTubeMetadata

logger = logging.getLogger(__name__)
UPLOAD_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_YOUTUBE_CACHE_LOCK = threading.Lock()
_MAX_YT_CACHE_WORKSPACES = 16
_YOUTUBE_META_FILE_CACHE: OrderedDict[str, tuple[int, int, dict[str, Any]]] = OrderedDict()


def youtube_title_cache_file(workspace: Path) -> Path:
    return workspace / ".youtube_titles.json"


def _read_youtube_cache_locked(cache_file: Path) -> dict[str, Any]:
    if not cache_file.is_file():
        return {}
    st = cache_file.stat()
    key = str(cache_file)
    cached = _YOUTUBE_META_FILE_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        _YOUTUBE_META_FILE_CACHE.move_to_end(key)
        return cached[2]
    loaded = read_json(cache_file)
    data = loaded if isinstance(loaded, dict) else {}
    while len(_YOUTUBE_META_FILE_CACHE) >= _MAX_YT_CACHE_WORKSPACES:
        _YOUTUBE_META_FILE_CACHE.popitem(last=False)
    _YOUTUBE_META_FILE_CACHE[key] = (st.st_mtime_ns, st.st_size, data)
    return data


def cache_youtube_metadata(
    workspace: Path,
    video_id: str,
    title: str | None,
    channel: str | None = None,
) -> None:
    sanitized_title = sanitize_job_title(title)
    sanitized_channel = sanitize_job_title(channel)
    if (not sanitized_title and not sanitized_channel) or not video_id:
        return
    cache_file = youtube_title_cache_file(workspace)
    with _YOUTUBE_CACHE_LOCK:
        try:
            current = dict(_read_youtube_cache_locked(cache_file))
            existing = current.get(video_id)
            if isinstance(existing, dict):
                merged_title = sanitized_title or sanitize_job_title(existing.get("title"))
                merged_channel = sanitized_channel or sanitize_job_title(existing.get("channel"))
            else:
                merged_title = sanitized_title or sanitize_job_title(existing)
                merged_channel = sanitized_channel
            if merged_channel:
                entry: Any = {"title": merged_title, "channel": merged_channel}
            else:
                entry = merged_title
            if entry and current.get(video_id) != entry:
                current[video_id] = entry
                write_json_atomic(cache_file, current)
                _YOUTUBE_META_FILE_CACHE.pop(str(cache_file), None)
        except (OSError, ValueError) as exc:
            logger.debug("failed updating youtube cache %s: %s", cache_file, exc)


def lookup_youtube_meta_cache(workspace: Path, video_id: str) -> tuple[str | None, str | None]:
    if not video_id:
        return None, None
    cache_file = youtube_title_cache_file(workspace)
    with _YOUTUBE_CACHE_LOCK:
        try:
            current = _read_youtube_cache_locked(cache_file)
            if isinstance(current, dict):
                entry = current.get(video_id)
                if isinstance(entry, dict):
                    return sanitize_job_title(entry.get("title")), sanitize_job_title(entry.get("channel"))
                return sanitize_job_title(entry), None
        except (OSError, ValueError) as exc:
            logger.debug("failed reading youtube cache %s: %s", cache_file, exc)
    return None, None


def workspace_root_for_job(job_dir: Path) -> Path:
    if job_dir.parent.name == "jobs" and job_dir.parent.parent.name.startswith("batch_"):
        return job_dir.parent.parent.parent
    return job_dir.parent


def resolve_youtube_metadata(
    url: str,
    *,
    fetch_title_fn: Callable[[str], str | None],
    fetch_meta_fn: Callable[[str], YouTubeMetadata],
    is_custom_fetch_title: bool,
    allow_default_network: bool,
) -> tuple[str | None, str | None]:
    """Fetch YouTube title & channel while respecting monkeypatched web_app hooks."""
    if is_custom_fetch_title:
        return sanitize_job_title(fetch_title_fn(url)), None
    if allow_default_network:
        yt_meta = fetch_meta_fn(url)
        return sanitize_job_title(yt_meta.title), sanitize_job_title(yt_meta.channel)
    return None, None


def persist_job_video_title(
    job_dir: Path,
    title: str | None,
    *,
    title_source: str | None = None,
    source_channel: str | None = None,
    source_url: str | None = None,
    youtube_id: str | None = None,
) -> None:
    sanitized = sanitize_job_title(title)
    cleaned_channel = sanitize_job_title(source_channel)
    state_file = job_dir / "job_state.json"
    try:
        with job_lock(job_dir):
            is_user_locked = False
            if state_file.is_file():
                store = CheckpointStore.load(state_file)
                is_user_locked = store.state.title_source == JobTitleSource.USER.value
                kwargs: dict[str, Any] = {}
                if sanitized and not is_user_locked:
                    kwargs["video_title"] = sanitized
                    if title_source:
                        kwargs["title_source"] = title_source
                if cleaned_channel:
                    kwargs["source_channel"] = cleaned_channel
                if source_url:
                    kwargs["source_url"] = source_url
                if youtube_id:
                    kwargs["youtube_id"] = youtube_id
                if kwargs:
                    store.update_metadata(**kwargs)
                    store.save()
            if sanitized and not is_user_locked:
                sync_job_title_file(job_dir, sanitized)
    except JobBusy:
        logger.debug("job %s busy while persisting video title", job_dir.name)
    except (OSError, ValueError) as exc:
        logger.debug("failed persisting metadata for %s: %s", job_dir, exc)


def resolve_job_video_name(job_dir: Path, state: dict[str, Any]) -> str | None:
    video_title = sanitize_job_title(state.get("video_title"))
    if video_title:
        return video_title

    for candidate in (job_dir / "video_title.txt", job_dir / "input" / "video_title.txt"):
        if candidate.is_file() and not candidate.is_symlink():
            try:
                title = sanitize_job_title(candidate.read_text(encoding="utf-8"))
                if title:
                    return title
            except OSError as exc:
                logger.debug("failed reading %s: %s", candidate, exc)

    metadata_path = job_dir / "input" / "input_metadata.v1.json"
    if metadata_path.is_file() and not metadata_path.is_symlink():
        try:
            meta = read_json(metadata_path)
            if isinstance(meta, dict):
                title = sanitize_job_title(meta.get("video_title"))
                if title:
                    return title
        except (OSError, ValueError) as exc:
            logger.debug("failed reading %s: %s", metadata_path, exc)

    input_file = str(state.get("input_file") or "").strip()
    filename = Path(input_file).name if input_file else ""
    if not filename:
        input_dir = job_dir / "input"
        if input_dir.exists():
            candidates = sorted(
                path for path in input_dir.iterdir()
                if path.is_file() and path.suffix.lower() in UPLOAD_EXTENSIONS
            )
            if candidates:
                filename = candidates[0].name

    if filename:
        match = YOUTUBE_FILENAME_PATTERN.match(filename)
        if match:
            video_id = match.group(1)
            cached, _ = lookup_youtube_meta_cache(workspace_root_for_job(job_dir), video_id)
            if cached:
                return cached
        return filename

    return None


def _safe_read_dict(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        loaded = read_json(path)
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError) as exc:
        logger.debug("failed reading %s: %s", path, exc)
        return {}


def build_job_metadata_fields(job_dir: Path, state: dict[str, Any]) -> dict[str, Any]:
    input_file = str(state.get("input_file") or "").strip()
    filename = Path(input_file).name if input_file else ""
    yt_match = YOUTUBE_FILENAME_PATTERN.match(filename) if filename else None
    youtube_id = str(state.get("youtube_id") or "").strip() or (yt_match.group(1) if yt_match else None)

    input_meta = _safe_read_dict(job_dir / "input" / "input_metadata.v1.json")
    resolved_cfg = _safe_read_dict(job_dir / "config.resolved.json")

    source_type = str(state.get("source_type") or input_meta.get("source_type") or "").strip() or (
        JobSourceType.YOUTUBE.value if youtube_id else None
    )
    cached_channel = lookup_youtube_meta_cache(workspace_root_for_job(job_dir), youtube_id)[1] if youtube_id else None
    source_channel = (
        sanitize_job_title(state.get("source_channel"))
        or sanitize_job_title(input_meta.get("source_channel"))
        or cached_channel
    )
    source_url = (
        str(state.get("source_url") or input_meta.get("source_url") or "").strip()
        or (f"https://www.youtube.com/watch?v={youtube_id}" if youtube_id else None)
    )
    tags = list(sanitize_tags(state.get("tags")))
    raw_keywords = state.get("keywords")
    keywords = [str(k).strip() for k in raw_keywords if str(k).strip()] if isinstance(raw_keywords, list) else []
    video_name = resolve_job_video_name(job_dir, state)
    content_summary = sanitize_notes(state.get("content_summary"))

    if (not content_summary or not keywords) and (job_dir / "artifacts").is_dir():
        heuristic_summary, heuristic_kw = load_job_heuristic_summary(job_dir)
        if not content_summary:
            content_summary = sanitize_notes(heuristic_summary)
        if not keywords:
            keywords = [str(k).strip() for k in heuristic_kw if str(k).strip()]

    return {
        "video_name": video_name,
        "title_source": str(state.get("title_source") or "").strip() or None,
        "source_type": source_type,
        "source_channel": source_channel,
        "source_url": source_url,
        "youtube_id": youtube_id,
        "domain": str(resolved_cfg.get("domain") or "").strip() or None,
        "domain_profile": str(resolved_cfg.get("domain_profile") or "").strip() or None,
        "tags": tags,
        "notes": sanitize_notes(state.get("notes")),
        "auto_title_vi": sanitize_job_title(state.get("auto_title_vi")),
        "content_summary": content_summary,
        "keywords": keywords,
    }


def compute_job_summary_suggestion(
    job_dir: Path,
    paths: Any,
    *,
    video_title: str | None,
    use_llm: bool,
    bundle_factory: Callable[..., Any] = build_provider_bundle,
    llm_for_role_fn: Callable[[object, str], Any] = llm_for_role,
) -> tuple[str, dict[str, Any]]:
    """Compute LLM or heuristic job summary outside any write lock."""
    resolved = _safe_read_dict(job_dir / "config.resolved.json")
    provider_mode = str(resolved.get("provider_mode") or "mock")
    domain = str(resolved.get("domain") or "generic")
    if use_llm and provider_mode == "openai_compatible":
        bundle = None
        try:
            config = JobManager().load_resolved_config(paths)
            bundle = bundle_factory(config)
            executor = LLMRequestExecutor(
                llm_for_role_fn(bundle, "glossary"),
                config.llm_optimization,
                artifacts_dir=paths.artifacts_dir,
                raw_dir=paths.raw_dir,
                provider_resolver=lambda flow: llm_for_role_fn(bundle, flow),
                stage_model_resolver=config.resolve_stage_model,
            )
            suggestion = generate_llm_job_summary(
                job_dir,
                executor,
                domain=domain,
                video_title=video_title,
            )
            return "llm", suggestion
        except Exception as exc:
            logger.warning("LLM job summary fallback to heuristic for %s: %s", job_dir.name, exc)
        finally:
            if bundle is not None:
                close_fn = getattr(bundle, "close", None)
                if callable(close_fn):
                    close_fn()

    return "heuristic", generate_heuristic_summary(job_dir)

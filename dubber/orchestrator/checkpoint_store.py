from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.job_metadata import (
    JobMetadata,
    sanitize_job_title,
    sanitize_keywords,
    sanitize_notes,
    sanitize_source_type,
    sanitize_tags,
    sanitize_title_source,
)
from dubber.core.models import JobState, StageProgress, utc_now_iso

_UNSET: Any = object()


class CheckpointStore:
    def __init__(self, state_path: Path, state: JobState) -> None:
        self.state_path = state_path
        self.state = state

    @classmethod
    def create(
        cls,
        state_path: Path,
        *,
        job_id: str,
        input_file: Path,
        video_title: str | None = None,
        metadata: JobMetadata | None = None,
        title_source: str | None = None,
        source_type: str | None = None,
        source_url: str | None = None,
        source_channel: str | None = None,
        youtube_id: str | None = None,
        auto_title_vi: str | None = None,
        content_summary: str | None = None,
        keywords: Iterable[object] | None = None,
        tags: Iterable[object] | str | None = None,
        notes: str | None = None,
    ) -> CheckpointStore:
        clean_meta = metadata or JobMetadata.clean(
            video_title=video_title,
            title_source=title_source,
            source_type=source_type,
            source_url=source_url,
            source_channel=source_channel,
            youtube_id=youtube_id,
            auto_title_vi=auto_title_vi,
            content_summary=content_summary,
            keywords=keywords,
            tags=tags,
            notes=notes,
        )
        return cls(
            state_path=state_path,
            state=JobState.create(
                job_id=job_id,
                input_file=input_file,
                metadata=clean_meta,
            ),
        )

    @classmethod
    def load(cls, state_path: Path) -> CheckpointStore:
        return cls(state_path=state_path, state=JobState.from_dict(read_json(state_path)))

    def mark_stage(
        self,
        stage: StageName,
        status: StageStatus,
        *,
        artifact: str | None = None,
        done: int | None = None,
        total: int | None = None,
        error: str | None = None,
    ) -> None:
        stages = dict(self.state.stages)
        stages[stage] = StageProgress(status=status, artifact=artifact, done=done, total=total, error=error)
        self.state = replace(
            self.state,
            current_stage=stage,
            stages=stages,
            last_error=error,
            updated_at=utc_now_iso(),
        )

    def mark_job(self, status: JobStatus, *, error: str | None = None) -> None:
        self.state = replace(
            self.state,
            status=status,
            last_error=error,
            updated_at=utc_now_iso(),
        )

    def set_video_title(self, video_title: str | None) -> None:
        self.state = replace(
            self.state,
            video_title=sanitize_job_title(video_title),
            updated_at=utc_now_iso(),
        )

    def update_metadata(
        self,
        *,
        video_title: object = _UNSET,
        title_source: object = _UNSET,
        source_type: object = _UNSET,
        source_url: object = _UNSET,
        source_channel: object = _UNSET,
        youtube_id: object = _UNSET,
        auto_title_vi: object = _UNSET,
        content_summary: object = _UNSET,
        keywords: object = _UNSET,
        tags: object = _UNSET,
        notes: object = _UNSET,
    ) -> None:
        updates: dict[str, Any] = {"updated_at": utc_now_iso()}
        if video_title is not _UNSET:
            updates["video_title"] = sanitize_job_title(video_title)
        if title_source is not _UNSET:
            updates["title_source"] = sanitize_title_source(title_source)
        if source_type is not _UNSET:
            updates["source_type"] = sanitize_source_type(source_type)
        if source_url is not _UNSET:
            updates["source_url"] = str(source_url).strip() or None if source_url else None
        if source_channel is not _UNSET:
            updates["source_channel"] = sanitize_job_title(source_channel)
        if youtube_id is not _UNSET:
            updates["youtube_id"] = str(youtube_id).strip() or None if youtube_id else None
        if auto_title_vi is not _UNSET:
            updates["auto_title_vi"] = sanitize_job_title(auto_title_vi)
        if content_summary is not _UNSET:
            updates["content_summary"] = sanitize_notes(content_summary)
        if keywords is not _UNSET:
            updates["keywords"] = sanitize_keywords(keywords)  # type: ignore[arg-type]
        if tags is not _UNSET:
            updates["tags"] = sanitize_tags(tags)  # type: ignore[arg-type]
        if notes is not _UNSET:
            updates["notes"] = sanitize_notes(notes)
        self.state = replace(self.state, **updates)

    def reset_from(self, stage: StageName) -> None:
        reset = False
        stages = dict(self.state.stages)
        for candidate in StageName:
            if candidate == stage:
                reset = True
            if reset:
                stages[candidate] = StageProgress()
        self.state = replace(
            self.state,
            status=JobStatus.RUNNING,
            current_stage=stage,
            stages=stages,
            last_error=None,
            updated_at=utc_now_iso(),
        )

    def save(self) -> None:
        write_json_atomic(self.state_path, self.state.to_dict())

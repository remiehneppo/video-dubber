from __future__ import annotations

from pathlib import Path

import pytest

from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.models import DubberConfig
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline import job_manager
from dubber.pipeline.job_manager import JobManager
from dubber.pipeline.stage_context import StageContext
from dubber.tts.web_review import TTSReviewPending


class FakeFFmpeg:
    def duration_ms(self, path: Path) -> int:
        return 1000


def test_job_manager_maps_tts_review_signal_to_waiting_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_waiting_tts")
    input_path = paths.input_dir / "video.mp4"
    input_path.write_bytes(b"video")
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_waiting_tts",
        input_file=Path("input/video.mp4"),
    )
    manifest = ArtifactManifest.create("job_waiting_tts", paths.manifest_file)
    store.mark_stage(StageName.TTS, StageStatus.RUNNING, done=2, total=3)
    store.save()
    manifest.save()
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=FakeFFmpeg(),  # type: ignore[arg-type]
        provider_mode="mock",
        provider_bundle=None,
        config=DubberConfig(),
    )

    def pending(*args, **kwargs):
        raise TTSReviewPending("review_1", 1)

    monkeypatch.setattr(job_manager, "run_tts", pending)
    manager = JobManager(ffmpeg=FakeFFmpeg())  # type: ignore[arg-type]

    summary = manager._execute(
        ctx,
        start_stage=StageName.TTS,
        glossary_review=False,
    )

    saved = CheckpointStore.load(paths.job_state_file).state
    assert summary.status == JobStatus.WAITING_REVIEW.value
    assert saved.status == JobStatus.WAITING_REVIEW
    assert saved.stages[StageName.TTS].status == StageStatus.WAITING_REVIEW
    assert saved.stages[StageName.TTS].done == 2
    assert saved.stages[StageName.TTS].total == 3
    assert saved.last_error is None

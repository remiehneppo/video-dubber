from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from dubber.core.concurrency import ProviderConcurrency
from dubber.core.io import write_json_atomic
from dubber.core.models import DubberConfig, RuntimeConfig
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline import stages
from dubber.pipeline.stage_context import StageContext
from dubber.providers.factory import ProviderBundle
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.web_review import PersistentTTSReviewHandler, TTSReviewPending, load_tts_review
from dubber.tts.web_review import cue_set_checksum, decide_tts_review
from dubber.tts.interactive_review import save_tts_interactive_override, load_tts_interactive_overrides


class FakeFFmpeg:
    def duration_ms(self, audio_path: Path) -> int:
        return 900


@pytest.mark.parametrize("with_override", [False, True])
def test_run_tts_collects_every_manual_failure_before_persisting_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_override: bool,
) -> None:
    cues = [
        {
            "cue_id": f"cue_{index}",
            "start_ms": index * 1000,
            "end_ms": (index + 1) * 1000,
            "duration_ms": 1000,
            "source_text": f"source {index}",
            "display_text": f"display {index}",
            "spoken_text": f"spoken {index}",
            "parent_segment_ids": [f"seg_{index}"],
        }
        for index in range(3)
    ]
    paths = WorkspacePaths.create(tmp_path, "job_multi_tts_review")
    store = CheckpointStore.create(
        paths.job_state_file,
        job_id="job_multi_tts_review",
        input_file=Path("input/video.mp4"),
    )
    manifest = ArtifactManifest.create("job_multi_tts_review", paths.manifest_file)
    store.save()
    manifest.save()
    write_json_atomic(paths.artifact_path("dubbing_cues.v2.json"), {"schema_version": "2.0", "cues": cues})
    if with_override:
        save_tts_interactive_override(paths, cue_id="cue_0", action="edit", display_text="Edited display", spoken_text="Edited speech", cue_set_checksum=cue_set_checksum(cues))
    write_json_atomic(
        paths.artifact_path("speech_timeline.v1.json"),
        {"schema_version": "1.0", "speech_intervals": [], "silence_intervals": []},
    )
    config = replace(
        DubberConfig(),
        runtime=RuntimeConfig(asr_concurrency=2, llm_concurrency=2, tts_concurrency=2),
    )
    ctx = StageContext(
        paths=paths,
        store=store,
        manifest=manifest,
        ffmpeg=FakeFFmpeg(),  # type: ignore[arg-type]
        provider_mode="openai_compatible",
        provider_bundle=ProviderBundle(asr=None, llm=None, tts=None),  # type: ignore[arg-type]
        concurrency=ProviderConcurrency(config.runtime),
        config=config,
    )
    provider_calls: list[str] = []

    async def fail_manual(**kwargs):
        cue_id = str(kwargs["segment"]["segment_id"])
        provider_calls.append(cue_id)
        attempt = paths.tts_dir / f"{cue_id}.attempt.wav"
        synthesize_tone_wav(attempt, 500)
        quality_path = paths.raw_dir / "tts" / f"{cue_id}.quality.json"
        quality_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            quality_path,
            {
                "cue_id": cue_id,
                "final_error": f"{cue_id}: tts_semantic_quality_failed",
                "quality_attempts": [{
                    "audio_path": paths.to_relative(attempt),
                    "duration_ms": 500,
                    "ok": True,
                    "semantic_ok": False,
                    "asr_transcript": "wrong",
                }],
            },
        )
        raise ValueError(f"{cue_id}: tts_semantic_quality_failed")

    monkeypatch.setattr(stages, "produce_provider_tts_segment", fail_manual)

    with pytest.raises(TTSReviewPending):
        stages.run_tts(ctx, 3000, tts_review_handler=PersistentTTSReviewHandler())

    assert sorted(provider_calls) == ["cue_0", "cue_1", "cue_2"]
    if with_override:
        review = load_tts_review(paths)
        decide_tts_review(paths, review_id=str(review["review_id"]), cue_id="cue_0", action="edit", display_text="Reviewed display", spoken_text="Reviewed speech")
        assert load_tts_interactive_overrides(paths, expected_cue_set_checksum=cue_set_checksum(cues))["cue_0"]["spoken_text"] == "Reviewed speech"
    review = load_tts_review(paths)
    assert [cue["cue_id"] for cue in review["cues"]] == ["cue_0", "cue_1", "cue_2"]
    assert review["status"] == "pending"

    provider_calls.clear()
    with pytest.raises(TTSReviewPending):
        stages.run_tts(ctx, 3000, tts_review_handler=PersistentTTSReviewHandler())
    assert sorted(provider_calls) == ["cue_0", "cue_1", "cue_2"]

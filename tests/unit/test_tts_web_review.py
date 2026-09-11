from __future__ import annotations

import json
from pathlib import Path

import pytest

from dubber.core.enums import StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
from dubber.tts import segment_producer
from dubber.tts.interactive_review import TTSReviewRequest, load_tts_interactive_overrides
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.web_review import (
    TTSReviewConflict,
    cue_set_checksum,
    decide_tts_review,
    persist_tts_review,
    recover_tts_review,
    resolve_review_audio,
)


def _cue(cue_id: str, start_ms: int) -> dict[str, object]:
    return {
        "cue_id": cue_id,
        "start_ms": start_ms,
        "end_ms": start_ms + 1000,
        "source_text": f"source {cue_id}",
        "display_text": f"display {cue_id}",
        "spoken_text": f"spoken {cue_id}",
    }


def _request(
    paths: WorkspacePaths,
    cue: dict[str, object],
    cues: list[dict[str, object]],
    *,
    semantic: bool = True,
) -> TTSReviewRequest:
    cue_id = str(cue["cue_id"])
    audio = paths.tts_dir / f"{cue_id}.attempt.wav"
    synthesize_tone_wav(audio, 500)
    error = "tts_semantic_quality_failed" if semantic else "tts_rephrase_empty"
    return TTSReviewRequest(
        paths=paths,
        cue=cue,
        all_cues=cues,
        failed_row={
            "final_text": str(cue["spoken_text"]),
            "final_error": f"{cue_id}: {error}",
            "quality_attempts": [
                {"attempt": 1, "audio_path": paths.to_relative(audio), "ok": False, "duration_ms": 900},
                {
                    "attempt": 1,
                    "audio_path": paths.to_relative(audio),
                    "ok": True,
                    "duration_ms": 500,
                    "asr_transcript": "heard text",
                    "cer": 0.4,
                    "token_recall": 0.5,
                    "semantic_ok": False,
                },
            ],
        },
    )


def _paths_with_checkpoint(tmp_path: Path, cues: list[dict[str, object]]) -> WorkspacePaths:
    paths = WorkspacePaths.create(tmp_path, "job_review")
    checkpoint = SegmentCheckpointStore.create(
        paths.artifact_path("tts_segments.v1.json"),
        stage="tts",
        segment_ids=[str(cue["cue_id"]) for cue in cues],
    )
    for cue in cues:
        checkpoint.mark(str(cue["cue_id"]), StageStatus.FAILED, error="manual review")
    checkpoint.save()
    return paths


def test_persistent_review_deduplicates_attempts_and_resolves_queue(tmp_path: Path) -> None:
    cues = [_cue("cue_1", 0), _cue("cue_2", 1000)]
    paths = _paths_with_checkpoint(tmp_path, cues)
    artifact = persist_tts_review([
        _request(paths, cues[0], cues, semantic=False),
        _request(paths, cues[1], cues),
    ])

    assert artifact["status"] == "pending"
    assert artifact["cue_set_checksum"] == cue_set_checksum(cues)
    assert len(artifact["cues"][0]["attempts"]) == 1
    assert artifact["cues"][0]["final_text"] == "spoken cue_1"
    assert len(artifact["cues"][0]["quality_attempts"]) == 2
    assert artifact["cues"][0]["allowed_actions"] == ["edit", "retry"]
    assert artifact["cues"][1]["allowed_actions"] == ["edit", "retry", "accept_semantic"]

    artifact, should_resume, newly_decided = decide_tts_review(
        paths,
        review_id=str(artifact["review_id"]),
        cue_id="cue_1",
        action="edit",
        display_text="fixed display",
        spoken_text="fixed spoken",
    )
    assert should_resume is False
    assert newly_decided is True
    assert SegmentCheckpointStore.load(paths.artifact_path("tts_segments.v1.json")).segments["cue_1"].status == StageStatus.PENDING

    same, should_resume, newly_decided = decide_tts_review(
        paths,
        review_id=str(artifact["review_id"]),
        cue_id="cue_1",
        action="edit",
        display_text="fixed display",
        spoken_text="fixed spoken",
    )
    assert same["review_id"] == artifact["review_id"]
    assert should_resume is False
    assert newly_decided is False
    with pytest.raises(TTSReviewConflict, match="different decision"):
        decide_tts_review(
            paths,
            review_id=str(artifact["review_id"]),
            cue_id="cue_1",
            action="retry",
        )

    attempt_id = str(artifact["cues"][1]["attempts"][0]["attempt_id"])
    artifact, should_resume, newly_decided = decide_tts_review(
        paths,
        review_id=str(artifact["review_id"]),
        cue_id="cue_2",
        action="accept_semantic",
        attempt_id=attempt_id,
    )
    assert should_resume is True
    assert newly_decided is True
    assert artifact["status"] == "resolved"
    overrides = load_tts_interactive_overrides(paths, expected_cue_set_checksum=cue_set_checksum(cues))
    assert overrides["cue_1"]["spoken_text"] == "fixed spoken"
    assert overrides["cue_2"]["accepted_attempt"]["attempt_id"] == attempt_id
    assert overrides["cue_2"]["accepted_attempt"]["final_text"] == "spoken cue_2"
    assert len(overrides["cue_2"]["accepted_attempt"]["quality_attempts"]) == 2


def test_review_rejects_stale_invalid_semantic_and_unreferenced_audio(tmp_path: Path) -> None:
    cues = [_cue("cue_1", 0)]
    paths = _paths_with_checkpoint(tmp_path, cues)
    artifact = persist_tts_review([_request(paths, cues[0], cues)])

    with pytest.raises(TTSReviewConflict, match="stale"):
        decide_tts_review(paths, review_id="old", cue_id="cue_1", action="retry")
    with pytest.raises(ValueError, match="selected valid"):
        decide_tts_review(
            paths,
            review_id=str(artifact["review_id"]),
            cue_id="cue_1",
            action="accept_semantic",
            attempt_id="missing",
        )
    with pytest.raises(FileNotFoundError):
        resolve_review_audio(paths, "cue_1", "missing")


def test_recovery_builds_review_from_existing_artifacts_without_provider(tmp_path: Path) -> None:
    cues = [_cue("cue_legacy", 0)]
    paths = _paths_with_checkpoint(tmp_path, cues)
    request = _request(paths, cues[0], cues)
    write_json_atomic(paths.artifact_path("dubbing_cues.v3.json"), {"schema_version": "3.0", "cues": cues})
    write_json_atomic(
        paths.artifact_path("tts_manifest.v2.json"),
        {"schema_version": "2.0", "cue_set_checksum": cue_set_checksum(cues), "segments": []},
    )
    quality_path = paths.raw_dir / "tts" / "cue_legacy.quality.json"
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(quality_path, request.failed_row)

    artifact = recover_tts_review(paths)

    assert artifact["status"] == "pending"
    assert [cue["cue_id"] for cue in artifact["cues"]] == ["cue_legacy"]
    assert resolve_review_audio(
        paths,
        "cue_legacy",
        str(artifact["cues"][0]["attempts"][0]["attempt_id"]),
    ).is_file()
    assert json.loads(paths.artifact_path("tts_segments.v1.json").read_text())["done"] == 0



def test_accept_semantic_recovers_legacy_web_metadata(tmp_path: Path, monkeypatch) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_legacy_semantic")
    audio_path = paths.tts_dir / "cue_legacy.attempt_005.wav"
    synthesize_tone_wav(audio_path, 500)
    quality_attempt = {
        "attempt": 5,
        "audio_path": paths.to_relative(audio_path),
        "duration_ms": 500,
        "ok": True,
        "semantic_ok": False,
        "asr_transcript": "legacy transcript",
        "cer": 0.2,
        "token_recall": 0.8,
    }
    quality_path = paths.raw_dir / "tts" / "cue_legacy.quality.json"
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(quality_path, {
        "cue_id": "cue_legacy",
        "final_text": "quality final text",
        "quality_attempts": [quality_attempt],
    })
    captured: dict[str, object] = {}

    def fake_align(**kwargs):
        captured.update(kwargs)
        return {
            "segment_id": "cue_legacy",
            "audio_path": paths.to_relative(paths.tts_dir / "cue_legacy.wav"),
            "provider_metadata": kwargs["provider_metadata"],
        }

    monkeypatch.setattr(segment_producer, "_align_segment", fake_align)
    row = segment_producer.accept_semantic_tts_attempt(
        paths=paths,
        segment={"segment_id": "cue_legacy", "start_ms": 0, "end_ms": 1000, "duration_ms": 1000},
        text="current spoken text",
        accepted_attempt=dict(quality_attempt),
        max_speedup_ratio=1.3,
        next_segment_start_ms=1000,
        max_overflow_ms=0,
        overflow_reserve_ms=0,
        start_delay_ms=0,
    )

    assert captured["final_text"] == "quality final text"
    assert captured["quality_attempts"] == [quality_attempt]
    assert row["provider_metadata"]["manual_accept_semantic"] is True
    repaired_report = read_json(quality_path)
    assert repaired_report["status"] == "completed"
    assert repaired_report["final_text"] == "quality final text"

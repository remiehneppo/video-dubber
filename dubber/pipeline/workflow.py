"""Persisted human approvals for the existing eight-stage pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dubber.core.io import read_json, write_json_atomic
from dubber.core.enums import JobStatus


def payload(root: Path, filename: str) -> dict:
    path = root / "artifacts" / filename
    return read_json(path) if path.exists() else {}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def enabled(root: Path) -> bool:
    path = root / "config.resolved.json"
    return path.exists() and bool(read_json(path).get("review_workflow", False))


def source_revision(root: Path) -> str:
    return digest([payload(root, "transcript.v1.json"), payload(root, "source_edits.v1.json")])


def effective_transcript(root: Path, transcript: dict) -> dict:
    edits = payload(root, "source_edits.v1.json")
    if edits.get("base_revision") != digest(transcript):
        return transcript
    by_id = edits.get("segments", {})
    # Corrected wording has no real word timestamps: retain segment bounds, never invent word alignment.
    return {**transcript, "segments": [
        {**segment, "source_text": by_id.get(str(segment["segment_id"]), segment["source_text"]),
         "source_text_raw": segment.get("source_text_raw", segment["source_text"]),
         "words": [], "source_normalization_suggestions": []}
        for segment in transcript.get("segments", [])
    ]}


def script_revision(root: Path) -> str:
    cues = payload(root, "dubbing_cues.v3.json") or payload(root, "dubbing_cues.v2.json")
    return digest([cues.get("cues", []), payload(root, "tts_interactive_overrides.v1.json")])


def audio_revision(root: Path) -> str:
    return digest([script_revision(root), payload(root, "tts_manifest.v2.json")])


def revision(root: Path, phase: str) -> str:
    return {"source": source_revision, "script": script_revision, "audio": audio_revision}[phase](root)


def approved(root: Path, phase: str) -> bool:
    return payload(root, "workflow.v1.json").get("approvals", {}).get(phase) == revision(root, phase)


def approve(root: Path, phase: str, expected: str):
    if expected != revision(root, phase):
        raise ValueError("Content changed; reload before approving")
    state = payload(root, "workflow.v1.json")
    state.setdefault("approvals", {})[phase] = expected
    write_json_atomic(root / "artifacts/workflow.v1.json", state)


def wait_for_review(ctx, phase: str) -> bool:
    if not enabled(ctx.paths.root) or approved(ctx.paths.root, phase):
        return False
    state = payload(ctx.paths.root, "workflow.v1.json")
    state["phase"] = phase
    write_json_atomic(ctx.paths.artifact_path("workflow.v1.json"), state)
    if phase == "script" and payload(ctx.paths.root, "tts_review.required.json").get("status") == "resolved":
        from dubber.core.enums import StageName, StageStatus
        ctx.store.mark_stage(StageName.TTS, StageStatus.PENDING)
    ctx.store.mark_job(JobStatus.WAITING_REVIEW)
    ctx.store.save()
    return True


def phase(root: Path) -> str | None:
    if not enabled(root):
        return None
    state = payload(root, "workflow.v1.json")
    current = state.get("phase")
    return current if current in {"source", "script", "audio"} else None


def published(root: Path) -> dict:
    path = root / "output/published.json"
    return read_json(path) if path.exists() else {}


def published_file(root: Path, kind: str) -> Path | None:
    relative = published(root).get("files", {}).get(kind)
    if not relative:
        return None
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
        raise ValueError("Unsafe published artifact path")
    return path if path.is_file() else None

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


def editor_snapshot(
    root: Path,
    *,
    config: dict | None = None,
    cues: list[dict] | None = None,
    overrides_raw: dict | None = None,
    tts_manifest: dict | None = None,
) -> dict:
    if config is None:
        cfg_path = root / "config.resolved.json"
        config = read_json(cfg_path) if cfg_path.exists() else {}
    wf_enabled = bool(config.get("review_workflow", False))
    wf_state = payload(root, "workflow.v1.json") if wf_enabled else {}
    raw_phase = wf_state.get("phase") if wf_enabled else None
    wf_phase = raw_phase if raw_phase in {"source", "script", "audio"} else None
    pub_data = published(root)

    if cues is None:
        cues_doc = payload(root, "dubbing_cues.v3.json") or payload(root, "dubbing_cues.v2.json")
        cues = cues_doc.get("cues", [])
    if overrides_raw is None:
        overrides_raw = payload(root, "tts_interactive_overrides.v1.json")
    script_rev = digest([cues, overrides_raw])

    need_audio_rev = bool(pub_data) or wf_phase == "audio"
    manifest = tts_manifest if tts_manifest is not None else (payload(root, "tts_manifest.v2.json") if need_audio_rev else {})
    audio_rev = digest([script_rev, manifest]) if need_audio_rev else None

    if wf_phase == "source":
        phase_rev = source_revision(root)
    elif wf_phase == "script":
        phase_rev = script_rev
    elif wf_phase == "audio":
        phase_rev = audio_rev
    else:
        phase_rev = None

    return {
        "enabled": wf_enabled,
        "phase": wf_phase,
        "script_revision": script_rev,
        "audio_revision": audio_rev,
        "revision": phase_rev,
        "published": pub_data,
        "output_stale": bool(pub_data) and pub_data.get("content_revision") != audio_rev,
    }

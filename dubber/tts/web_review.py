from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Iterable

from dubber.core.enums import StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.models import utc_now_iso
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
from dubber.tts.interactive_review import (
    MANUAL_TTS_ERROR_CODES,
    TTSReviewRequest,
    save_tts_interactive_override,
)


REVIEW_FILENAME = "tts_review.required.json"


class TTSReviewPending(RuntimeError):
    def __init__(self, review_id: str, cue_count: int) -> None:
        self.review_id = review_id
        self.cue_count = cue_count
        super().__init__(f"TTS review {review_id} requires decisions for {cue_count} cue(s)")


class TTSReviewConflict(ValueError):
    pass


class PersistentTTSReviewHandler:
    """Artifact-backed review sink used by non-interactive Web jobs."""

    def __call__(self, request: TTSReviewRequest) -> None:
        self.review_many([request])

    def review_many(self, requests: Iterable[TTSReviewRequest]) -> None:
        items = list(requests)
        if not items:
            raise ValueError("TTS review batch is empty")
        artifact = persist_tts_review(items)
        raise TTSReviewPending(str(artifact["review_id"]), len(artifact["cues"]))


def cue_set_checksum(cues: list[dict[str, object]]) -> str:
    payload = [
        {
            "cue_id": str(cue.get("cue_id", "")),
            "start_ms": int(cue.get("start_ms", 0)),
            "end_ms": int(cue.get("end_ms", 0)),
            "source_text": str(cue.get("source_text", "")),
            "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
            "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
        }
        for cue in cues
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_tts_review(paths: WorkspacePaths) -> dict[str, object]:
    path = paths.artifact_path(REVIEW_FILENAME)
    if not path.exists():
        raise FileNotFoundError("TTS review artifact not found")
    payload = read_json(path)
    if not isinstance(payload.get("cues"), list):
        raise ValueError("TTS review artifact has no cues array")
    return _enrich_review_payload(paths, payload)


def _enrich_review_payload(paths: WorkspacePaths, payload: dict[str, object]) -> dict[str, object]:
    for cue in payload.get("cues", []):
        if not isinstance(cue, dict):
            continue
        quality_path = paths.raw_dir / "tts" / f"{cue.get('cue_id', '')}.quality.json"
        quality = read_json(quality_path) if quality_path.exists() else {}
        quality_attempts = cue.get("quality_attempts")
        if not isinstance(quality_attempts, list):
            raw_attempts = quality.get("quality_attempts", [])
            quality_attempts = [dict(item) for item in raw_attempts if isinstance(item, dict)]
            cue["quality_attempts"] = quality_attempts
        if not str(cue.get("final_text") or ""):
            cue["final_text"] = str(quality.get("final_text") or "")
        decision = cue.get("decision")
        accepted = decision.get("accepted_attempt") if isinstance(decision, dict) else None
        if isinstance(accepted, dict):
            accepted.setdefault("final_text", str(cue.get("final_text") or ""))
            accepted.setdefault("quality_attempts", [dict(item) for item in quality_attempts if isinstance(item, dict)])
    return payload


def persist_tts_review(requests: list[TTSReviewRequest]) -> dict[str, object]:
    first = requests[0]
    paths = first.paths
    checksum = cue_set_checksum(first.all_cues)
    path = paths.artifact_path(REVIEW_FILENAME)
    if path.exists():
        current = read_json(path)
        if current.get("status") == "pending" and current.get("cue_set_checksum") == checksum:
            return _enrich_review_payload(paths, current)

    now = utc_now_iso()
    artifact: dict[str, object] = {
        "schema_version": "1.0",
        "review_id": f"tts_review_{uuid.uuid4().hex}",
        "status": "pending",
        "cue_set_checksum": checksum,
        "created_at": now,
        "updated_at": now,
        "cues": [_review_cue(request) for request in requests],
    }
    write_json_atomic(path, artifact)
    return artifact


def recover_tts_review(paths: WorkspacePaths) -> dict[str, object]:
    cue_path = paths.artifact_path(
        "dubbing_cues.v3.json" if paths.artifact_path("dubbing_cues.v3.json").exists() else "dubbing_cues.v2.json"
    )
    manifest_path = paths.artifact_path(
        "tts_manifest.v2.json" if paths.artifact_path("tts_manifest.v2.json").exists() else "tts_manifest.v1.json"
    )
    if not cue_path.exists() or not manifest_path.exists():
        raise ValueError("Legacy TTS recovery requires cue and TTS manifest artifacts")
    cue_payload = read_json(cue_path)
    cues = cue_payload.get("cues")
    if not isinstance(cues, list) or not cues:
        raise ValueError("Legacy TTS cue artifact is invalid")
    typed_cues = [dict(cue) for cue in cues if isinstance(cue, dict)]
    checksum = cue_set_checksum(typed_cues)
    manifest = read_json(manifest_path)
    manifest_checksum = str(manifest.get("cue_set_checksum") or "")
    if manifest_checksum and manifest_checksum != checksum:
        raise ValueError("Legacy TTS cue checksum does not match the manifest")

    by_id = {str(cue.get("cue_id")): cue for cue in typed_cues}
    requests: list[TTSReviewRequest] = []
    for quality_path in sorted((paths.raw_dir / "tts").glob("*.quality.json")):
        quality = read_json(quality_path)
        error = str(quality.get("final_error") or "")
        cue_id = str(quality.get("cue_id") or quality_path.name.removesuffix(".quality.json"))
        cue = by_id.get(cue_id)
        if cue is None or _manual_error_code(error) is None:
            continue
        request = TTSReviewRequest(paths=paths, cue=cue, all_cues=typed_cues, failed_row=quality)
        if _review_cue(request)["attempts"]:
            requests.append(request)
    if not requests:
        raise ValueError("No recoverable manual TTS failures with existing WAV attempts were found")
    return persist_tts_review(requests)


def is_tts_review_recoverable(paths: WorkspacePaths) -> bool:
    try:
        current = load_tts_review(paths)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        current = None
    if current is not None and current.get("status") == "pending":
        return False
    try:
        cue_path = paths.artifact_path(
            "dubbing_cues.v3.json" if paths.artifact_path("dubbing_cues.v3.json").exists() else "dubbing_cues.v2.json"
        )
        manifest_path = paths.artifact_path("tts_manifest.v2.json")
        cues = read_json(cue_path).get("cues", [])
        if not isinstance(cues, list) or not manifest_path.exists():
            return False
        checksum = cue_set_checksum([dict(cue) for cue in cues if isinstance(cue, dict)])
        manifest = read_json(manifest_path)
        if manifest.get("cue_set_checksum") not in {None, "", checksum}:
            return False
        cue_ids = {str(cue.get("cue_id")) for cue in cues if isinstance(cue, dict)}
        for quality_path in (paths.raw_dir / "tts").glob("*.quality.json"):
            quality = read_json(quality_path)
            cue_id = str(quality.get("cue_id") or quality_path.name.removesuffix(".quality.json"))
            if cue_id in cue_ids and _manual_error_code(str(quality.get("final_error") or "")):
                request = TTSReviewRequest(
                    paths=paths,
                    cue=next(cue for cue in cues if isinstance(cue, dict) and str(cue.get("cue_id")) == cue_id),
                    all_cues=[dict(cue) for cue in cues if isinstance(cue, dict)],
                    failed_row=quality,
                )
                if _review_cue(request)["attempts"]:
                    return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False
    return False


def decide_tts_review(
    paths: WorkspacePaths,
    *,
    review_id: str,
    cue_id: str,
    action: str,
    display_text: str | None = None,
    spoken_text: str | None = None,
    attempt_id: str | None = None,
) -> tuple[dict[str, object], bool, bool]:
    artifact = load_tts_review(paths)
    if artifact.get("review_id") != review_id:
        raise TTSReviewConflict("TTS review is stale")
    cues = artifact["cues"]
    cue = next((item for item in cues if isinstance(item, dict) and item.get("cue_id") == cue_id), None)
    if cue is None:
        raise ValueError(f"Unknown TTS review cue: {cue_id}")
    decision = _validated_decision(
        paths,
        cue,
        action=action,
        display_text=display_text,
        spoken_text=spoken_text,
        attempt_id=attempt_id,
    )
    existing = cue.get("decision")
    if isinstance(existing, dict):
        if _decision_identity(existing) == _decision_identity(decision):
            return artifact, artifact.get("status") == "resolved", False
        raise TTSReviewConflict(f"TTS review cue {cue_id} already has a different decision")
    if artifact.get("status") != "pending":
        raise TTSReviewConflict("TTS review is already resolved")

    cue["status"] = "resolved"
    cue["decision"] = decision
    cue["updated_at"] = utc_now_iso()
    accepted = decision.get("accepted_attempt")
    save_tts_interactive_override(
        paths,
        cue_id=cue_id,
        action=action,
        display_text=str(decision["display_text"]),
        spoken_text=str(decision["spoken_text"]),
        cue_set_checksum=str(artifact["cue_set_checksum"]),
        accepted_attempt=dict(accepted) if isinstance(accepted, dict) else None,
    )
    checkpoint = SegmentCheckpointStore.load(paths.artifact_path("tts_segments.v1.json"))
    checkpoint.mark(cue_id, StageStatus.PENDING)
    checkpoint.save()

    should_resume = all(
        isinstance(item, dict) and item.get("status") == "resolved" for item in cues
    )
    artifact["status"] = "resolved" if should_resume else "pending"
    artifact["updated_at"] = utc_now_iso()
    if should_resume:
        artifact["resolved_at"] = artifact["updated_at"]
    write_json_atomic(paths.artifact_path(REVIEW_FILENAME), artifact)
    return artifact, should_resume, True


def resolve_review_audio(paths: WorkspacePaths, cue_id: str, attempt_id: str) -> Path:
    artifact = load_tts_review(paths)
    cue = next(
        (item for item in artifact["cues"] if isinstance(item, dict) and item.get("cue_id") == cue_id),
        None,
    )
    if cue is None:
        raise FileNotFoundError("TTS review cue not found")
    attempt = next(
        (item for item in cue.get("attempts", []) if isinstance(item, dict) and item.get("attempt_id") == attempt_id),
        None,
    )
    if attempt is None:
        raise FileNotFoundError("TTS review audio attempt not found")
    relative = str(attempt.get("audio_path") or "")
    candidate = paths.root / relative
    if _has_symlink_component(paths.root, candidate):
        raise ValueError("TTS review audio symlinks are not allowed")
    resolved = paths.resolve_relative(relative)
    if resolved.suffix.lower() != ".wav" or not resolved.is_file():
        raise FileNotFoundError("TTS review WAV does not exist")
    return resolved


def _review_cue(request: TTSReviewRequest) -> dict[str, object]:
    failed = request.failed_row
    error = str(failed.get("final_error") or "")
    attempts_by_audio: dict[str, dict[str, object]] = {}
    raw_attempts = failed.get("attempts") or failed.get("quality_attempts") or []
    quality_attempts = [dict(raw) for raw in raw_attempts if isinstance(raw, dict)] if isinstance(raw_attempts, list) else []
    for raw in quality_attempts:
        relative = str(raw.get("audio_path") or "")
        if not relative:
            continue
        candidate = request.paths.root / relative
        try:
            resolved = request.paths.resolve_relative(relative)
        except ValueError:
            continue
        if _has_symlink_component(request.paths.root, candidate) or resolved.suffix.lower() != ".wav" or not resolved.is_file():
            continue
        previous = attempts_by_audio.get(relative, {})
        merged = {**previous, **raw}
        merged["attempt_id"] = f"attempt_{hashlib.sha256(relative.encode()).hexdigest()[:16]}"
        merged["audio_path"] = relative
        attempts_by_audio[relative] = merged
    attempts = list(attempts_by_audio.values())
    can_accept = any(_valid_semantic_attempt(item) for item in attempts) and _manual_error_code(error) == "tts_semantic_quality_failed"
    cue = request.cue
    result: dict[str, object] = {
        "cue_id": request.cue_id,
        "status": "pending",
        "start_ms": int(cue.get("start_ms", 0)),
        "end_ms": int(cue.get("end_ms", 0)),
        "source_text": str(cue.get("source_text") or ""),
        "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
        "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
        "final_text": str(failed.get("final_text") or ""),
        "error_code": _manual_error_code(error),
        "final_error": error,
        "attempts": attempts,
        "quality_attempts": quality_attempts,
        "allowed_actions": ["edit", "retry"] + (["accept_semantic"] if can_accept else []),
        "previous_cue": _cue_context(request.previous_cue),
        "next_cue": _cue_context(request.next_cue),
    }
    return result


def _validated_decision(
    paths: WorkspacePaths,
    cue: dict[str, object],
    *,
    action: str,
    display_text: str | None,
    spoken_text: str | None,
    attempt_id: str | None,
) -> dict[str, object]:
    allowed = cue.get("allowed_actions", [])
    if action not in allowed:
        raise ValueError(f"Action {action!r} is not allowed for this TTS review cue")
    current_display = str(cue.get("display_text") or "").strip()
    current_spoken = str(cue.get("spoken_text") or "").strip()
    decision: dict[str, object] = {
        "action": action,
        "display_text": current_display,
        "spoken_text": current_spoken,
        "decided_at": utc_now_iso(),
    }
    if action == "edit":
        clean_display = str(display_text or "").strip()
        clean_spoken = str(spoken_text or "").strip()
        if not clean_display or not clean_spoken:
            raise ValueError("Edit requires non-empty display_text and spoken_text")
        decision["display_text"] = clean_display
        decision["spoken_text"] = clean_spoken
    elif action == "accept_semantic":
        attempt = next(
            (item for item in cue.get("attempts", []) if isinstance(item, dict) and item.get("attempt_id") == attempt_id),
            None,
        )
        if attempt is None or not _valid_semantic_attempt(attempt):
            raise ValueError("Semantic acceptance requires a selected valid semantic-mismatch attempt")
        resolve_review_audio(paths, str(cue["cue_id"]), str(attempt_id))
        decision["attempt_id"] = attempt_id
        decision["accepted_attempt"] = {
            **attempt,
            "final_text": str(cue.get("final_text") or ""),
            "quality_attempts": [
                dict(item)
                for item in cue.get("quality_attempts", [])
                if isinstance(item, dict)
            ],
        }
    return decision


def _has_symlink_component(root: Path, candidate: Path) -> bool:
    current = root
    try:
        parts = candidate.relative_to(root).parts
    except ValueError:
        return True
    for part in parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _valid_semantic_attempt(attempt: dict[str, object]) -> bool:
    try:
        duration_ms = int(attempt.get("duration_ms") or 0)
    except (TypeError, ValueError):
        return False
    return (
        attempt.get("semantic_ok") is False
        and attempt.get("ok") is True
        and bool(str(attempt.get("asr_transcript") or "").strip())
        and duration_ms > 0
    )


def _manual_error_code(error: str) -> str | None:
    return next((code for code in MANUAL_TTS_ERROR_CODES if code in error), None)


def _cue_context(cue: dict[str, object] | None) -> dict[str, object] | None:
    if cue is None:
        return None
    return {
        "cue_id": str(cue.get("cue_id") or cue.get("segment_id") or ""),
        "display_text": str(cue.get("display_text") or cue.get("translated_text") or ""),
        "spoken_text": str(cue.get("spoken_text") or cue.get("translated_text") or ""),
    }


def _decision_identity(decision: dict[str, object]) -> tuple[object, ...]:
    return (
        decision.get("action"),
        decision.get("display_text"),
        decision.get("spoken_text"),
        decision.get("attempt_id"),
    )

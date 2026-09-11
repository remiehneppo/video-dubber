from __future__ import annotations

from pathlib import Path

import pytest

from dubber.core.io import write_json_atomic
from dubber.core.paths import WorkspacePaths
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.web_review import REVIEW_FILENAME, resolve_review_audio


def _artifact(paths: WorkspacePaths, audio_path: str) -> None:
    write_json_atomic(paths.artifact_path(REVIEW_FILENAME), {
        "schema_version": "1.0",
        "review_id": "review_security",
        "status": "pending",
        "cue_set_checksum": "checksum",
        "cues": [{
            "cue_id": "cue_1",
            "status": "pending",
            "attempts": [{"attempt_id": "attempt_1", "audio_path": audio_path}],
        }],
    })


def test_review_audio_rejects_traversal_even_when_declared(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_audio_security")
    _artifact(paths, "../outside.wav")

    with pytest.raises(ValueError, match="Unsafe relative path"):
        resolve_review_audio(paths, "cue_1", "attempt_1")


def test_review_audio_rejects_symlink_even_when_target_is_inside_job(tmp_path: Path) -> None:
    paths = WorkspacePaths.create(tmp_path, "job_audio_security")
    target = paths.tts_dir / "real.wav"
    link = paths.tts_dir / "linked.wav"
    synthesize_tone_wav(target, 200)
    link.symlink_to(target)
    _artifact(paths, "tts/linked.wav")

    with pytest.raises(ValueError, match="symlinks are not allowed"):
        resolve_review_audio(paths, "cue_1", "attempt_1")

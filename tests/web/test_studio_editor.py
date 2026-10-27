from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dubber.core.enums import JobStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.job_manager import JobManager, RunOptions
from web.app import create_app


@pytest.fixture
def completed_job(tmp_path):
    video = tmp_path / "lecture.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=2", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], check=True)
    workspace = tmp_path / "workspace"
    result = JobManager().run(RunOptions(input_path=video, workspace_dir=workspace, provider_mode="mock", glossary_review=False))
    root = workspace / result.job_id
    return TestClient(create_app(workspace)), root, f"/api/jobs/{result.job_id}"


def test_editor_save_conflict_then_regenerate_only_changed_cue(completed_job, monkeypatch):
    client, root, base = completed_job
    editor = client.get(base + "/editor").json()
    assert editor["editable"]
    cues = editor["cues"]
    assert cues and not any(cue["stale"] for cue in cues)
    cue = cues[0]
    update = {"cue_id": cue["cue_id"], "display_text": cue["display_text"] + " Bản đã sửa.", "spoken_text": cue["spoken_text"] + " Bản đã sửa."}
    response = client.put(base + "/editor", json={"revision": editor["revision"], "cues": [update]})
    assert response.status_code == 200, response.text
    changed = response.json()
    assert changed["stale_count"] == 1
    assert client.put(base + "/editor", json={"revision": editor["revision"], "cues": [update]}).status_code == 409
    import dubber.pipeline.stages as stages
    original_produce = stages.produce_mock_tts_segment
    produced = []

    def record_produce(**kwargs):
        produced.append(kwargs["segment"]["cue_id"])
        return original_produce(**kwargs)

    monkeypatch.setattr(stages, "produce_mock_tts_segment", record_produce)
    generated = client.post(base + "/editor/regenerate", json={"revision": changed["revision"]})
    assert generated.status_code == 202, generated.text
    assert produced == [cue["cue_id"]]
    after = client.get(base + "/editor").json()
    assert after["editable"] and after["stale_count"] == 0
    assert after["cues"][0]["final_text"] == update["spoken_text"]
    assert client.get(base + "/output").status_code == 200
    manifest = ArtifactManifest.load(root / "manifest.json")
    assert manifest.validate_artifact("output_video", 1)
    assert manifest.validate_artifact("tts_manifest", 2)


def test_source_media_and_downloads_are_real_and_bounded(completed_job):
    client, root, base = completed_job
    source = client.get(base + "/source", headers={"range": "bytes=0-31"})
    assert source.status_code == 206 and len(source.content) == 32
    assert client.head(base + "/source").status_code == 200
    assert client.get(base + "/source", headers={"range": "bytes=-16"}).status_code == 206
    assert client.get(base + "/source", headers={"range": "bytes=999999999-"}).status_code == 416
    assert client.get(base + "/source", headers={"range": "bytes=0-1,5-6"}).status_code == 416
    editor = client.get(base + "/editor").json()
    cue_id = editor["cues"][0]["cue_id"]
    assert client.get(base + f"/editor/audio/{cue_id}").headers["content-type"].startswith("audio/wav")
    assert client.get(base + "/download/audio").content.startswith(b"RIFF")
    assert client.get(base + "/download/not-allowed").status_code == 422
    state = read_json(root / "job_state.json")
    state["input_file"] = "../outside.mp4"
    write_json_atomic(root / "job_state.json", state)
    assert client.get(base + "/source").status_code == 404
    state["input_file"] = "input/link.mp4"
    (root / "input" / "link.mp4").symlink_to(root / "config.resolved.json")
    write_json_atomic(root / "job_state.json", state)
    assert client.get(base + "/source").status_code == 400


def test_editor_rejects_running_jobs_and_invalid_edits(completed_job):
    client, root, base = completed_job
    editor = client.get(base + "/editor").json()
    cue_id = editor["cues"][0]["cue_id"]
    assert client.put(base + "/editor", json={"revision": editor["revision"], "cues": [{"cue_id": cue_id, "display_text": " ", "spoken_text": "ok"}]}).status_code == 422
    assert client.put(base + "/editor", json={"revision": editor["revision"], "cues": [{"cue_id": "unknown", "display_text": "text", "spoken_text": "text"}]}).status_code == 400
    store = CheckpointStore.load(root / "job_state.json")
    store.mark_job(JobStatus.RUNNING)
    store.save()
    assert client.post(base + "/editor/regenerate", json={"revision": editor["revision"], "cue_ids": [cue_id]}).status_code == 409
    assert client.get(base + "/editor").json()["editable"] is False


def test_failed_remix_keeps_previous_video(completed_job, monkeypatch):
    client, root, base = completed_job
    before = client.get(base + "/output").content
    editor = client.get(base + "/editor").json()
    from dubber.providers.ffmpeg import FFmpegAdapter

    def failed_mux(self, video, audio, output):
        Path(output).write_bytes(b"unfinished")
        raise RuntimeError("mux failed")

    monkeypatch.setattr(FFmpegAdapter, "mux_video_audio", failed_mux)
    assert client.post(base + "/editor/regenerate", json={"revision": editor["revision"], "cue_ids": [editor["cues"][0]["cue_id"]]}).status_code == 202
    assert client.get(base).json()["status"] == "failed"
    assert client.get(base + "/output").content == before
    assert read_json(root / "job_state.json")["stages"]["mixing"]["status"] != "completed"

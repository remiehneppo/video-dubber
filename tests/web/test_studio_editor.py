from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dubber.core.enums import JobStatus, StageName, StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.core.paths import WorkspacePaths
from dubber.orchestrator.artifact_manifest import ArtifactManifest
from dubber.orchestrator.checkpoint_store import CheckpointStore
from dubber.pipeline.job_manager import JobManager, RunOptions
from dubber.orchestrator.segment_checkpoint_store import SegmentCheckpointStore
from dubber.tts.interactive_review import TTSReviewRequest, OVERRIDES_FILENAME
from dubber.tts.mock import synthesize_tone_wav
from dubber.tts.web_review import persist_tts_review, decide_tts_review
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


@pytest.mark.parametrize("review_workflow", [False, True])
def test_edit_overflow_while_other_cues_await_tts_review(tmp_path, review_workflow):
    paths = WorkspacePaths.create(tmp_path, "job_partial_tts")
    cues = [{
        "cue_id": cue_id, "start_ms": index * 2000, "end_ms": index * 2000 + 1000,
        "duration_ms": 1000, "source_text": "A source sentence.",
        "display_text": "Một câu dịch.", "spoken_text": "Một câu dịch.", "protected_spans": [],
    } for index, cue_id in enumerate(["cue_ready", "cue_pending", "cue_decided"])]
    write_json_atomic(paths.artifact_path("dubbing_cues.v3.json"), {"cues": cues})
    write_json_atomic(paths.root / "config.resolved.json", {"provider_mode": "mock", "review_workflow": review_workflow})
    write_json_atomic(paths.artifact_path("workflow.v1.json"), {"approvals": {}})
    store = CheckpointStore.create(paths.job_state_file, job_id=paths.root.name, input_file=Path("input/video.mp4"))
    store.mark_stage(StageName.TTS, StageStatus.WAITING_REVIEW)
    store.mark_job(JobStatus.WAITING_REVIEW)
    store.save()
    checkpoint = SegmentCheckpointStore.create(paths.artifact_path("tts_segments.v1.json"), stage="tts", segment_ids=[cue["cue_id"] for cue in cues])
    checkpoint.save()
    audio = paths.tts_dir / "cue_ready.wav"
    synthesize_tone_wav(audio, 1100)
    write_json_atomic(paths.artifact_path("tts_manifest.v2.json"), {"segments": [{
        **cues[0], "segment_id": "cue_ready", "audio_path": paths.to_relative(audio),
        "tts_duration_ms": 1100, "overflow_ms": 100,
    }]})
    review = persist_tts_review([TTSReviewRequest(paths=paths, cue=cue, all_cues=cues,
        failed_row={"final_error": "tts_duration_exceeds_max_speedup"}) for cue in cues[1:]])
    decide_tts_review(paths, review_id=review["review_id"], cue_id="cue_decided", action="retry")
    review_bytes = paths.artifact_path("tts_review.required.json").read_bytes()
    workflow_bytes = paths.artifact_path("workflow.v1.json").read_bytes()
    client = TestClient(create_app(tmp_path))
    base = f"/api/jobs/{paths.root.name}"
    editor = client.get(base + "/editor").json()
    assert editor["editable"], "A different pending TTS cue must not lock completed overflow edits"
    assert editor["tts_review_pending"]
    assert [cue["editable"] for cue in editor["cues"]] == [True, False, False]
    assert [cue["needs_review"] for cue in editor["cues"]] == [False, True, False]
    update = {"cue_id": "cue_ready", "display_text": "Lời ngắn hơn.", "spoken_text": "Lời ngắn hơn."}
    response = client.put(base + "/editor", json={"revision": editor["revision"], "cues": [update]})
    assert response.status_code == 200, response.text
    assert response.json()["cues"][0]["spoken_text"] == update["spoken_text"]
    assert paths.artifact_path("tts_review.required.json").read_bytes() == review_bytes
    assert paths.artifact_path("workflow.v1.json").read_bytes() == workflow_bytes
    assert read_json(paths.job_state_file)["stages"]["tts"]["status"] == "waiting_review"
    overrides_bytes = paths.artifact_path(OVERRIDES_FILENAME).read_bytes()
    revision = response.json()["revision"]
    for cue_id in ("cue_pending", "cue_decided"):
        response = client.put(base + "/editor", json={"revision": revision, "cues": [{**update, "cue_id": cue_id}]})
        assert response.status_code == 409
    assert paths.artifact_path(OVERRIDES_FILENAME).read_bytes() == overrides_bytes
    editor = client.get(base + "/editor").json()
    assert client.post(base + "/editor/regenerate", json={"revision": editor["revision"], "cue_ids": ["cue_ready"]}).status_code == 409
    assert read_json(paths.job_state_file)["status"] == "waiting_review"


def test_editor_v2_timing_overrides_peaks_and_shorten(completed_job):
    client, root, base = completed_job
    editor = client.get(base + "/editor").json()
    assert "peaks" not in editor
    cues = editor["cues"]
    cue = cues[0]
    assert "target_syllables" in cue
    assert "max_syllables" in cue
    assert "spoken_syllables" in cue

    # 1. Test Peaks API
    peaks_resp = client.get(base + "/editor/peaks?buckets=200")
    assert peaks_resp.status_code == 200
    peaks_data = peaks_resp.json()
    assert len(peaks_data["peaks"]) == 200
    assert peaks_data["duration_ms"] > 0

    # 2. Test Shorten API
    verbose_text = "Như chúng ta đã biết thì chúng ta có thể thấy rằng giải thuật tối ưu hoạt động rất tốt."
    shorten_resp = client.post(base + "/editor/shorten", json={"cue_id": cue["cue_id"], "text": verbose_text, "target_syllables": 10})
    assert shorten_resp.status_code == 200
    shorten_data = shorten_resp.json()
    assert shorten_data["shortened_syllables"] < shorten_data["original_syllables"]

    # 3. Test Timing Overrides and validation
    timing_update = {
        "cue_id": cue["cue_id"],
        "display_text": cue["display_text"],
        "spoken_text": cue["spoken_text"],
        "start_ms": 50,
        "end_ms": int(cue["end_ms"]) - 50,
    }
    ok_resp = client.put(base + "/editor", json={"revision": editor["revision"], "cues": [timing_update]})
    assert ok_resp.status_code == 200, ok_resp.text
    after_timing = ok_resp.json()
    updated_cue = next(c for c in after_timing["cues"] if c["cue_id"] == cue["cue_id"])
    assert updated_cue["start_ms"] == 50

    # 4. Inverted timing check
    invalid_update = {**timing_update, "start_ms": 1000, "end_ms": 500}
    bad_resp = client.put(base + "/editor", json={"revision": after_timing["revision"], "cues": [invalid_update]})
    assert bad_resp.status_code == 400

    # 5. Text-only update must preserve prior timing override
    text_only_update = {
        "cue_id": cue["cue_id"],
        "display_text": "Updated text only.",
        "spoken_text": "Updated text only.",
    }
    preserved_resp = client.put(base + "/editor", json={"revision": after_timing["revision"], "cues": [text_only_update]})
    assert preserved_resp.status_code == 200
    preserved_cue = next(c for c in preserved_resp.json()["cues"] if c["cue_id"] == cue["cue_id"])
    assert preserved_cue["start_ms"] == 50
    assert preserved_cue["spoken_text"] == "Updated text only."


def test_speech_override_invalidates_only_affected_audio(completed_job):
    client, root, base = completed_job
    editor = client.get(base + "/editor").json()
    cue = editor["cues"][0]
    update = {key: cue[key] for key in ("cue_id", "display_text", "spoken_text")}
    update["speech"] = {"voice": "Mai", "speaker": "Host", "phoneme_dict": {"AI": "ai"}}
    changed = client.put(base + "/editor", json={"revision": editor["revision"], "cues": [update]}).json()
    assert changed["stale_count"] == 1
    assert changed["cues"][0]["speech"] == update["speech"]
    assert client.post(base + "/editor/regenerate", json={"revision": changed["revision"]}).status_code == 202
    assert client.get(base + "/editor").json()["stale_count"] == 0
    assert client.get(base + "/tts-metrics").json()["segments"] == len(editor["cues"])


def test_speaker_and_pronunciation_edits_share_editor_revision(completed_job):
    client, _, base = completed_job
    initial = client.get(base + "/speakers").json()
    key = next(iter(initial["cues"]))
    initial["cues"] = {key: {"speaker": "Guest", "voice": "Test"}}
    assert client.put(base + "/speakers", json=initial).status_code == 200
    assert client.put(base + "/speakers", json=initial).status_code == 409
    data = client.get(base + "/pronunciations").json()
    data["cues"] = {key: {"AI": "ai"}}
    assert client.put(base + "/pronunciations", json=data).status_code == 200
    assert client.get(base + "/speakers").json()["cues"][key] == initial["cues"][key]
    assert client.get(base + "/pronunciations").json()["cues"][key] == {"AI": "ai"}


def test_editor_default_voice_and_label_only_edit(completed_job):
    client, _, base = completed_job
    initial = client.get(base + "/editor").json()
    cue = initial["cues"][0]
    update = {k: cue[k] for k in ("cue_id", "display_text", "spoken_text")}
    update["speech"] = {"speaker": "Dẫn"}
    renamed = client.put(base + "/editor", json={"revision": initial["revision"], "cues": [update]}).json()
    assert renamed["stale_count"] == 0
    changed = client.put(base + "/editor", json={
        "revision": renamed["revision"], "cues": [], "defaults": {"speakers": {"Dẫn": "Lan"}},
    }).json()
    assert changed["stale_count"] == 1 and changed["cues"][0]["speech"]["voice"] == "Lan"
    assert changed["cues"][0]["speech_override"] == {"speaker": "Dẫn"}


def test_timing_only_edit_uses_raw_audio(completed_job, monkeypatch):
    client, root, base = completed_job
    initial = client.get(base + "/editor").json()
    cue = initial["cues"][0]
    update = {k: cue[k] for k in ("cue_id", "display_text", "spoken_text")}
    update["start_ms"] = cue["start_ms"] + 50
    changed = client.put(base + "/editor", json={"revision": initial["revision"], "cues": [update]}).json()
    assert changed["stale_count"] == 1
    monkeypatch.setattr("dubber.pipeline.stages.produce_mock_tts_segment", lambda **kw: pytest.fail("synthesized"))
    assert client.post(base + "/editor/regenerate", json={"revision": changed["revision"]}).status_code == 202
    after = client.get(base + "/editor").json()
    assert after["stale_count"] == 0
    assert after["cues"][0]["start_ms"] == update["start_ms"]

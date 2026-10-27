from pathlib import Path
import subprocess

import pytest
from fastapi.testclient import TestClient

from dubber.core.io import read_json
from dubber.core.job_control import JobBusy, job_lock
from dubber.pipeline.job_manager import JobManager, RunOptions
from dubber.pipeline import workflow
from web.app import create_app


@pytest.fixture
def review_job(tmp_path):
    source = tmp_path / "sample.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x90:r=15:d=3", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source)], check=True)
    workspace = tmp_path / "workspace"
    config = tmp_path / "config.yaml"
    config.write_text("subtitles:\n  enabled: true\n", encoding="utf-8")
    manager = JobManager()
    result = manager.run(RunOptions(input_path=source, workspace_dir=workspace, config_path=config, review_workflow=True))
    root = workspace / result.job_id
    return TestClient(create_app(workspace)), root, f"/api/jobs/{result.job_id}", manager


def approve(client, base, phase):
    flow = client.get(base + "/workflow").json()
    assert flow["phase"] == phase, flow
    result = client.post(base + f"/workflow/approve/{phase}", json={"revision": flow["revision"]})
    assert result.status_code == 202, result.text


def finish_translation_review(client, root, base, manager):
    state = read_json(root / "job_state.json")
    if state["stages"]["translation"]["status"] == "waiting_review":
        required = read_json(root / "artifacts/review.required.json")
        response = client.put(base + "/review", json=required)
        assert response.status_code == 200, response.text
        manager.resume(root.parent, root.name)


def test_checkpoints_no_render_until_publish_and_atomic_retry(review_job, monkeypatch):
    client, root, base, manager = review_job
    assert not (root / "artifacts/glossary.locked.json").exists()
    assert manager.resume(root.parent, root.name).status == "waiting_review"
    assert not (root / "artifacts/glossary.locked.json").exists()
    approve(client, base, "source")
    finish_translation_review(client, root, base, manager)
    assert workflow.phase(root) == "script"
    assert not (root / "artifacts/tts_manifest.v2.json").exists()
    approve(client, base, "script")
    assert workflow.phase(root) == "audio"
    assert (root / "tts/mix.wav").exists()
    assert not list((root / "output").rglob("*.mp4"))
    flow = client.get(base + "/workflow").json()
    assert client.post(base + "/workflow/publish", json={"revision": "stale"}).status_code == 409
    response = client.post(base + "/workflow/publish", json={"revision": flow["revision"]})
    assert response.status_code == 202, response.text
    published = workflow.published(root)
    assert set(published["files"]) == {"video", "audio", "qa", "subtitles"}
    assert client.get(base + "/output").content == workflow.published_file(root, "video").read_bytes()
    old = {kind: client.get(base + suffix).content for kind, suffix in {"video": "/output", "audio": "/download/audio", "qa": "/qa", "subtitles": "/download/subtitles"}.items()}
    editor = client.get(base + "/editor").json()
    cue = editor["cues"][0]
    edit = {"cue_id": cue["cue_id"], "display_text": cue["display_text"] + " Đã sửa.", "spoken_text": cue["spoken_text"] + " Đã sửa."}
    saved = client.put(base + "/editor", json={"revision": editor["revision"], "cues": [edit]})
    assert saved.status_code == 200, saved.text
    assert manager.resume(root.parent, root.name).status == "waiting_review"
    from dubber.core.enums import StageName
    assert manager.resume(root.parent, root.name, from_stage=StageName.MIXING).status == "waiting_review"
    assert read_json(root / "job_state.json")["status"] == "waiting_review"
    assert client.post(base + "/editor/regenerate", json={"revision": saved.json()["revision"]}).status_code == 409
    approve(client, base, "script")
    assert workflow.published(root) == published
    assert client.get(base + "/workflow").json()["output_stale"]
    from dubber.providers.ffmpeg import FFmpegAdapter
    def failed_mux(*args, **kwargs):
        raise RuntimeError("export failed")
    monkeypatch.setattr(FFmpegAdapter, "mux_video_audio", failed_mux)
    flow = client.get(base + "/workflow").json()
    assert client.post(base + "/workflow/publish", json={"revision": flow["revision"]}).status_code == 202
    assert read_json(root / "job_state.json")["status"] == "failed"
    assert workflow.published(root) == published
    for kind, suffix in {"video": "/output", "audio": "/download/audio", "qa": "/qa", "subtitles": "/download/subtitles"}.items():
        assert client.get(base + suffix).content == old[kind]


def test_source_approval_moves_to_glossary_review(review_job):
    from dubber.core.io import write_json_atomic
    client, root, base, manager = review_job
    config = read_json(root / "config.resolved.json")
    config["glossary_review"] = True
    write_json_atomic(root / "config.resolved.json", config)
    approve(client, base, "source")
    assert workflow.phase(root) is None
    assert client.get(base).json()["review_kind"] == "glossary"


def test_publish_refuses_corrupt_audio_and_regeneration_repairs_it(review_job):
    client, root, base, manager = review_job
    approve(client, base, "source")
    finish_translation_review(client, root, base, manager)
    approve(client, base, "script")
    row = read_json(root / "artifacts/tts_manifest.v2.json")["segments"][0]
    (root / row["audio_path"]).write_bytes(b"corrupt")
    flow = client.get(base + "/workflow").json()
    response = client.post(base + "/workflow/publish", json={"revision": flow["revision"]})
    assert response.status_code == 409
    assert row["segment_id"] in response.json()["detail"]["cue_ids"]
    editor = client.get(base + "/editor").json()
    assert client.post(base + "/editor/regenerate", json={"revision": editor["revision"], "cue_ids": [row["segment_id"]]}).status_code == 202
    flow = client.get(base + "/workflow").json()
    assert client.post(base + "/workflow/publish", json={"revision": flow["revision"]}).status_code == 202
    assert workflow.published_file(root, "video").is_file()


def test_source_revision_raw_preserved_and_downstream_uses_edits(review_job):
    client, root, base, manager = review_job
    raw = (root / "artifacts/transcript.v1.json").read_bytes()
    data = client.get(base + "/source-script").json()
    segment = data["segments"][0]
    edit = {"revision": data["revision"], "segments": [{"segment_id": segment["segment_id"], "source_text": "This is a corrected introduction."}]}
    saved = client.put(base + "/source-script", json=edit)
    assert saved.status_code == 200, saved.text
    assert client.put(base + "/source-script", json=edit).status_code == 409
    assert (root / "artifacts/transcript.v1.json").read_bytes() == raw
    assert saved.json()["segments"][0]["source_text"] == "This is a corrected introduction."
    assert saved.json()["segments"][0]["words"] == []
    approve(client, base, "source")
    plan = read_json(root / "artifacts/source_sentences.v2.json")
    assert "corrected introduction" in plan["semantic_units"][0]["source_text"]
    assert client.put(base + "/source-script", json={**edit, "revision": saved.json()["revision"]}).status_code == 409


def test_shared_ownership_prevents_concurrent_cli_or_web_mutation(review_job):
    client, root, base, manager = review_job
    with job_lock(root):
        with pytest.raises(JobBusy):
            manager.resume(root.parent, root.name)
        data = client.get(base + "/source-script").json()
        assert client.put(base + "/source-script", json={"revision": data["revision"], "segments": [{"segment_id": data["segments"][0]["segment_id"], "source_text": "busy"}]}).status_code == 409


def test_pause_saves_tts_then_resumes_without_resynthesis(review_job, monkeypatch):
    client, root, base, manager = review_job
    approve(client, base, "source")
    finish_translation_review(client, root, base, manager)
    import dubber.pipeline.stages as stages
    original = stages.produce_mock_tts_segment
    calls = []
    def produce(**kwargs):
        row = original(**kwargs)
        calls.append(row["segment_id"])
        (root / ".pause-requested").touch()
        return row
    monkeypatch.setattr(stages, "produce_mock_tts_segment", produce)
    approve(client, base, "script")
    assert read_json(root / "job_state.json")["status"] == "paused"
    assert (root / "artifacts/tts_segments.v1.json").exists()
    count = len(calls)
    assert client.post(base + "/resume").status_code == 202
    assert len(calls) == count
    assert workflow.phase(root) == "audio"
    assert not workflow.published(root)


def test_display_only_edit_reuses_speech(review_job, monkeypatch):
    client, root, base, manager = review_job
    approve(client, base, "source")
    finish_translation_review(client, root, base, manager)
    approve(client, base, "script")
    import dubber.pipeline.stages as stages
    def no_tts(**kwargs):
        pytest.fail("Display-only edits must not synthesize speech")
    monkeypatch.setattr(stages, "produce_mock_tts_segment", no_tts)
    editor = client.get(base + "/editor").json()
    cue = editor["cues"][0]
    response = client.put(base + "/editor", json={"revision": editor["revision"], "cues": [{"cue_id": cue["cue_id"], "display_text": cue["display_text"] + " Phụ đề.", "spoken_text": cue["spoken_text"]}]})
    assert response.status_code == 200
    assert response.json()["stale_count"] == 0
    approve(client, base, "script")
    assert workflow.phase(root) == "audio"


@pytest.mark.parametrize("action", ["edit", "retry"])
def test_regeneration_manual_review_returns_to_script_approval(review_job, monkeypatch, action):
    from dubber.pipeline import job_manager
    from dubber.tts.interactive_review import TTSReviewRequest
    from dubber.tts.web_review import PersistentTTSReviewHandler

    client, root, base, manager = review_job
    approve(client, base, "source")
    finish_translation_review(client, root, base, manager)
    approve(client, base, "script")
    editor = client.get(base + "/editor").json()
    cue = editor["cues"][0]
    assert editor["revision"] == workflow.script_revision(root)

    def manual_failure(ctx, *args, **kwargs):
        cues = read_json(ctx.paths.artifact_path("dubbing_cues.v3.json"))["cues"]
        PersistentTTSReviewHandler().review_many([TTSReviewRequest(
            paths=ctx.paths, cue=cues[0], all_cues=cues,
            failed_row={"final_error": "tts_duration_exceeds_max_speedup"},
        )])

    with monkeypatch.context() as patch:
        patch.setattr(job_manager, "run_tts", manual_failure)
        response = client.post(base + "/editor/regenerate", json={
            "revision": editor["revision"], "cue_ids": [cue["cue_id"]],
        })
        assert response.status_code == 202, response.text
        assert client.get(base).json()["review_kind"] == "tts"
        assert manager.resume(root.parent, root.name).status == "waiting_review"

    review = client.get(base + "/tts-review").json()
    decision = {"review_id": review["review_id"], "cue_id": cue["cue_id"], "action": action}
    if action == "edit":
        decision.update(display_text=cue["display_text"], spoken_text=cue["spoken_text"] + " Đã sửa.")
    response = client.post(base + "/tts-review/decisions", json=decision)
    assert response.status_code == 202, response.text
    assert response.json()["resume_queued"]
    assert workflow.phase(root) == "script"
    assert client.get(base + "/editor").json()["editable"]
    assert client.get(base + "/editor").json()["revision"] == workflow.script_revision(root)
    assert manager.resume(root.parent, root.name).status == "waiting_review"

    approve(client, base, "script")
    assert workflow.phase(root) == "audio"
    assert client.get(base + "/editor").json()["stale_count"] == 0
    assert not workflow.published(root)
    flow = client.get(base + "/workflow").json()
    response = client.post(base + "/workflow/publish", json={"revision": flow["revision"]})
    assert response.status_code == 202, response.text
    assert workflow.published_file(root, "video").is_file()

# Video Dubber Runbook

## Glossary review

Symptom: job status is `waiting_review` and current stage is `glossary`.

Action:

1. Open `workspace/{job_id}/artifacts/glossary.draft.json`.
2. Review `terms[].original`, `terms[].vietnamese`, `spoken`, `display`, `forbidden`, and `protected`.
3. Save the reviewed file as `workspace/{job_id}/artifacts/glossary.locked.json` with `status: "locked"`.
4. Set `locked: true` on accepted terms. Do not remove protected terms unless you are intentionally disabling that domain guard.
5. Run `python3 cli.py resume --job {job_id}`.

Accept draft mechanically:

```bash
python3 - <<'PY'
import json
from pathlib import Path
job = Path("workspace/{job_id}")
draft = json.loads((job / "artifacts/glossary.draft.json").read_text(encoding="utf-8"))
draft["status"] = "locked"
for term in draft.get("terms", []):
    term["locked"] = True
(job / "artifacts/glossary.locked.json").write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
```

For batch-level glossary review, use `workspace/{batch_id}/artifacts/glossary.draft.json` and save `workspace/{batch_id}/artifacts/glossary.locked.json`, then run `python3 cli.py batch resume --batch {batch_id}`.

## High-risk cue review

Symptom: job status is `waiting_review` after translation, and `workspace/{job_id}/artifacts/review.required.json` exists.

Action:

1. Run `python3 cli.py review --workspace workspace --job {job_id}`.
2. Inspect each cue's `reason`, `risk_flags`, `source_text_raw`, `source_text_normalized`, `display_text`, `spoken_text`, and `protected_spans`.
3. Accept or edit each cue interactively.
4. The command writes `workspace/{job_id}/artifacts/review.locked.json`.
5. Run `python3 cli.py resume --job {job_id}`.

For a batch waiting on one or more job reviews, run `python3 cli.py batch review --workspace workspace --batch {batch_id}`. The command reviews only batch jobs currently marked `waiting_review`, writes each job's `review.locked.json`, and prints the matching `batch resume` command.

`review.locked.json` shape:

```json
{
  "schema_version": "1.0",
  "status": "locked",
  "cues": [
    {
      "cue_id": "cue_abc123",
      "review_overrides": {
        "source_text_normalized": "approved source text",
        "display_text": "subtitle text",
        "spoken_text": "tts text",
        "protected_spans": []
      }
    }
  ]
}
```

Accept all suggested review overrides mechanically:

```bash
python3 - <<'PY'
import json
from pathlib import Path
job = Path("workspace/{job_id}")
required = json.loads((job / "artifacts/review.required.json").read_text(encoding="utf-8"))
locked = {
    "schema_version": "1.0",
    "status": "locked",
    "cues": [
        {
            "cue_id": cue["cue_id"],
            "review_trigger_ids": cue.get("review_trigger_ids", []),
            "review_overrides": cue.get("review_overrides", {}),
        }
        for cue in required.get("cues", [])
    ],
}
(job / "artifacts/review.locked.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
```

Review notes:

- `source_normalization_review_required`: check technical terms and any deterministic/LLM source-normalization suggestions.
- `asr_timeline_review_required`: check text and timing if ASR timestamps were repaired or VAD produced over-long speech segments.
- `display_text` feeds subtitles; `spoken_text` feeds TTS. They may differ intentionally.
- Preserve protected spans and forbidden translations for technical notation.
- Timing overrides (`start_ms`, `end_ms`) should be rare and must not overlap adjacent cues.
- Prefer `resume` after creating lock files. Use `--from-stage` only when you intentionally invalidate that stage and downstream artifacts.
- Use `python3 cli.py resume --job {job_id} --dry-run` to inspect the start stage and cache behavior before changing artifacts. For batches, use `python3 cli.py batch resume --batch {batch_id} --dry-run`.

## Domain profile setup

Use a domain profile when a subject needs deterministic protected notation, glossary seeds, forbidden translations, or custom spoken forms for TTS.

Action:

1. Create `dubber/domain/{profile_id}.yaml` with `id`, `version`, `description`, `prompt_summary`, `glossary_seeds`, and `forbidden_translations`.
2. Wire the profile in `dubber/domain/profiles.py`. Unknown profile names fall back to `generic`; adding only a YAML file is not enough.
3. Add or update tests in `tests/unit/test_domain_profiles.py`.
4. Select it with `project.domain_profile` in config or `--domain-profile {profile_id}` on the CLI.
5. Run `pytest tests/unit/test_domain_profiles.py -q`.

For the full file template and CLI example, see `README.md` under "Domain And Domain Profile Files".

## Crash during TTS

Symptom: job status is `failed`, current stage is `tts`, and `last_error` contains a provider or simulated crash message.

Action:

1. Inspect `workspace/{job_id}/artifacts/tts_segments.v1.json`.
2. Confirm completed segments remain marked `completed`.
3. Run `python3 cli.py resume --job {job_id}` to recover the TTS stage and render output.

For long videos, a Web server may inherit a 1,024-file soft limit even when an interactive shell has a higher limit. Opening every cue in a single FFmpeg command can fail with `Too many open files`. Commentary assembly uses rebased groups of at most 32 inputs per FFmpeg process, retaining absolute cue timing and overlap mixing. Resume reuses completed TTS cues and up-to-date normalized WAV files; normalized cache files are published only after FFmpeg succeeds.

In Studio's reviewed workflow, resolve any pending TTS decisions, then approve the current script if edits invalidated its approval. After TTS completes, the audio-review checkpoint requires listening and explicitly selecting **Xuất bản video**; ordinary resume does not bypass approval.

## Corrupt artifact

Symptom: `python3 cli.py validate --job {job_id}` reports an invalid artifact such as `translated.v2`.

Action:

1. Identify the corrupt stage from the artifact name.
2. Rerun the stage, for example `python3 cli.py rerun --job {job_id} --stage translation`.
3. Run `python3 cli.py validate --job {job_id}` again.

## Segment-level TTS repair

Symptom: a single TTS segment failed or has bad audio.

Action:

1. Inspect `workspace/{job_id}/artifacts/tts_segments.v1.json`.
2. Run `python3 cli.py rerun-segment --job {job_id} --stage tts --segment seg_000001`.
3. Validate the job and preview the output.

## Web Studio

Start locally:

```bash
python3 cli.py web --workspace workspace --config config.local.yaml --host 127.0.0.1 --port 8080
```

For remote access and direct selection of videos already on the host:

```bash
python3 cli.py web --workspace workspace --host 0.0.0.0 --port 8091 \
  --config config.local.yaml \
  --trusted-dir /home/user/Videos
```

Repeat `--trusted-dir` for additional roots. The file browser returns only
supported videos and directories contained by those roots; traversal and
symlinks are rejected. Restrict externally bound ports with a firewall or VPN
because the Studio currently assumes a trusted network.

Use `/api/jobs` for history, `/api/sources` to browse trusted roots,
`/api/jobs/from-source` to start a host video, and
`/api/jobs/{job_id}/resume-plan` before queueing a resume.

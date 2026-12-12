# Video Dubber

### Reviewed dubbing workflow

New jobs created in Studio now stop at three human checkpoints:

1. **Source review** after ASR: listen and correct transcript text before glossary extraction or translation. Raw recognition output and segment timings remain unchanged. Corrected wording uses segment timing; original word alignment is not fabricated for edited text.
2. **Script review** after translation and any required QA review: approve subtitle text and spoken text before production TTS. Explicit draft previews send unapproved text to the configured provider and may incur charges. They do not approve or publish anything. Length estimates are informational and use the current voice's measured speech rate when available.
3. **Audio review** after synthesis: listen to individual cues or the complete speech preview, fix problematic lines, and explicitly publish the video. Regeneration in this workflow never renders MP4 automatically.

Editing spoken text invalidates that cue's speech; editing subtitle text reuses compatible speech. Both require script approval again. Automatic shortening produces a proposal for review instead of replacing approved text. Protected terms and mandatory semantic/audio checks still apply.

**Pause safely** stops new work and retains completed checkpoints. In-flight provider operations or FFmpeg may finish before the pause takes effect. Resume reads existing checkpoints; browser reloads only reconnect and never start a replacement generation.

Publishing creates an immutable revision containing video, mixed WAV, optional ASS and QA. Downloads use the last successfully published revision together, even while a newer draft is being edited or an export fails. Older jobs retain their existing behavior. CLI/batch defaults are unchanged; `dubber run --review-workflow ...` opts a CLI job into Studio's review checkpoints, and `dubber resume` respects them.

Workflow endpoints, in addition to the existing editor and resume APIs:

- `GET /api/jobs/{job_id}/workflow`
- `GET/PUT /api/jobs/{job_id}/source-script`
- `POST /api/jobs/{job_id}/workflow/approve/{source|script}` with the current workflow `revision`
- `POST /api/jobs/{job_id}/workflow/pause`
- `POST /api/jobs/{job_id}/workflow/publish` with the current audio-review `revision`
- `GET /api/jobs/{job_id}/editor/preview`

All content writes require the current revision and an idle job. Source updates contain `segments: [{segment_id, source_text}]`. Approvals, execution and publishing share a cross-process job lock with CLI execution. Revision conflicts or busy jobs return `409`.

Workflow regression checks use mock providers with real FFmpeg. Run `pytest -q`; the optional Chromium flow check is `STUDIO_URL=http://127.0.0.1:8098 STUDIO_VIDEO=/path/to/disposable.mp4 node tests/ui/check_review_workflow.cjs` with Playwright available. It creates a new mock job in the chosen local workspace. It does not establish real-provider transcription or speech quality.

CLI-first Vietnamese commentary dubbing pipeline for educational videos, lectures, podcasts, and explainer content.

The current implementation is a modular monolith with file-based jobs, manifest-tracked artifacts, checkpoint/resume, a mock provider mode for local end-to-end runs, OpenAI-compatible provider adapters, and a FastAPI monitor.

## Architecture Notes

- `JobManager` owns job lifecycle: create workspace, start, resume, rerun, and mark final job status.
- `StageContext` carries stage dependencies without making each stage know how jobs are constructed.
- Stage functions in `dubber/pipeline/stages.py` own stage behavior and artifact shapes.
- `StageArtifacts` owns artifact publication: atomic write, manifest record, manifest save, checkpoint update.
- TTS segment production lives in `dubber/tts/segment_producer.py` so full TTS runs and segment reruns share alignment behavior.

## Requirements

- Python 3.11+
- FFmpeg and ffprobe on PATH
- Python dependencies from `pyproject.toml`

Install locally:

```bash
python3 -m pip install -e .
```

## Configure Providers

Copy `.env.example` and set provider values for real ASR, LLM, and TTS services. The mock vertical slice does not require API keys. For local OpenAI-compatible services, copy the profile template to an ignored local config and keep secrets in environment variables.

```bash
cp .env.example .env
cp configs/profiles/local-openai-compatible.yaml config.local.yaml
```

`config.example.yaml` stays generic; `config.local.yaml` is intentionally ignored. Both support these provider sections:

- `asr_service`
- `llm_service`
- `tts_service`

## Provider Mode Status

`--provider-mode mock` is the supported local end-to-end mode and does not require API keys. `--provider-mode openai_compatible` builds the configured ASR, LLM, and TTS adapters and runs the same pipeline against those services when valid provider settings and credentials are supplied.

## Run A Mock End-To-End Job

```bash
dubber run --input samples/short_1min.mp4 --provider-mode mock --no-glossary-review
# or: python3 cli.py run --input samples/short_1min.mp4 --provider-mode mock --no-glossary-review
```

This creates a workspace under `workspace/{job_id}` and emits an output MP4 under `output/` inside that job workspace.

## Glossary Review Flow

```bash
python3 cli.py run --input lecture.mp4 --provider-mode mock --glossary-review
```

The job pauses with `waiting_review` and writes `workspace/<job_id>/artifacts/glossary.draft.json`.
Review the terms, then save `workspace/<job_id>/artifacts/glossary.locked.json`.
The locked file has the same glossary schema as the draft, but must use `status: "locked"`.
For accepted terms, set `locked: true`; keep protected terms protected.

Minimal shape:

```json
{
  "schema_version": "1.0",
  "domain": "mathematics",
  "domain_profile": "calculus",
  "status": "locked",
  "terms": [
    {
      "term_id": "protected_dr",
      "original": "dr",
      "vietnamese": "d r",
      "category": "calculus_notation",
      "confidence": 1.0,
      "locked": true,
      "protected": true,
      "spoken": "d r",
      "display": "dr",
      "forbidden": ["doctor", "bác sĩ", "tiến sĩ"],
      "source_segments": ["seg_000001"]
    }
  ]
}
```

To accept a glossary draft mechanically, run:

```bash
python3 - <<'PY'
import json
from pathlib import Path
job = Path("workspace/<job_id>")
draft = json.loads((job / "artifacts/glossary.draft.json").read_text(encoding="utf-8"))
draft["status"] = "locked"
for term in draft.get("terms", []):
    term["locked"] = True
(job / "artifacts/glossary.locked.json").write_text(
    json.dumps(draft, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY
```

Then resume:

```bash
dubber resume --job <job_id>
# or: python3 cli.py resume --job <job_id>
```

### High-Risk Cue Review Flow

After translation, the job may pause with `waiting_review` and write
`workspace/<job_id>/artifacts/review.required.json`. This is separate from glossary
review. It means a cue needs human approval before TTS because source normalization,
protected spans, or ASR/timeline risk flags could affect spoken audio.

Common reasons:

- `source_normalization_review_required`: verify `source_text_normalized`, especially technical notation and protected spans.
- `asr_timeline_review_required`: verify cue text/timing when ASR word timestamps were repaired or VAD produced over-long speech segments.

Create `workspace/<job_id>/artifacts/review.locked.json` with this shape:

```json
{
  "schema_version": "1.0",
  "status": "locked",
  "cues": [
    {
      "cue_id": "cue_abc123",
      "review_overrides": {
        "source_text_normalized": "original source text after approved normalization",
        "display_text": "Vietnamese subtitle text",
        "spoken_text": "Vietnamese text for TTS",
        "protected_spans": []
      }
    }
  ]
}
```

To accept all current review suggestions mechanically, run:

```bash
python3 - <<'PY'
import json
from pathlib import Path
job = Path("workspace/<job_id>")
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
(job / "artifacts/review.locked.json").write_text(
    json.dumps(locked, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
PY
```

Resume normally after locking review:

```bash
python3 cli.py resume --job <job_id> --workspace workspace
```

Important review rules:

- `display_text` is for subtitles; `spoken_text` is for TTS. Keep both intentional.
- Preserve `protected_spans`; for technical notation, `spoken` and `forbidden` matter for validation and TTS normalization.
- Only edit `start_ms`/`end_ms` when you are deliberately applying a safe timing override; keep intervals non-overlapping.
- If a job already finished ASR/translation, prefer `resume` over a fresh `run` to avoid repeating provider calls.
- For non-calculus videos, pass `--domain-profile generic` or a suitable profile so calculus protected-span rules do not dominate prompts.

## Domain And Domain Profile Files

`project.domain` is the broad subject label passed into glossary and translation prompts. `project.domain_profile` selects a deterministic profile used for protected notation, glossary seeds, forbidden translations, source normalization, translation validation, and TTS spoken-text normalization.

Current profile files live in `dubber/domain/`. Supported concrete profiles are:

- `dubber/domain/calculus.yaml`: `mathematics`, `math`, and `educational math` alias to it.
- `dubber/domain/ai_programming.yaml`: AI programming terminology spanning machine learning, deep learning, computer vision, and reinforcement learning. Common full names, hyphenated names, and acronyms such as `ai`, `ml`, `dl`, `cv`, and `rl` alias to it.

Any unknown domain/profile falls back to the built-in `generic` profile, which preserves names, symbols, units, formulas, and numbers but does not load a YAML file or add deterministic protected-span rules.

To create a new domain profile:

1. Add `dubber/domain/<profile_id>.yaml`.
2. Use this shape:

```yaml
id: physics
version: 1
description: Physics notation and terminology rules for translation and TTS.
prompt_summary: >
  Preserve physics symbols, units, formulas, and named laws. Keep notation
  spoken naturally for Vietnamese dubbing.
glossary_seeds:
  - original: F = ma
    vietnamese: F bằng m a
    category: formula
    spoken: F bằng m a
    display: F = ma
    forbidden: []
forbidden_translations:
  N: ["new"]
```

3. Wire the profile in `dubber/domain/profiles.py`:
   - add aliases to `_PROFILE_ALIASES`, for example `"physics": "physics"`;
   - add a loader similar to `_load_calculus_profile()`;
   - update `load_domain_profile()` so the requested `profile_id` returns that loader;
   - add deterministic `detect_protected_spans()` and `normalize_spoken_text()` rules only when the domain needs them.
4. Add tests in `tests/unit/test_domain_profiles.py` for profile loading, protected-span detection, glossary seeds, forbidden translations, and spoken normalization.
5. Select the profile in config or CLI:

```yaml
project:
  domain: physics
  domain_profile: physics
```

```bash
python3 cli.py run --input lecture.mp4 --domain physics --domain-profile physics
```

Validation checklist:

```bash
pytest tests/unit/test_domain_profiles.py -q
python3 cli.py run --input samples/short_1min.mp4 --provider-mode mock --domain physics --domain-profile physics --no-glossary-review
```

## Status And Validation

```bash
python3 cli.py jobs
python3 cli.py status --job <job_id>
python3 cli.py validate --job <job_id>
```

## Rerun Commands

```bash
python3 cli.py rerun --job <job_id> --stage translation
python3 cli.py rerun-segment --job <job_id> --stage tts --segment seg_000001
```

## Batch Processing

Process every supported video directly inside one directory (non-recursive):

```bash
dubber batch run --input-dir ./videos --workspace workspace --provider-mode mock --no-glossary-review
```

A batch is stored at `workspace/batch_<id>/` with `batch_state.json`,
`batch_manifest.json`, shared glossary files under `artifacts/`, and independent
job workspaces under `jobs/`. Inputs are sorted by filename and copied into each
job, so later resume operations do not depend on the source directory.

`runtime.max_parallel_jobs` controls the number of videos processed at once and
defaults to `1`. Each worker creates its own job manager and provider context.
One failed video does not stop the remaining videos; the final batch status is
`partial_failed` when completed and failed jobs coexist.

For a reviewed shared glossary:

```bash
dubber batch run --input-dir ./videos --glossary-review
# Review artifacts/glossary.draft.json and save artifacts/glossary.locked.json
dubber batch resume --batch batch_<id>
```

Inspect or validate a batch with:

```bash
dubber batch status --batch batch_<id>
dubber batch validate --batch batch_<id>
```

Use repeated `--job` options to resume selected jobs. With no `--job`, resume
selects every unfinished job. `--from-stage` forces invalidation of that stage
and all downstream job artifacts; without `--job` it applies to the whole
batch. Re-running ASR or an earlier stage never rebuilds the already locked
batch glossary.

## Checkpoints And Resume

`dubber resume --job <id>` finds the earliest incomplete stage or the first
stage whose manifest checksum is invalid. A completed, valid job is a no-op.
Use `--from-stage asr` (or another stage) to explicitly reset that stage and all
downstream artifacts while retaining valid upstream work.

ASR and TTS persist per-segment checkpoints. Glossary and translation persist a
checkpoint and response artifact after every provider block. Resume loads these
files, discards completed units whose referenced artifact is missing, and only
calls providers for the remaining units.

## Web Studio

```bash
dubber web --workspace workspace --config config.local.yaml --host 127.0.0.1 --port 8080

# Remote access with videos already stored on the host:
dubber web --workspace workspace --host 0.0.0.0 --port 8091 \
  --config config.local.yaml \
  --trusted-dir /home/user/Videos

# Repeat --trusted-dir to expose more than one video root.
```

The Studio only lists supported video files inside configured trusted roots.
Absolute paths, `..` traversal, hidden entries, and symlinks are rejected.
`VIDEO_DUBBER_TRUSTED_DIRS` may also provide an `os.pathsep`-separated list
of roots. Binding to `0.0.0.0` exposes job controls, so restrict the port with
a firewall or VPN when the host is not on a trusted network.

API endpoints additionally include:

- `GET /api/meta`
- `GET /api/provider-settings`
- `GET /api/sources?root_id=0&path=<relative-directory>`
- `POST /api/jobs/from-source`
- `POST /api/jobs/from-url`
- `POST /api/jobs`
- `GET /api/batches`
- `GET /api/batches/{batch_id}`
- `GET /api/jobs`
- `GET /api/jobs/{job_id}`
- `GET /api/jobs/{job_id}/resume-plan`
- `POST /api/jobs/{job_id}/resume`
- `GET /api/jobs/{job_id}/review`
- `PUT /api/jobs/{job_id}/review`
- `GET /api/jobs/{job_id}/qa`
- `GET /api/jobs/{job_id}/output`
- `WS /ws/jobs/{job_id}`

### YouTube input

In **Tạo job mới → Link YouTube**, paste a video URL (including `youtu.be`
and Shorts), choose the existing pipeline options, and submit. Studio downloads
one video on the server before starting the normal source/script/audio reviews.
Jobs remain `pending` during download; download failures appear as `failed`
with an error message. Temporary files are removed after success or failure.

Install [yt-dlp](https://github.com/yt-dlp/yt-dlp#installation), FFmpeg and a
supported JavaScript runtime on the server, with their executables in `PATH`.
The downloader enables Node.js in addition to yt-dlp's default runtimes.
For example, install/update yt-dlp with `pip install -U 'yt-dlp[default]'`.
Only individual public YouTube videos are supported; playlists, channels and
active/upcoming live streams are rejected. No browser cookies are loaded.
The input size limit is shared with uploads (`VIDEO_DUBBER_MAX_UPLOAD_BYTES`);
downloads time out after 60 minutes. Retrying a failed download requires a new job.

`POST /api/jobs/from-url` accepts JSON such as:

```json
{"url":"https://www.youtube.com/watch?v=jNQXAC9IVRw","provider_mode":"mock","glossary_review":false}
```

The same `domain` and `domain_profile` options as file-based jobs are accepted.
Mock mode still downloads the real video; it only mocks pipeline providers.

### Model and voice selection

The new-job form lets you choose ASR, LLM and TTS models and a TTS voice.
Model suggestions come from each configured provider's `GET /models`; model
names can also be entered manually for aliases not advertised by the server.
Voices come from the configured TTS server's `GET /voices`. The catalog groups
both `custom` and `cloned` under saved clones. **Tải lại danh sách** refreshes
the catalog. Use **Nghe thử** for a sample or **Nghe bản nháp** in Studio.

#### VieNeu v3 Turbo

Set `tts_service.base_url` to the service URL ending in `/v1` and choose the
model ID from `/models`. Set `tts_service.batch_size: 8` to try batching on
new jobs. The default of 1 keeps single synthesis. Only a matching model
advertising batching and a maximum batch size enables this path. Contiguous
compatible cues share a request, capped at 60 seconds of timeline windows.
An individual long cue uses single inference. HTTP 413 splits the group.
Invalid or missing audio falls back to single synthesis. Ambiguous indexes
fail the request. Quality checks and checkpoints remain per cue.

**Quản lý giọng tùy chỉnh** uses the optional `VIDEO_DUBBER_VOICE_ADMIN_KEY`
environment variable on the web backend. Use a separate random key over
HTTPS or loopback. Without it, enrollment, denoising and deletion are disabled.
The operator enters this key in the form. Only upload authorized 3–8 second
PCM16 WAV samples up to 4 MB. Enrollment persists the voice on the shared
server. Deletion affects all clients and may prevent regeneration of old jobs.
Duplicate name checks are best effort across concurrent clients.

- `GET /api/voices` lists voices. Send raw WAV with `X-Voice-Key` to
  `POST /api/voices/denoise` or `POST /api/voices?name=Mai&consent=true`.
  `DELETE /api/voices/{name}` requires the same header.
- `POST /api/tts/preview` accepts JSON with `text` and optional `model`,
  `voice`, `job_id`, `speech` and `stream`. Default output is WAV. Streaming
  returns 24 kHz mono PCM16. Preview does not publish or checkpoint audio.
- Each editor cue supports a `speech` object with optional `speaker`, `voice`,
  `phoneme_dict` and `emotion`. Studio can assign a voice to selected cues
  and replace spoken terms across existing cues. IPA and experimental emotion
  cues require VieNeu support. Only the inference input receives emotion tags.
- `GET` and `PUT` on `/api/jobs/{id}/speakers` and
  `/api/jobs/{id}/pronunciations` use the editor revision and a `cues` map.
  Values are speaker/voice pairs or word-to-IPA maps respectively. PUT
  replaces that setting for each supplied cue. Send an empty map for a cue
  to clear it. Reload after 409. The editor returns effective `speech` and
  explicit `speech_override` separately. Send only overrides in cue edits.
- `PUT /api/jobs/{id}/editor` also accepts `defaults` alongside `revision`
  and `cues` (use an empty list for a defaults-only edit). Supply the complete
  map, for example `{"speakers":{"Host":"adam_bua"},"phoneme_dict":{"AI":"ai"}}`.
  The speaker maps to an exact catalog ID. A cue override wins over its
  speaker mapping, then the job voice applies. For pronunciation, cue IPA
  overrides job IPA and domain profile YAML `phoneme_dict` entries.
  Studio applies matching job terms to future lines too. Defaults changes
  require script approval again. Timing-only edits can reuse compatible raw
  audio while rerunning validation and alignment.
- Preview uses the selected model's advertised formats. HTTP 415 permits WAV
  fallback. A 429 pauses preview retries for the advertised Retry-After.
  If a VieNeu voice is missing, select an exact ID before retrying.
- `GET /api/jobs/{id}/tts-metrics` summarizes the current manifest, including
  audio duration, retries and cues whose final attempt used batch audio.

All three input APIs accept optional `asr_model`, `llm_model`, `tts_model` and
`tts_voice` fields (JSON for trusted files/URLs, query parameters for uploads).
Omitted fields retain the server configuration. Choices apply to the new job
and are persisted in its resolved snapshot, so resume retains them even when
the defaults change. Existing jobs and the server YAML are unchanged.

`GET /api/provider-settings` returns defaults, model suggestions, voices and
per-catalog errors. Provider credentials stay on the backend and are never
returned to the browser. If a catalog is offline, the form reports it and
retains the current selections; it does not switch to another voice.

### Studio editor

The Studio uses a dark editing workspace with source/dubbed video switching,
cue selection and a timeline. Source media supports byte-range seeking. Existing
glossary, translation and TTS review actions remain available before completion.

The timeline has zoom in/out (1–128×), horizontal scrolling and a fit-to-window
button. When zoomed, the mouse wheel pans horizontally; trackpad and keyboard
scrolling also work. At the timeline edges, the wheel scrolls the page normally.
Zoom is retained while polling. Cues whose aligned audio overflows its
window are highlighted in red in the timeline, cue list and active editor, with
the overflow duration shown even when a draft or stale audio is present.
Raw synthesis duration and estimated script length do not trigger this highlight.

While a job waits for manual TTS review, other cues can still be edited and
saved in Studio, including cues whose speech overflows. Cues belonging to the
active review are edited through the review decisions instead; the editor
links to that review. Saving other cues preserves pending decisions, and
regeneration stays blocked until the review is resolved.

After a job completes, edit subtitle text and spoken text independently. **Lưu
lời sửa** saves overrides to the job workspace; it does not change existing audio.
**Tạo lại phần đã sửa** regenerates changed/selected cues, reuses compatible audio
for the remaining cues, and remixes the video once. The previous completed video
remains available until the new render is published. A TTS failure can still pause
for manual review. Unsaved browser drafts survive cue switches within that tab;
save them before closing the page.

The editor also provides QA summaries, cue warning filters and downloads for
the existing final WAV and ASS sidecar (when subtitles were enabled). It does
not create a new subtitle/audio format or install another model engine.

Additional endpoints:

- `GET /api/jobs/{job_id}/editor`
- `PUT /api/jobs/{job_id}/editor` — revision-checked cue edits
- `POST /api/jobs/{job_id}/editor/regenerate` — selected or changed cues
- `GET|HEAD /api/jobs/{job_id}/source`
- `GET /api/jobs/{job_id}/editor/audio/{cue_id}`
- `GET /api/jobs/{job_id}/download/{audio|subtitles}`

The editor takes interaction cues from [VoiceStudio's dubbing workspace](https://github.com/debpalash/VoiceStudio/blob/main/docs/electron-dubbing.md), while retaining this project's provider, glossary and checkpoint contracts.

## Test

```bash
pytest -q
```

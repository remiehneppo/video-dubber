# PRD: Video Dubber V2 — Isochronous Pipeline & Dubbing Workstation

Status: completed
Branch: `feat/video-dubber-v2`

## 1. Overview
Upgrade Video Dubber to Version 2 across both the core ASR/Cue/Translation/TTS/DSP pipeline and the Web Studio editing workstation while preserving full backward compatibility with existing job workspaces, manifests, and automated tests.

## 2. Core Objectives
1. **ASR Word-Timestamp Calibration (`01-asr-word-timestamp-calibration.md`)**:
   - Clamp anomalously stretched Whisper word timestamps against acoustic speech energy (10ms RMS windows) or character-rate bounds so leading/trailing silence does not inflate cue windows.
2. **Dynamic Programming Cue Planner & Vietnamese Syllable Budget (`02-dp-cue-planner-and-syllable-budget.md`)**:
   - Replace greedy cue packing with a Dynamic Programming optimal partition over semantic units that penalizes orphaned short tail cues and attaches `available_silence_ms`, `effective_window_ms`, `target_syllables`, and `max_syllables` to every dubbing cue.
3. **Isochronous Translation & Pre-TTS Syllable Compression (`03-isochronous-translation-syllable-gate.md`)**:
   - Pass syllable budget metadata into translation target payloads and prompts, and upgrade Vietnamese phrase compression to respect syllable budgets while preserving locked glossary terms and protected spans.
4. **Rubber Band R3 Aligner, Micro-Pause Compaction & NumPy Track Mixer (`04-rubberband-aligner-and-numpy-mixer.md`)**:
   - Compact internal micro-pauses before resorting to time-stretch.
   - Use FFmpeg `rubberband` (`formant=preserved:transients=crisp:window=short`) when available with automatic fallback to `atempo`.
   - Assemble and normalize commentary tracks in-memory with NumPy (Active-Speech RMS + 8ms cosine fades + soft peak limiter) with fallback to FFmpeg when custom adapters or non-standard WAVs are used.
5. **Studio V2 Backend APIs (`05-studio-v2-backend-apis.md`)**:
   - Expose waveform peak extraction (`GET /api/jobs/{job_id}/editor/peaks`), cue timing edits (`start_ms`, `end_ms` in `PUT /api/jobs/{job_id}/editor`), 1-click intelligent Vietnamese shortening (`POST /api/jobs/{job_id}/editor/shorten`), and live syllable/pacing metadata on editor payloads.
6. **Studio V2 Frontend Workstation (`06-studio-v2-frontend-workstation.md`)**:
   - Render a Dual-Layer Waveform Canvas inside `#studio-timeline`, interactive cue boundary adjustment & keyboard shortcuts, a real-time Vietnamese Syllable & Pacing Meter (`#studio-pacing-meter`), 1-click AI shorten button (`#studio-ai-shorten`), and WebAudio-synced video+TTS preview with live subtitle overlay (`#studio-subtitle-overlay`).

## 3. Issue Index
- `issues/01-asr-word-timestamp-calibration.md`
- `issues/02-dp-cue-planner-and-syllable-budget.md`
- `issues/03-isochronous-translation-syllable-gate.md`
- `issues/04-rubberband-aligner-and-numpy-mixer.md`
- `issues/05-studio-v2-backend-apis.md`
- `issues/06-studio-v2-frontend-workstation.md`

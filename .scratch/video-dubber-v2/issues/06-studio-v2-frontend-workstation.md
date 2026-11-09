# 06: Studio V2 Frontend Workstation (Waveform Canvas, Live Pacing Meter, Synced Preview & Shortcuts)

Status: done

## Objective
Upgrade the Web Studio frontend (`web/static/studio.js` and `web/static/studio.css`) into a V2 Dubbing Workstation while maintaining 100% compatibility with existing Playwright and API contracts.

## Scope
- `web/static/studio.js`
- `web/static/studio.css`
- `tests/ui/check_studio_timeline.cjs`

## Requirements
1. **Waveform Canvas in `#studio-timeline`**:
   - Render `<canvas id="studio-waveform-canvas">` inside `#studio-timeline` behind the `button[data-seek]` cue blocks using peaks fetched from `/api/jobs/{job_id}/editor/peaks` (with synthetic fallback if offline/404).
2. **Live Syllable & Pacing Meter (`#studio-pacing-meter`)**:
   - Display real-time syllable count, syllable budget (`syllables / max_syllables`), syllables/sec, and predicted stretch ratio with status badge (`optimal` / `stretched` / `overflow`) as the user types in `#studio-spoken` or `#studio-display`.
   - Provide a toggle `#studio-sync-text` to optionally mirror edits from `#studio-display` into `#studio-spoken`, and a `✨ Rút gọn thông minh` button (`#studio-ai-shorten`) calling `POST /api/jobs/{job_id}/editor/shorten`.
3. **Interactive Timing Controls & Drag Handles**:
   - Allow adjusting cue `start_ms` / `end_ms` via drag handles on the active timeline cue block or via fine-tune buttons (`-50ms` / `+50ms`) and keyboard shortcuts (`Alt+[` / `Alt+]`).
4. **Synced Video + TTS Preview & Live Subtitle Overlay**:
   - Render `#studio-subtitle-overlay` over the video player showing the active cue's `display_text` during playback.
   - Add `#studio-listen-sync` ("Nghe khớp hình") to play the source video with ducked original volume alongside the active cue's TTS audio starting at `cue.start_ms`.
5. **Keyboard Shortcuts**:
   - `Alt+ArrowDown` / `Alt+ArrowUp` to navigate cues, `Ctrl+Space` to play synced cue preview.

## Acceptance Criteria
- `node tests/ui/check_studio_timeline.cjs` passes all existing and new V2 assertions with zero console/page errors across desktop, tablet, and mobile viewports.

## Comments
- Added Dual-Layer Waveform Canvas (`#studio-waveform-canvas`) inside `#studio-timeline`.
- Added Live Syllable & Pacing Meter (`#studio-pacing-meter`) with live calculation of syllables, speed ratio, and badge indicators.
- Added 1-Click AI Shorten (`#studio-ai-shorten`) communicating with `POST /api/jobs/{job_id}/editor/shorten`.
- Added interactive timing controls (`#studio-time-start`, `#studio-time-end`, `#studio-shift-left`, `#studio-shift-right`) and keyboard shortcuts (`Alt+ArrowDown`, `Alt+ArrowUp`, `Alt+[`, `Alt+]`).
- Added `#studio-subtitle-overlay` and `#studio-listen-sync` ("▶ Khớp video").
- Verified with `node tests/ui/check_studio_timeline.cjs` via Playwright and Chrome across desktop, tablet, and mobile viewports with 0 errors.


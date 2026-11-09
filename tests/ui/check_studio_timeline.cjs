// Run with playwright-core on NODE_PATH and STUDIO_URL pointing at a local Studio.
// API fixtures stay in the browser; this check never changes real jobs.
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");

(async () => {
  const base = process.env.STUDIO_URL || "http://127.0.0.1:8099";
  const browser = await chromium.launch({headless: true, ...(process.env.CHROME_PATH ? {executablePath: process.env.CHROME_PATH} : {})});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1050}});
    const errors = [];
    let ttsReviewPending = false;
    page.on("pageerror", error => errors.push(error.message));
    const job = {job_id: "job_timeline", video_name: "Timeline fixture", status: "completed", stages: {}, updated_at: "2026-10-27T00:00:00Z", has_output: false};
    const cues = [
      {cue_id: "cue_overflow", start_ms: 0, end_ms: 2000, overflow_ms: 750, stale: true},
      {cue_id: "cue_short", start_ms: 2000, end_ms: 2100, overflow_ms: 0},
      {cue_id: "cue_estimate", start_ms: 2100, end_ms: 2200, overflow_ms: 0, fit_warning: true},
      {cue_id: "cue_last", start_ms: 300000, end_ms: 302000, overflow_ms: 0},
    ].map(cue => ({source_text: `Source ${cue.cue_id}`, display_text: `Phụ đề ${cue.cue_id}`, spoken_text: `Lời đọc ${cue.cue_id}`, has_audio: true, tts_duration_ms: 3000, warnings: [], risk_flags: [], ...cue}));
    await page.route("**/api/**", async route => {
      const path = new URL(route.request().url()).pathname;
      assert.equal(route.request().method(), "GET", "This check must not write jobs");
      const responses = {
        "/api/meta": {trusted_dirs: [], stages: [], max_upload_bytes: 1000000},
        "/api/jobs": {jobs: [job]},
        "/api/batches": {batches: []},
        "/api/jobs/job_timeline": job,
        "/api/jobs/job_timeline/editor": {job_id: job.job_id, revision: "fixture", cues, editable: true, tts_review_pending: ttsReviewPending, provider_mode: "mock", stale_count: 1, downloads: {}, output_revision: "0", workflow: {enabled: false}},
        "/api/jobs/job_timeline/workflow": {enabled: false},
      };
      await route.fulfill({status: Object.hasOwn(responses, path) ? 200 : 404, json: responses[path] || {detail: "Fixture media is not loaded"}});
    });
    await page.goto(`${base}/#jobs/${job.job_id}`);
    await page.locator("#studio-cues .studio-cue").first().waitFor();
    const timeline = page.locator("#studio-timeline");
    const viewport = page.locator("#studio-timeline-scroll");
    const short = page.locator('[data-seek="cue_short"]');
    assert.equal(await timeline.locator("button.overflow").count(), 1);
    assert.equal(await page.locator(".studio-cue.overflow").count(), 1);
    assert.match(await page.locator(".studio-overflow-badge").innerText(), /0\.75 s/);
    assert(await page.locator("#studio-timing-warning").isVisible());
    assert.match(await page.locator("#studio-timing-warning").innerText(), /audio cũ/);
    assert.match(await page.locator("#studio-quality").textContent(), /Giọng tràn khung/);
    cues[0].stale = false;
    await page.evaluate(() => loadJob("job_timeline", false, true));
    await page.locator("#studio-display").fill("Nháp chỉ sửa phụ đề");
    assert.doesNotMatch(await page.locator("#studio-timing-warning").innerText(), /audio cũ/);
    await page.locator("#studio-spoken").fill("Nháp lời đọc đang chỉnh");
    assert.match(await page.locator("#studio-timing-warning").innerText(), /audio cũ/);
    assert(await page.locator(".studio-cue.overflow .studio-overflow-badge").isVisible());
    assert.match(await page.locator(".studio-cue.overflow").innerText(), /Nháp chưa lưu/);

    ttsReviewPending = true;
    job.status = "waiting_review";
    job.review_kind = "tts";
    job.stages.tts = {status: "waiting_review"};
    cues.push({...cues[3], cue_id: "cue_review_locked", start_ms: 400000, end_ms: 402000, editable: false});
    await page.evaluate(() => loadJob("job_timeline", false, true));
    assert(await page.locator("#studio-regenerate").isDisabled(), "Do not regenerate while manual TTS review is pending");
    assert(await page.locator("#studio-spoken").isEnabled(), "Completed overflow cue should remain editable");
    await page.locator('[data-cue="cue_review_locked"]').click();
    assert(await page.locator("#studio-spoken").isDisabled());
    assert(await page.locator("#studio-display").isDisabled());
    assert(await page.locator("#studio-open-review").isVisible());
    assert.match(await page.locator("#studio-open-review").getAttribute("href"), /job_timeline\/review$/);
    await page.locator('[data-cue="cue_overflow"]').click();
    assert(await page.locator("#studio-spoken").isEnabled());
    assert(await page.locator("#studio-save").isEnabled());
    assert.equal(await page.locator("#studio-spoken").inputValue(), "Nháp lời đọc đang chỉnh");
    ttsReviewPending = false;
    job.status = "completed";
    delete job.review_kind;
    delete job.stages.tts;
    cues.pop();
    await page.evaluate(() => loadJob("job_timeline", false, true));

    const initialWidth = await short.evaluate(button => button.getBoundingClientRect().width);
    for (let i = 0; i < 7; i++) await page.getByRole("button", {name: "Phóng to timeline", exact: true}).click();
    assert.equal(await page.locator("#studio-zoom-level").innerText(), "128×");
    assert(await page.locator("#studio-zoom-in").isDisabled());
    assert(await short.evaluate(button => button.getBoundingClientRect().width) > initialWidth * 5);
    assert(await viewport.evaluate(element => element.scrollWidth > element.clientWidth));
    await viewport.hover();
    const beforeWheel = await viewport.evaluate(element => element.scrollLeft);
    await page.mouse.wheel(0, 300);
    await page.waitForTimeout(200);
    const afterWheel = await viewport.evaluate(element => element.scrollLeft);
    assert(afterWheel > beforeWheel + 100, `Mouse wheel did not scroll zoomed timeline: ${beforeWheel} -> ${afterWheel}`);
    await viewport.hover();
    const beforeNative = await viewport.evaluate(element => element.scrollLeft);
    await page.mouse.wheel(300, 0);
    await page.waitForTimeout(200);
    const afterNative = await viewport.evaluate(element => element.scrollLeft);
    assert(afterNative > beforeNative + 100, "Native horizontal scrolling must still work");
    await page.evaluate(() => loadJob("job_timeline", false, true));
    assert.equal(await viewport.evaluate(element => element.scrollLeft), afterNative);
    await viewport.hover();
    await page.mouse.wheel(0, -300);
    await page.waitForTimeout(200);
    assert(await viewport.evaluate(element => element.scrollLeft) < afterNative - 100, "Mouse wheel must scroll back too");
    await viewport.focus();
    const beforeKey = await viewport.evaluate(element => element.scrollLeft);
    await page.keyboard.press("ArrowRight");
    await page.waitForTimeout(200);
    assert(await viewport.evaluate(element => element.scrollLeft) > beforeKey, "Keyboard scrolling must still work");
    assert.equal(await viewport.evaluate(element => {
      const event = new WheelEvent("wheel", {deltaY: 100, ctrlKey: true, bubbles: true, cancelable: true});
      element.dispatchEvent(event);
      return event.defaultPrevented;
    }), false, "Do not intercept browser pinch zoom");
    await viewport.evaluate(element => { element.scrollLeft = element.scrollWidth; });
    await page.evaluate(() => window.scrollTo(0, 0));
    await viewport.hover();
    const rightEdge = await viewport.evaluate(element => element.scrollLeft);
    const pageAtEdge = await page.evaluate(() => window.scrollY);
    await page.mouse.wheel(0, 200);
    await page.waitForTimeout(200);
    assert.equal(await viewport.evaluate(element => element.scrollLeft), rightEdge);
    assert(await page.evaluate(() => window.scrollY) > pageAtEdge, "Timeline edge must not trap page scrolling");
    await short.click();
    assert.equal(await page.locator("#studio-spoken").inputValue(), "Lời đọc cue_short");
    assert.equal(await short.getAttribute("aria-current"), "true");
    assert(await page.locator("#studio-timing-warning").isHidden());
    assert.equal(await page.locator("#studio-cues .studio-cue.active.overflow").count(), 0);
    assert.equal(await page.locator('[data-seek="cue_estimate"].overflow').count(), 0);

    await short.focus();
    const scroll = await viewport.evaluate(element => element.scrollLeft);
    await page.evaluate(() => loadJob("job_timeline", false, true));
    assert.equal(await page.locator("#studio-zoom-level").innerText(), "128×");
    assert(Math.abs(await viewport.evaluate(element => element.scrollLeft) - scroll) <= 2);
    assert.equal(await page.evaluate(() => document.activeElement.dataset.seek), "cue_short");
    await page.locator("#studio-filter").selectOption("warning");
    assert.equal(await page.locator("#studio-cues .studio-cue").count(), 1);
    await page.locator('[data-cue="cue_overflow"]').click();
    assert.equal(await page.locator("#studio-spoken").inputValue(), "Nháp lời đọc đang chỉnh");
    assert(await page.locator("#studio-timing-warning").isVisible());

    await page.getByRole("button", {name: "Vừa khung", exact: true}).click();
    assert.equal(await page.locator("#studio-zoom-level").innerText(), "1×");
    await page.screenshot({path: "/tmp/video-dubber-timeline-desktop.png", fullPage: true});
    assert.equal(await viewport.evaluate(element => element.scrollLeft), 0);
    assert(await page.locator("#studio-zoom-out").isDisabled());
    await page.evaluate(() => window.scrollTo(0, 0));
    await viewport.hover();
    const beforePageScroll = await page.evaluate(() => window.scrollY);
    await page.mouse.wheel(0, 200);
    await page.waitForTimeout(200);
    assert(await page.evaluate(() => window.scrollY) > beforePageScroll, "Fit-to-window must not trap page scrolling");
    assert.equal(await viewport.evaluate(element => element.scrollLeft), 0);
    await page.locator("#studio-zoom-in").click();
    await page.locator("#studio-zoom-out").click();
    assert.equal(await page.locator("#studio-zoom-level").innerText(), "1×");
    for (const width of [1024, 390]) {
      await page.setViewportSize({width, height: 900});
      await page.locator("#studio-zoom-in").click();
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `Horizontal overflow at ${width}`);
    }
    await page.screenshot({path: "/tmp/video-dubber-timeline-mobile.png", fullPage: true});
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({checks: "zoom 1–128×, mouse wheel, native horizontal + keyboard scrolling, fit/page scrolling, short-cue selection, polling/focus, overflow + stale/drafts, warning filter, 3 viewports", errors}));
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});

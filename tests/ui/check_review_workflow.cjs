const assert = require("node:assert/strict");
const fs = require("node:fs");
let chromium; try { ({ chromium } = require("playwright")); } catch { ({ chromium } = require("playwright-core")); }
const base = process.env.STUDIO_URL || "http://127.0.0.1:8098";

(async () => {
  assert(process.env.STUDIO_VIDEO, "Set STUDIO_VIDEO to a disposable local video fixture");
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROME_PATH});
  const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  try {
    const created = await page.request.post(`${base}/api/jobs?filename=workflow-check.mp4&provider_mode=mock&glossary_review=false`, {headers: {"content-type": "video/mp4"}, data: fs.readFileSync(process.env.STUDIO_VIDEO)});
    assert.equal(created.status(), 202);
    const {job_id} = await created.json();
    const api = `${base}/api/jobs/${job_id}`;
    async function phase(wanted) {
      for (let i = 0; i < 120; i++) {
        const response = await page.request.get(`${api}/workflow`);
        const data = await response.json();
        if (data.phase === wanted && data.status === "waiting_review") return data;
        if (data.status === "failed") throw new Error(JSON.stringify(await (await page.request.get(api)).json()));
        await page.waitForTimeout(250);
      }
      throw new Error(`Timed out waiting for ${wanted}`);
    }
    await phase("source");
    await page.goto(`${base}/#jobs/${job_id}`);
    await page.getByRole("button", {name: "Chốt lời gốc và dịch", exact: true}).waitFor();
    assert(await page.locator("[data-source]").count() > 0);
    assert.equal((await page.request.get(`${api}/output`)).status(), 404);
    await page.getByRole("button", {name: "Chốt lời gốc và dịch", exact: true}).click();
    await phase("script");
    await page.getByRole("button", {name: "Chốt lời và tạo giọng", exact: true}).waitFor();
    const editor = await (await page.request.get(`${api}/editor`)).json();
    assert(editor.cues.every(c => !c.has_audio));
    // Unsaved draft must be auto-saved by the approve button instead of blocking it.
    await page.locator("#studio-spoken").fill(editor.cues[0].spoken_text + " Nháp.");
    await page.getByRole("button", {name: "Chốt lời và tạo giọng", exact: true}).click();
    await phase("audio");
    await page.getByRole("button", {name: "Xuất bản video", exact: true}).waitFor();
    assert.equal((await page.request.get(`${api}/output`)).status(), 404);
    assert.equal((await page.request.get(`${api}/editor/preview`)).status(), 200);
    await page.screenshot({path: "/tmp/video-dubber-workflow-audio.png", fullPage: true});
    // Polling must leave the audio element mounted so a long preview can keep playing.
    await page.locator('#review-workflow audio').evaluate(audio => audio.dataset.check = "same-element");
    await page.waitForTimeout(4000);
    assert.equal(await page.locator('#review-workflow audio').getAttribute("data-check"), "same-element");
    await page.getByRole("button", {name: "Xuất bản video", exact: true}).click();
    for (let i = 0; i < 120; i++) {
      const job = await (await page.request.get(api)).json();
      if (job.status === "completed") break;
      assert.notEqual(job.status, "failed", JSON.stringify(job));
      assert(i < 119, "Timed out waiting for export");
      await page.waitForTimeout(250);
    }
    const output = await page.request.get(`${api}/output`);
    assert.equal(output.status(), 200, JSON.stringify({body: output.status() === 404 ? await output.text() : "", job: await (await page.request.get(api)).json(), workflow: await (await page.request.get(`${api}/workflow`)).json()}));
    assert.equal((await page.request.get(`${api}/download/audio`)).status(), 200);
    await page.reload();
    await page.getByRole("button", {name: "Xuất bản video", exact: true}).waitFor();
    await page.locator("#studio-spoken").fill(editor.cues[0].spoken_text + " Bản chỉnh.");
    await page.locator("#studio-save").click();
    await phase("script");
    await page.getByRole("button", {name: "Chốt lời và tạo giọng", exact: true}).waitFor();
    assert(await page.getByText("Bản đang chỉnh chưa được xuất.", {exact:false}).isVisible());
    for (const width of [1024, 390]) {
      await page.setViewportSize({width, height: 900});
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `Horizontal overflow at ${width}`);
    }
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({job_id, checks: "source → script → audio → publish → edit, reload, polling, 3 viewports", errors}));
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});

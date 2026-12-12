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
    page.on("pageerror", error => errors.push(error.message));
    const job = {job_id:"speech", status:"completed", stages:{}, video_name:"Speech", has_output:false};
    const cue = {cue_id:"a", start_ms:0, end_ms:3000, source_text:"Hello", display_text:"Xin chào",
      spoken_text:"Xin chào", editable:true, estimated_duration_ms:1000, speech:{}};
    const editor = {job_id:"speech", revision:"1", editable:true, provider_mode:"openai_compatible",
      tts_model:"custom-alias", cues:[cue], downloads:{}, workflow:{enabled:false}};
    let release, previews = 0;
    const saving = new Promise(resolve => release = resolve);
    await page.route("**/api/**", async route => {
      const req = route.request(), path = new URL(req.url()).pathname;
      if (path === "/api/tts/preview") {
        previews++;
        assert(req.postDataJSON().stream);
        return route.fulfill({status:429, headers:{"Retry-After":"7"}, json:{detail:"Busy"}});
      }
      if (path === "/api/jobs/speech/editor" && req.method() === "PUT") {
        await saving;
        cue.speech = cue.speech_override = req.postDataJSON().cues[0].speech;
        editor.revision = "2";
      }
      const fixtures = {
        "/api/meta":{trusted_dirs:[],stages:[]}, "/api/jobs":{jobs:[job]}, "/api/batches":{batches:[]},
        "/api/jobs/speech":job, "/api/jobs/speech/editor":editor, "/api/jobs/speech/workflow":editor.workflow,
        "/api/provider-settings":{voices:[],tts_capabilities:{"custom-alias":{
          capabilities:{streaming:true,emotion_cues:true},sample_rates:[24000]}}},
      };
      return route.fulfill({status:fixtures[path] ? 200 : 404, json:fixtures[path] || {}});
    });
    await page.goto(base+"/#jobs/speech");
    await page.locator("#studio-fields summary").first().click();
    const emotion = page.locator("#cue-emotion");
    await emotion.selectOption("[cười]");
    assert(await page.locator("#cue-voice").isHidden());
    assert(await page.locator("#pron-ipa").evaluate(e => e.parentElement.hidden));
    await page.locator("#studio-preview").click();
    await page.getByText(/Thử lại sau 7/).waitFor();
    assert.equal(previews, 1);
    await page.locator("#studio-save").click();
    assert(await emotion.isDisabled());
    await emotion.evaluate(e => {e.value = "[thở dài]"; e.dispatchEvent(new Event("change"));});
    release();
    await page.waitForFunction(() => !document.querySelector("#cue-emotion").disabled);
    assert.equal(await emotion.inputValue(), "[thở dài]");
    assert.equal(cue.speech.emotion, "[cười]");
    assert.deepEqual(errors, []);
    console.log("PASS: capabilities, preview 429, late draft");
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});

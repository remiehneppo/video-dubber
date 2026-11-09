// Run with playwright-core on NODE_PATH and STUDIO_URL pointing at a local Studio.
// All API requests are intercepted; no real jobs or voices are changed.
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");

(async () => {
  const base = process.env.STUDIO_URL || "http://127.0.0.1:8099";
  const browser = await chromium.launch({headless:true, ...(process.env.CHROME_PATH ? {executablePath:process.env.CHROME_PATH} : {})});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1050}});
    const errors = [], submitted = [];
    let catalogOffline = false;
    page.on("pageerror", error => errors.push(error.message));
    const defaults = {asr_model:"asr-default", llm_model:"llm-default", tts_model:"tts-default", tts_voice:"CDY"};
    const voices = [
      {id:"Minh Đức", name:"Minh Đức", source:"preset", description:"Giọng có sẵn"},
      {id:"CDY", name:"CDY", source:"cloned", description:"Cloned voice"},
      {id:"NSMaleDeep", name:"NSMaleDeep", source:"cloned", description:"Cloned voice"},
    ];
    await page.route("**/api/**", async route => {
      const request = route.request(), url = new URL(request.url()), path = url.pathname;
      if (request.method() === "POST") {
        const payload = path === "/api/jobs" ? Object.fromEntries(url.searchParams) : request.postDataJSON();
        submitted.push({path, payload});
        return route.fulfill({status:202, json:{job_id:`job_choices_${submitted.length}`, status:"queued"}});
      }
      const responses = {
        "/api/meta": {trusted_dirs:[{id:0,name:"Fixture videos"}], stages:[], max_upload_bytes:1000000},
        "/api/jobs": {jobs:[]}, "/api/batches": {batches:[]},
        "/api/sources": {root_id:0,path:"",parent:null,entries:[{type:"video",name:"lesson.mp4",path:"lesson.mp4",size:100}]},
        "/api/provider-settings": {defaults, models:{asr:["asr-default","asr-chosen"],llm:["llm-default","llm-chosen"],tts:["tts-default","tts-chosen"]}, voices:catalogOffline ? [] : voices, errors:catalogOffline ? {tts_voices:"Không kết nối được server"} : {}},
      };
      let data = responses[path];
      const match = path.match(/^\/api\/jobs\/(job_choices_\d+)(\/.*)?$/);
      if (match) {
        data = match[2] === "/editor" ? {job_id:match[1],revision:"fixture",cues:[],editable:false,downloads:{},workflow:{enabled:false}}
          : match[2] === "/workflow" ? {enabled:false}
            : !match[2] ? {job_id:match[1],video_name:"Fixture",status:"pending",updated_at:"2026-10-27T00:00:00Z",stages:{},has_output:false} : undefined;
      }
      return route.fulfill({status:data ? 200 : 404,json:data || {detail:"Fixture media not loaded"}});
    });
    await page.goto(`${base}/#new-job`);
    await page.getByText("Đã tải 1 giọng có sẵn và 2 giọng clone.", {exact:true}).waitFor();
    assert.equal(await page.locator('#tts-voice optgroup[label="Giọng có sẵn"] option').count(), 1);
    assert.equal(await page.locator('#tts-voice optgroup[label="Giọng clone"] option').count(), 2);
    assert.equal(await page.locator("#tts-voice").inputValue(), "CDY");
    for (const kind of ["asr","llm","tts"]) {
      assert.equal(await page.locator(`#${kind}-model`).inputValue(), defaults[`${kind}_model`]);
      assert.equal(await page.locator(`#${kind}-models option`).count(), 2);
      await page.locator(`#${kind}-model`).fill(`${kind}-chosen`);
    }
    await page.locator("#tts-voice").selectOption("NSMaleDeep");
    assert.match(await page.locator("#tts-voice-description").innerText(), /Giọng clone: NSMaleDeep/);
    catalogOffline = true;
    await page.locator("#reload-provider-settings").click();
    await page.getByText("Giọng TTS: Không kết nối được server", {exact:true}).waitFor();
    assert.equal(await page.locator("#tts-voice").inputValue(), "NSMaleDeep");
    catalogOffline = false;
    await page.locator("#reload-provider-settings").click();
    await page.getByText("Đã tải 1 giọng có sẵn và 2 giọng clone.", {exact:true}).waitFor();
    assert.equal(await page.locator("#tts-voice").inputValue(), "NSMaleDeep");
    assert.equal(await page.locator("#tts-model").inputValue(), "tts-chosen");

    const expected = {asr_model:"asr-chosen",llm_model:"llm-chosen",tts_model:"tts-chosen",tts_voice:"NSMaleDeep"};
    for (const source of ["url","host","upload"]) {
      await page.evaluate(() => navigate("#new-job"));
      if (submitted.length) {
        assert.equal(await page.locator("#tts-voice").inputValue(), defaults.tts_voice);
        assert.match(await page.locator("#tts-voice-description").innerText(), /Giọng clone: CDY/);
      }
      await page.locator(`[data-source-mode="${source}"]`).click();
      for (const kind of ["asr","llm","tts"]) await page.locator(`#${kind}-model`).fill(`${kind}-chosen`);
      const chosenVoice = source === "host" ? "Minh Đức" : "NSMaleDeep";
      await page.locator("#tts-voice").selectOption(chosenVoice);
      if (source === "url") await page.locator("#video-url").fill("https://youtu.be/BaW_jenozKc");
      if (source === "host") await page.locator('.source-entry[data-path="lesson.mp4"]').click();
      if (source === "upload") await page.locator("#video-file").setInputFiles({name:"sample.mp4",mimeType:"video/mp4",buffer:Buffer.from("fixture-video")});
      const response = page.waitForResponse(r => r.request().method() === "POST");
      await page.getByRole("button", {name:"Khởi chạy pipeline"}).click();
      assert.equal((await response).status(), 202);
      await page.waitForURL(/#jobs\/job_choices_\d+$/);
      for (const [key,value] of Object.entries({...expected,tts_voice:chosenVoice})) assert.equal(submitted.at(-1).payload[key], value);
    }
    assert.deepEqual(submitted.map(item => item.path), ["/api/jobs/from-url","/api/jobs/from-source","/api/jobs"]);
    await page.evaluate(() => navigate("#new-job"));
    assert.equal(await page.locator("#tts-voice").inputValue(), defaults.tts_voice);
    assert.match(await page.locator("#tts-voice-description").innerText(), /Giọng clone: CDY/);
    await page.locator('[data-source-mode="url"]').click();
    await page.locator("#video-url").fill("https://youtu.be/BaW_jenozKc");
    const nextJob = page.waitForResponse(r => r.request().method() === "POST");
    await page.getByRole("button", {name:"Khởi chạy pipeline"}).click();
    assert.equal((await nextJob).status(), 202);
    await page.waitForURL(/#jobs\/job_choices_4$/);
    assert.equal(submitted.at(-1).payload.tts_voice, defaults.tts_voice);
    await page.evaluate(() => navigate("#new-job"));
    await page.locator("#tts-voice").selectOption("Minh Đức");
    assert.match(await page.locator("#tts-voice-description").innerText(), /Giọng có sẵn: Minh Đức/);
    for (const width of [1440,390]) {
      await page.setViewportSize({width,height:1000});
      await page.waitForTimeout(300);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `Horizontal overflow at ${width}`);
    }
    await page.screenshot({path:"/tmp/video-dubber-provider-settings-mobile.png",fullPage:true});
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({checks:"model defaults/suggestions, preset + cloned voices, reload/offline retention, all 3 input payloads, reset description + next-job default voice, desktop/mobile",errors}));
  } finally { await browser.close(); }
})().catch(error => {console.error(error);process.exitCode=1;});

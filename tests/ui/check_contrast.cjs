// Run with Playwright on NODE_PATH and STUDIO_URL pointing at a local Studio.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

function auditText() {
  const rgb = value => {
    const parts = value.match(/[\d.]+/g)?.map(Number);
    return parts?.length >= 3 ? [...parts.slice(0, 3), parts[3] ?? 1] : [0, 0, 0, 0];
  };
  const blend = (front, back) => front.slice(0, 3).map((n, i) => n * front[3] + back[i] * (1 - front[3]));
  const luminance = color => color.map(n => n / 255).map(n => n <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4).reduce((sum, n, i) => sum + n * [0.2126, 0.7152, 0.0722][i], 0);
  const failures = [];
  let checked = 0;
  function inspect(element, label, placeholder = false) {
    if (!element.getClientRects().length || element.closest('[hidden],script,style,option')) return;
    const style = getComputedStyle(element);
    if (style.visibility !== 'visible' || element.closest('.skip-link') && element.getBoundingClientRect().bottom < 0) return;
    const ancestors = [];
    for (let parent = element; parent; parent = parent.parentElement) ancestors.push(parent);
    if (ancestors.some(parent => getComputedStyle(parent).display === 'none')) return;
    let background = [255, 255, 255], opacity = 1;
    for (const parent of ancestors.reverse()) {
      const css = getComputedStyle(parent);
      background = blend(rgb(css.backgroundColor), background);
      opacity *= Number(css.opacity);
    }
    const foregroundStyle = placeholder ? getComputedStyle(element, '::placeholder') : style;
    const color = rgb(foregroundStyle.color);
    color[3] *= opacity * (placeholder ? Number(foregroundStyle.opacity) : 1);
    const foreground = blend(color, background);
    const a = luminance(foreground), b = luminance(background);
    const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const large = parseFloat(style.fontSize) >= 24 || parseFloat(style.fontSize) >= 18.66 && Number(style.fontWeight) >= 700;
    const required = large ? 3 : 4.5;
    checked++;
    if (ratio + 0.01 < required) failures.push({ element: element.id || element.className || element.tagName, text: label.slice(0, 45), ratio: Number(ratio.toFixed(2)), required, color: foregroundStyle.color, background });
  }
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node; (node = walker.nextNode());) if (node.textContent.trim()) inspect(node.parentElement, node.textContent.trim());
  document.querySelectorAll('input:not([type="checkbox"]):not([type="radio"]):not([type="file"]),textarea,select').forEach(element => {
    if (element.value) inspect(element, element.value);
    else if (element.placeholder) inspect(element, element.placeholder, true);
  });
  return { checked, failures };
}

(async () => {
  const base = process.env.STUDIO_URL || 'http://127.0.0.1:8097';
  const browser = await chromium.launch({ headless: true, ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}) });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
    await page.emulateMedia({ reducedMotion: 'reduce' });
    const checks = [], failures = [], pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    const inspect = async name => {
      const result = await page.evaluate(auditText);
      checks.push({ name, checked: result.checked });
      failures.push(...result.failures.map(f => ({ state: name, ...f })));
    };
    const interactions = async name => {
      await inspect(name);
      for (const selector of ['.nav-item:not(.active)', '.button:not(.primary):not(:disabled)', '.button.primary:not(:disabled)', '.row-action', '.job-table tbody tr', '.source-tab', '.source-entry', '.upload-zone', '.cue-list button', '.studio-cue>button', '.studio-timeline button', '.tts-attempt', '.button.danger:not(:disabled)']) {
        const target = page.locator(selector).filter({ visible: true }).first();
        if (!await target.count()) continue;
        await target.hover();
        await inspect(`${name} hover ${selector}`);
        if (await target.evaluate(el => el.matches('button,a,input,select,textarea,[tabindex]') && !el.disabled)) {
          await target.focus();
          await inspect(`${name} focus ${selector}`);
        }
        await page.mouse.move(0, 0);
      }
    };
    await page.goto(base);
    await page.waitForFunction(() => document.querySelector('#sync-state b')?.textContent !== 'Đang đồng bộ');
    for (const route of ['jobs', 'new-job', 'review', 'batches']) {
      await page.evaluate(route => { location.hash = route; }, route);
      await page.waitForTimeout(100);
      await interactions(route);
    }
    await page.evaluate(() => {
      showView('batches');
      state.batches = [{ batch_id: 'batch_contrast', status: 'partial_failed', updated_at: '2026-10-26T00:00:00Z', jobs: 3 }];
      renderBatches();
    });
    await interactions('batch with partial failure');
    await page.evaluate(() => {
      showView('new-job');
      document.querySelector('.advanced-config').open = true;
      document.querySelector('#new-job-form button[type="submit"]').disabled = true;
      document.querySelector('#upload-zone').classList.add('dragging', 'has-file');
    });
    await interactions('upload selected and disabled submit');
    await page.evaluate(() => {
      state.meta.trusted_dirs = [{ id: 0, name: 'Video thử nghiệm' }];
      setSourceMode('host');
      document.querySelector('#source-browser').innerHTML = '<button class="source-entry selected"><span class="source-entry-icon">▶</span><span class="source-entry-name">Video đã chọn</span><span class="source-entry-meta">12 MB</span></button>';
      document.querySelector('#source-selection').classList.add('ready');
    });
    await interactions('host source selected');
    await page.locator('.skip-link').focus();
    await inspect('keyboard skip link');
    await page.evaluate(() => { location.hash = 'jobs'; });
    await page.waitForTimeout(100);
    await page.locator('.job-table tbody tr').first().hover();
    await page.screenshot({ path: '/tmp/video-dubber-contrast-jobs.png', fullPage: true });

    const job = await page.evaluate(async () => (await (await fetch('/api/jobs')).json()).jobs[0]);
    if (job) {
      await page.goto(`${base}/#jobs/${encodeURIComponent(job.job_id)}`);
      await page.waitForSelector('#studio-editor');
      await interactions('editor');
      await page.evaluate(() => {
        const error = document.createElement('div');
        error.className = 'job-error';
        error.innerHTML = '<strong>Không kết nối được dịch vụ</strong><p>Kiểm tra cấu hình rồi thử lại.</p><small>Checkpoint được giữ nguyên.</small>';
        document.querySelector('#job-detail').append(error);
      });
      await inspect('job error');
      await page.evaluate(() => document.querySelectorAll('.stage-list details,.job-progress details').forEach(el => el.open = true));
      await inspect('pipeline steps');
      await page.evaluate(jobId => {
        document.querySelector('#job-review').hidden = false;
        state.reviewJob = jobId;
        state.review = { review_id: 'contrast_review', cues: [{ cue_id: 'contrast_cue', status: 'pending', start_ms: 0, end_ms: 1000, source_text: 'The source sentence.', display_text: 'Nội dung phụ đề.', spoken_text: 'Nội dung phát âm.', final_text: 'Nội dung phát âm.', error_code: 'tts_semantic_quality_failed', final_error: 'Cần kiểm tra lời đọc', attempts: [{ attempt_id: 'one', attempt: 1, duration_ms: 1000, ok: true, semantic_ok: false, asr_transcript: 'Nội dung khác' }], quality_attempts: [{ attempt: 1, ok: false, semantic_ok: false, warnings: ['Cần nghe lại'], rms: 0.1 }], allowed_actions: ['edit', 'retry', 'accept_semantic'] }] };
        state.activeCue = null;
        renderTTSReview(jobId);
        document.querySelector('.quality-history').open = true;
      }, job.job_id);
      await interactions('TTS review expanded');
      await page.locator('.tts-attempt input[type="radio"]').check();
      await interactions('TTS attempt selected');
      await page.evaluate(jobId => { state.review.cues[0].status = 'resolved'; renderTTSReview(jobId); }, job.job_id);
      await inspect('TTS resolved');
      await page.evaluate(jobId => {
        state.review = { draft: { terms: [{ term_id: 'one', original: 'gradient', vietnamese: 'đạo hàm', category: 'term', confidence: 1 }, { term_id: 'two', original: 'dL/dw', vietnamese: 'dL/dw', protected: true, confidence: 1 }] } };
        renderGlossaryReview(jobId);
      }, job.job_id);
      await interactions('glossary protected');
      await page.evaluate(jobId => {
        state.review = { required: { cues: [{ cue_id: 'review_one', start_ms: 0, end_ms: 1000, source_text_raw: 'Original sentence', source_text_normalized: 'Original sentence', display_text: 'Câu dịch', spoken_text: 'Câu đọc', risk_flags: ['semantic_validation_failed'] }] }, advisories: [{ cue_id: 'warning' }] };
        renderReview(jobId);
        toast('Thông báo lỗi mẫu', true);
      }, job.job_id);
      await interactions('translation and advisory');
      for (const width of [1024, 390]) {
        await page.setViewportSize({ width, height: 1050 });
        await inspect(`review ${width}px`);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `No horizontal overflow ${width}`);
      }
    }
    assert.equal(pageErrors.length, 0, JSON.stringify(pageErrors));
    console.log(JSON.stringify({ states: checks.length, textChecks: checks.reduce((n, c) => n + c.checked, 0), failures }, null, 2));
    assert.equal(failures.length, 0, 'Text must meet WCAG AA contrast in every audited state');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });

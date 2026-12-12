/* The editor uses the same job workspace and review lifecycle as the monitor. */
const Studio = (() => {
  const MAX_SESSIONS = 16;
  const MAX_PEAKS_CACHE = 8;
  const sessions = new Map();
  const peaksCache = new Map();
  let current = null;
  let lastRenderSignature = null;
  const el = (id) => document.getElementById(id);
  const url = (jobId, suffix) => `/api/jobs/${encodeURIComponent(jobId)}/${suffix}`;
  const text = escapeHtml;

  function countSyllables(str) {
    const tokens = (str || "").trim().split(/\s+/).filter(Boolean);
    return tokens.reduce((acc, w) => acc + (/\d/.test(w) ? Math.min(4, w.length) : w.length > 7 ? 2 : 1), 0);
  }

  function session(jobId) {
    if (sessions.has(jobId)) {
      const existing = sessions.get(jobId);
      sessions.delete(jobId);
      sessions.set(jobId, existing);
      return existing;
    }
    while (sessions.size >= MAX_SESSIONS) {
      let evictKey = null;
      for (const [key, entry] of sessions) {
        if (entry.drafts.size === 0 && !entry.defaults) {
          evictKey = key;
          break;
        }
      }
      if (evictKey === null) evictKey = sessions.keys().next().value;
      sessions.delete(evictKey);
    }
    const created = { drafts: new Map(), selected: new Set(), active: null, search: "", filter: "all", zoom: 1 };
    sessions.set(jobId, created);
    return created;
  }

  function isNoop(cue, d) {
    return (!d.speech || JSON.stringify(d.speech) === JSON.stringify(cue.speech_override || {}))
      && d.display_text === cue.display_text && d.spoken_text === cue.spoken_text
      && (d.start_ms == null || d.start_ms === cue.start_ms) && (d.end_ms == null || d.end_ms === cue.end_ms);
  }

  function dirty() {
    if (!current) return false;
    const s = session(current.job_id);
    for (const [id, d] of [...s.drafts]) {
      const cue = current.cues.find(c => c.cue_id === id);
      if (!cue || isNoop(cue, d)) s.drafts.delete(id);
    }
    return s.drafts.size > 0 || Boolean(s.defaults);
  }

  async function mount(job, polling = false) {
    const epoch = state.epoch;
    const payload = await api(url(job.job_id, "editor"));
    if (epoch !== state.epoch || (polling && state.busy)) return;
    const previousOutput = current?.job_id === job.job_id ? current.output_revision : null;
    const revision = current?.job_id === job.job_id && dirty() ? current.revision : payload.revision;
    current = { ...payload, revision, has_output: job.has_output, running: ["running", "pending", "pause_requested"].includes(job.status) || state.queued.has(job.job_id) };
    let root = el("studio-editor");
    if (!root) {
      root = document.createElement("section");
      root.id = "studio-editor";
      root.setAttribute("aria-label", "Biên tập lồng tiếng");
      el("job-detail").insertBefore(root, el("job-detail").querySelector(".job-layout"));
      root.innerHTML = `<div class="studio-heading"><div><h3>Biên tập lồng tiếng</h3><p id="studio-state"></p></div><div class="studio-buttons"><button class="button" id="studio-save">Lưu lời sửa</button><button class="button primary" id="studio-regenerate">Tạo lại phần đã sửa</button></div></div>
        <div class="studio-grid"><div class="studio-media panel"><div class="studio-toolbar"><label>Nghe và xem<select id="studio-track" aria-label="Chọn video nguồn hoặc bản lồng tiếng"><option value="source">Video nguồn</option><option value="output">Bản lồng tiếng hiện tại</option></select></label><span id="studio-provider" class="badge"></span></div><div class="studio-video-wrap"><video controls preload="metadata" id="studio-video" aria-label="Video đang biên tập"></video><div id="studio-subtitle-overlay" class="studio-subtitle-overlay" hidden></div></div><p id="studio-media-status" role="status"></p><div class="studio-timeline-controls" role="group" aria-label="Thu phóng timeline"><span>Timeline</span><button type="button" class="button" id="studio-zoom-out" aria-label="Thu nhỏ timeline">−</button><output id="studio-zoom-level" aria-live="polite">1×</output><button type="button" class="button" id="studio-zoom-in" aria-label="Phóng to timeline">+</button><button type="button" class="button" id="studio-zoom-fit">Vừa khung</button></div><div class="studio-timeline-scroll" id="studio-timeline-scroll" tabindex="0" role="region" aria-label="Timeline câu thoại, cuộn ngang khi phóng to"><div class="studio-timeline" id="studio-timeline" aria-label="Mốc câu thoại"><canvas id="studio-waveform-canvas" class="studio-waveform-canvas" aria-hidden="true"></canvas></div></div><audio id="studio-audio" controls preload="none" hidden aria-label="Giọng đọc của câu đang chọn"></audio><p class="muted">Khi phóng to, lăn chuột trên timeline, vuốt ngang hoặc kéo thanh cuộn để di chuyển. Câu màu đỏ có giọng tràn khung. Lời sửa vào video sau khi tạo giọng, nghe duyệt và xuất bản thành công.</p></div>
        <div class="panel studio-script"><div class="studio-toolbar"><input id="studio-search" type="search" placeholder="Tìm lời thoại…" aria-label="Tìm lời thoại"><select id="studio-filter" aria-label="Lọc lời thoại"><option value="all">Tất cả câu</option><option value="review">Cần duyệt TTS</option><option value="stale">Cần tạo lại giọng</option><option value="estimated">Dự kiến quá dài</option><option value="overflow">Audio bị tràn</option><option value="missing">Chưa có audio</option><option value="warning">Có cảnh báo</option></select><button class="button" id="studio-select">Chọn các câu đang lọc</button></div><div id="studio-cues" class="studio-cues"></div><div class="studio-fields" id="studio-fields"><div id="studio-inline-review" class="studio-inline-review" hidden><div class="row-between"><strong style="color:var(--orange)">⚠ Cần duyệt TTS: <span id="inline-review-id"></span></strong><span class="badge waiting_review" id="inline-review-code"></span></div><p id="inline-review-reason" class="muted" style="margin:6px 0 8px;font-size:12px"></p><div id="inline-review-suggestion" class="notice" hidden><b>Đề xuất rút gọn:</b><p id="inline-suggestion-text" style="margin:4px 0"></p><button type="button" class="button" id="inline-apply-suggestion">Dùng đề xuất này</button></div><div class="studio-buttons" style="margin-top:8px"><button type="button" class="button primary" id="inline-save-decision">✓ Lưu lời sửa & Chốt câu này</button><button type="button" class="button" id="inline-retry-decision">↻ Thử lại không sửa</button></div></div><div id="studio-pacing-meter" class="studio-pacing-meter" role="status"><span id="studio-syl-badge" class="badge completed">1.0×</span><span id="studio-syl-text">0 âm tiết</span><button type="button" class="button" id="studio-ai-shorten" title="Rút gọn câu bằng AI">✨ Rút gọn AI</button></div><p id="studio-cue-info"></p><p id="studio-timing-warning" class="studio-timing-warning" role="status" hidden></p><div class="studio-timing-tools"><label>Bắt đầu <input id="studio-time-start" type="number" step="50"> ms</label><label>Kết thúc <input id="studio-time-end" type="number" step="50"> ms</label><button type="button" class="button" id="studio-shift-left" title="Tua sớm 50ms (Alt+[)">-50ms</button><button type="button" class="button" id="studio-shift-right" title="Kéo dài 50ms (Alt+])">+50ms</button></div><label class="check-field" style="margin:4px 0 8px"><input type="checkbox" id="studio-sync-text"><span>Đồng bộ lời đọc theo phụ đề</span></label><label>Phụ đề hiển thị<textarea id="studio-display" rows="3"></textarea></label><label>Nội dung phát âm<textarea id="studio-spoken" rows="3"></textarea></label><div class="studio-buttons"><button class="button" id="studio-preview">▶ Nghe bản nháp</button><button class="button" id="studio-listen-source">Nghe nguồn</button><button class="button" id="studio-listen-tts">Nghe giọng hiện tại</button><button class="button" id="studio-listen-sync" title="Xem video với giọng tiếng Việt">▶ Khớp video</button></div><details><summary>Người nói và giọng đọc</summary>
          <div class="speech-options">
            <label>Người nói<input id="cue-speaker" maxlength="100" placeholder="Ví dụ: Người dẫn"></label>
            <label>Giọng đọc<input id="cue-voice" list="cue-voices" maxlength="200" placeholder="Mặc định của dự án"></label>
            <label>Biểu cảm VieNeu (thử nghiệm)<select id="cue-emotion"><option value="">Không thêm</option><option>[cười]</option><option>[thở dài]</option><option>[hắng giọng]</option></select></label>
            <button type="button" class="button" id="speaker-default" hidden>Đặt giọng mặc định cho người nói</button>
            <datalist id="cue-voices"></datalist>
            <button class="button" id="assign-speaker" type="button">Gán cho các câu đã chọn</button>
          </div>
        </details><details><summary>Thay cách đọc trong dự án</summary>
          <div class="speech-options">
          <label>Thuật ngữ<input id="pron-term" maxlength="100"></label>
          <label>Đọc thành<input id="pron-reading" maxlength="200"></label>
          <label><input type="checkbox" id="pron-ipa"> Phiên âm IPA (VieNeu)</label>
          <button type="button" class="button" id="pron-apply">Áp dụng cho các câu khớp</button></div>
          <p id="cue-ipa"></p>
          <p class="muted">Để trống cách đọc IPA để xóa phiên âm. Phân biệt hoa thường. Phụ đề giữ nguyên. Kiểm tra bản nháp trước khi lưu.</p>
        </details><details><summary>Văn bản và thông số của audio hiện tại</summary><p id="studio-final-text"></p><p id="studio-quality"></p></details></div></div></div>`;
      el("studio-cue-info").insertAdjacentHTML("afterend", '<p id="studio-edit-note" class="muted" role="status" hidden></p><a class="button" id="studio-open-review" hidden>Mở duyệt TTS</a>');
      bind(job.job_id);
      for (const id of ["cue-emotion", "pron-ipa", "cue-voice"]) el(id).parentElement.hidden = true;
      if (payload.provider_mode !== "mock") api("/api/provider-settings").then(data => {
        if (root !== el("studio-editor") || current?.job_id !== job.job_id) return;
        const info = speechFeatures(data, payload.tts_model);
        root.dataset.pcm = String(info.pcm);
        el("cue-emotion").parentElement.hidden = !info.capabilities?.emotion_cues;
        el("pron-ipa").parentElement.hidden = !info.capabilities?.phoneme_dict;
        el("cue-voice").parentElement.hidden = !data.voices.length;
        el("speaker-default").hidden = !data.voices.length;
        el("cue-voices").replaceChildren(...data.voices.map(v => new Option(v.name, v.id)));
      }).catch(err => toast(err.message, true));
    }
    const s = session(job.job_id);
    if (!payload.cues.some(c => c.cue_id === s.active)) s.active = payload.cues[0]?.cue_id;
    const video = el("studio-video");
    if (video.dataset.job !== job.job_id) {
      video.dataset.job = job.job_id;
      video.src = url(job.job_id, "source");
      video.onerror = () => { el("studio-media-status").textContent = "Chưa phát được video này trong trình duyệt. Bạn vẫn có thể duyệt nội dung và nghe audio TTS."; };
      video.onloadedmetadata = () => { el("studio-media-status").textContent = ""; drawTimeline(); };
      video.ontimeupdate = () => {
        const time = video.currentTime * 1000;
        if (video.dataset.stop && time >= Number(video.dataset.stop)) { video.pause(); delete video.dataset.stop; }
        el("studio-timeline").style.setProperty("--playhead", `${Math.min(100, time / timelineDuration() * 100)}%`);
        const sub = el("studio-subtitle-overlay");
        if (sub && current) {
          const hit = current.cues.find(c => time >= c.start_ms && time <= c.end_ms);
          if (hit) {
            sub.textContent = s.drafts.get(hit.cue_id)?.display_text ?? hit.display_text;
            sub.hidden = false;
          } else {
            sub.hidden = true;
          }
        }
      };
      video.onplay = () => { document.querySelector("#review-workflow audio")?.pause(); el("studio-audio").pause(); delete video.dataset.stop; };
      el("studio-audio").onplay = () => { document.querySelector("#review-workflow audio")?.pause(); video.pause(); };
    }
    el("studio-track").querySelector('[value="output"]').disabled = !job.has_output;
    if (el("studio-track").value === "output" && previousOutput && previousOutput !== payload.output_revision && !current.running) {
      const time = video.currentTime, playing = !video.paused;
      video.src = `${url(job.job_id, "output")}?revision=${encodeURIComponent(payload.output_revision)}`;
      video.addEventListener("loadedmetadata", () => { video.currentTime = time; if (playing) video.play().catch(() => {}); }, {once:true});
    }
    el("studio-provider").textContent = payload.provider_mode === "mock" ? "Giọng thử nghiệm" : "Dịch vụ đã cấu hình";
    el("studio-state").textContent = current.running ? "Đang xử lý; bản video hoàn tất trước đó vẫn xem được." : payload.editable ? `${payload.cues.length} câu · ${payload.stale_count} câu cần tạo lại giọng` : "Nội dung có thể xem trước. Hoàn tất các bước duyệt và pipeline để chỉnh bản lồng tiếng.";
    el("studio-save").disabled = !payload.editable || state.busy;
    el("studio-regenerate").disabled = !payload.editable || state.busy || payload.tts_review_pending || (payload.workflow?.enabled && payload.workflow.phase !== "audio");
    const cueSig = payload.cues.map(c => `${c.cue_id}:${c.start_ms}:${c.end_ms}:${c.stale}:${c.editable}:${c.needs_review}:${c.overflow_ms}:${c.fit_warning}:${c.has_audio}:${c.display_text}:${c.spoken_text}`).join("|");
    const downloadsSig = JSON.stringify(payload.downloads || {});
    const renderSignature = JSON.stringify([
      job.job_id, payload.revision, payload.editable, payload.tts_review_pending,
      payload.stale_count, payload.output_revision, current.running,
      s.active, s.filter, s.search, s.zoom, downloadsSig, cueSig,
    ]);
    const unchangedPoll = polling && lastRenderSignature === renderSignature && Boolean(el("studio-cues")?.children.length);
    lastRenderSignature = renderSignature;
    if (!unchangedPoll) {
      renderCues();
      if (!polling || !dirty()) renderActive();
      else { renderTimingWarning(); renderEditAvailability(); }
      drawTimeline();
      if (el("studio-downloads")) el("studio-downloads").innerHTML = Object.entries(payload.downloads || {}).filter(([,available]) => available).map(([kind]) => `<a class="button" href="${url(job.job_id, `download/${kind}`)}" download>${kind === "subtitles" ? "Tải phụ đề ASS" : "Tải audio WAV"}</a>`).join(" ");
    }
    if (peaksCache.has(job.job_id)) {
      const cached = peaksCache.get(job.job_id);
      peaksCache.delete(job.job_id);
      peaksCache.set(job.job_id, cached);
    } else {
      loadPeaks(job.job_id);
    }
  }

  function unmount() {
    stopPreview();
    const video = el("studio-video");
    if (video) {
      video.pause();
      video.removeAttribute("src");
      delete video.dataset.job;
      delete video.dataset.stop;
      video.load();
    }
    const audio = el("studio-audio");
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    }
    current = null;
    lastRenderSignature = null;
  }

  async function loadPeaks(jobId) {
    if (peaksCache.has(jobId)) {
      const cached = peaksCache.get(jobId);
      peaksCache.delete(jobId);
      peaksCache.set(jobId, cached);
      drawWaveform();
      return;
    }
    try {
      const res = await api(url(jobId, "editor/peaks"));
      if (Array.isArray(res?.peaks)) {
        peaksCache.delete(jobId);
        while (peaksCache.size >= MAX_PEAKS_CACHE) {
          peaksCache.delete(peaksCache.keys().next().value);
        }
        peaksCache.set(jobId, res.peaks);
        drawWaveform();
      }
    } catch {}
  }

  function filtered() {
    const s = session(current.job_id);
    const q = s.search.toLocaleLowerCase("vi");
    return current.cues.filter(c => `${c.source_text} ${s.drafts.get(c.cue_id)?.display_text ?? c.display_text}`.toLocaleLowerCase("vi").includes(q))
      .filter(c => {
        if (s.filter === "estimated") return c.fit_warning;
        if (s.filter === "overflow") return Number(c.overflow_ms) >= 30;
        if (s.filter === "missing") return !c.has_audio;
        if (s.filter === "review") return c.needs_review;
        if (s.filter === "stale") return c.stale || s.drafts.has(c.cue_id);
        if (s.filter === "warning") return c.needs_review || c.risk_flags?.length || c.warnings?.length || Number(c.overflow_ms) >= 30;
        return true;
      });
  }

  function overflowLabel(cue) {
    if (cue?.needs_review) return "Cần duyệt TTS";
    return Number(cue?.overflow_ms) >= 30 ? `Giọng tràn khung +${(Number(cue.overflow_ms) / 1000).toFixed(2)} s` : "";
  }

  function renderCues() {
    const s = session(current.job_id);
    el("studio-search").value = s.search;
    const filterSelect = el("studio-filter");
    if (filterSelect) {
      const reviewCount = current.cues.filter(c => c.needs_review).length;
      const staleCount = current.cues.filter(c => c.stale || s.drafts.has(c.cue_id)).length;
      const warnCount = current.cues.filter(c => c.needs_review || c.risk_flags?.length || c.warnings?.length || Number(c.overflow_ms) >= 30).length;
      filterSelect.querySelector('[value="all"]').textContent = `Tất cả câu (${current.cues.length})`;
      filterSelect.querySelector('[value="review"]').textContent = `Cần duyệt TTS (${reviewCount})`;
      filterSelect.querySelector('[value="stale"]').textContent = `Cần tạo lại giọng (${staleCount})`;
      filterSelect.querySelector('[value="warning"]').textContent = `Có cảnh báo (${warnCount})`;
      filterSelect.value = s.filter;
    }
    el("studio-cues").innerHTML = filtered().map(c => {
      const isOverflow = Boolean(c.needs_review || Number(c.overflow_ms) >= 30);
      const badgeText = c.needs_review ? "⚠ Cần duyệt TTS" : (Number(c.overflow_ms) >= 30 ? `⚠ ${overflowLabel(c)}` : "");
      return `<article class="studio-cue ${c.cue_id === s.active ? "active" : ""} ${isOverflow ? "overflow" : ""}"><input type="checkbox" data-check="${text(c.cue_id)}" aria-label="Chọn câu ${text(c.cue_id)}" ${s.selected.has(c.cue_id) ? "checked" : ""}><button data-cue="${text(c.cue_id)}" aria-current="${c.cue_id === s.active}"><span class="studio-cue-meta">${formatTime(c.start_ms)} → ${formatTime(c.end_ms)} · ${text(c.cue_id)} ${text((s.drafts.get(c.cue_id)?.speech || c.speech)?.speaker || "")} ${s.drafts.has(c.cue_id) ? '<b>Nháp chưa lưu</b>' : c.stale ? '<b>Cần tạo lại giọng</b>' : ""}</span>${badgeText ? `<span class="studio-overflow-badge">${text(badgeText)}</span>` : ""}<span class="studio-source">${text(c.source_text)}</span><span>${text(s.drafts.get(c.cue_id)?.display_text ?? c.display_text)}</span></button></article>`;
    }).join("") || '<p class="studio-empty">Chưa có câu cần xử lý.</p>';
  }

  function renderTimingWarning() {
    const s = session(current.job_id), cue = current.cues.find(c => c.cue_id === s.active);
    const warning = el("studio-timing-warning");
    const label = overflowLabel(cue);
    const speechChanged = cue && (s.drafts.get(cue.cue_id)?.spoken_text ?? cue.spoken_text) !== cue.spoken_text;
    warning.hidden = !label || Boolean(cue?.needs_review);
    warning.textContent = label && !cue?.needs_review ? `${cue.cue_id}: ${label}. ${cue.stale || speechChanged ? "Cảnh báo thuộc audio cũ; tạo lại giọng để kiểm tra lời đã sửa." : "Kiểm tra giọng của câu này trước khi sửa câu kế bên."}` : "";
    el("studio-fields").classList.toggle("overflow", Boolean(label));
  }

  function renderEditAvailability() {
    const cue = current.cues.find(c => c.cue_id === session(current.job_id).active);
    const isInlineReview = Boolean(cue?.needs_review);
    const canEdit = Boolean(cue && (isInlineReview || (current.editable && cue.editable !== false)) && !state.busy);
    ["studio-display", "studio-spoken", "studio-time-start", "studio-time-end", "studio-shift-left", "studio-shift-right", "studio-ai-shorten"].forEach(id => {
      const elem = el(id);
      if (elem) elem.disabled = !canEdit;
    });
    const inlineBox = el("studio-inline-review");
    if (inlineBox) {
      inlineBox.hidden = !isInlineReview;
      if (isInlineReview) {
        el("inline-review-id").textContent = cue.cue_id;
        el("inline-review-code").textContent = cue.review_error_code || "Cần duyệt TTS";
        el("inline-review-reason").textContent = cue.review_final_error || "Câu này cần chỉnh sửa hoặc xác nhận trước khi tiếp tục.";
        const sugBox = el("inline-review-suggestion");
        if (cue.review_suggestion) {
          el("inline-suggestion-text").textContent = cue.review_suggestion;
          sugBox.hidden = false;
        } else {
          sugBox.hidden = true;
        }
      }
    }
    const locked = current.tts_review_pending && cue?.editable === false && !isInlineReview;
    el("studio-edit-note").hidden = !current.tts_review_pending || isInlineReview;
    el("studio-edit-note").textContent = locked
      ? "Câu này thuộc lượt duyệt TTS chưa hoàn tất. Mở phần duyệt để sửa và lưu quyết định cho câu này."
      : "Có thể lưu lời sửa cho câu này. Hoàn tất lượt duyệt TTS đang chờ trước khi tạo lại giọng.";
    el("studio-open-review").hidden = !locked;
    el("studio-open-review").href = `#jobs/${encodeURIComponent(current.job_id)}/review`;
  }

  function updatePacingMeter() {
    const s = session(current.job_id), cue = current.cues.find(c => c.cue_id === s.active);
    if (!cue) return;
    const spoken = el("studio-spoken").value || "";
    const syl = countSyllables(spoken);
    const durSec = Math.max(0.2, (cue.end_ms - cue.start_ms) / 1000.0);
    const maxSyl = cue.max_syllables || Math.max(syl, Math.round(durSec * 5.2));
    const targetSyl = cue.target_syllables || Math.round(durSec * 4.2);
    const sps = (syl / durSec).toFixed(1);
    const speedRatio = (syl / Math.max(1, targetSyl)).toFixed(2);

    const badge = el("studio-syl-badge");
    const info = el("studio-syl-text");
    if (badge && info) {
      badge.textContent = `${speedRatio}×`;
      badge.className = "badge " + (syl > maxSyl ? "failed" : syl > targetSyl ? "waiting_review" : "completed");
      info.textContent = `${syl}/${maxSyl} âm tiết (${sps} âm/s)`;
    }
  }

  function matchesTerm(term) {
    const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return new RegExp("(?<![\\p{L}\\p{N}_])" + escaped + "(?![\\p{L}\\p{N}_])", "gu");
  }

  function effectiveSpeech(cue, draft) {
    if (!cue) return {};
    const defaults = session(current.job_id).defaults || current.defaults || {};
    const speech = { ...(draft?.speech || cue.speech_override) };
    const speaker = speech.speaker || cue.speaker_id;
    if (!speech.voice && Object.hasOwn(defaults.speakers || {}, speaker)) speech.voice = defaults.speakers[speaker];
    const terms = Object.entries({...current.domain_terms, ...defaults.phoneme_dict})
      .filter(([term]) => matchesTerm(term).test(draft?.spoken_text ?? cue.spoken_text));
    speech.phoneme_dict = {...Object.fromEntries(terms), ...speech.phoneme_dict};
    return speech;
  }

  function renderActive() {
    const s = session(current.job_id), cue = current.cues.find(c => c.cue_id === s.active);
    const draft = s.drafts.get(s.active);
    el("studio-display").value = draft?.display_text ?? cue?.display_text ?? "";
    el("studio-spoken").value = draft?.spoken_text ?? cue?.spoken_text ?? "";
    if (el("studio-time-start")) el("studio-time-start").value = draft?.start_ms ?? cue?.start_ms ?? 0;
    if (el("studio-time-end")) el("studio-time-end").value = draft?.end_ms ?? cue?.end_ms ?? 0;
    renderEditAvailability();
    updatePacingMeter();
    const speech = draft?.speech || cue?.speech_override || {};
    const effective = effectiveSpeech(cue, draft);
    el("cue-voice").value = speech.voice || "";
    el("cue-emotion").value = speech.emotion || "";
    el("cue-speaker").value = speech.speaker || cue?.speaker_id || "";
    el("cue-voice").placeholder = effective.voice || current.tts_voice || "Mặc định";
    el("speaker-default").disabled = !cue?.editable || current.tts_review_pending;
    el("cue-ipa").textContent = Object.entries(effective.phoneme_dict || {}).map(([k,v]) => k + " → " + v).join(" · ");
    for (const id of ["cue-voice", "cue-speaker", "cue-emotion", "assign-speaker"]) el(id).disabled = !cue?.editable;
    el("studio-preview").disabled = !cue || current.provider_mode === "mock";
    el("pron-apply").disabled = !current.editable;
    el("studio-cue-info").textContent = cue ? `${formatTime(draft?.start_ms ?? cue.start_ms)} → ${formatTime(draft?.end_ms ?? cue.end_ms)} · ${cue.cue_id} · ${effective.voice || current.tts_voice || "Mặc định"} · Ước tính ${(cue.estimated_duration_ms / 1000).toFixed(2)}s${cue.tts_duration_ms ? " · Audio " + (cue.tts_duration_ms / 1000).toFixed(2) + "s" : ""}` : "Chưa có câu thoại";
    el("studio-final-text").textContent = cue?.final_text || "Chưa có audio được tạo cho câu này.";
    el("studio-quality").textContent = cue ? `${cue.tts_duration_ms == null ? "Chưa có thời lượng audio" : `Audio ${(cue.tts_duration_ms / 1000).toFixed(2)} giây`} · ${cue.needs_review ? "Cần xử lý trong duyệt TTS" : (cue.fit_warning ? "Ước lượng lời dài hơn slot; nên kiểm tra hoặc rút gọn. " : "") + ((cue.warnings || []).join(", ") || overflowLabel(cue) || "Không có cảnh báo audio")}` : "";
    el("studio-listen-tts").disabled = !cue?.has_audio;
    el("studio-listen-source").disabled = !cue;
    if (el("studio-listen-sync")) el("studio-listen-sync").disabled = !cue || !cue.has_audio;
    renderTimingWarning();
  }

  function timelineDuration() {
    const media = el("studio-video")?.duration;
    return Number.isFinite(media) && media > 0 ? media * 1000 : Math.max(1, ...current.cues.map(c => c.end_ms));
  }

  function drawWaveform() {
    const canvas = el("studio-waveform-canvas");
    if (!canvas || !current) return;
    const peaks = peaksCache.get(current.job_id);
    const ctx = canvas.getContext("2d");
    const width = canvas.offsetWidth;
    const height = canvas.offsetHeight || 60;
    if (width <= 0) return;
    canvas.width = width * (window.devicePixelRatio || 1);
    canvas.height = height * (window.devicePixelRatio || 1);
    ctx.scale(window.devicePixelRatio || 1, window.devicePixelRatio || 1);
    ctx.clearRect(0, 0, width, height);

    if (peaks && peaks.length) {
      ctx.fillStyle = "#83b8ff33";
      const count = peaks.length;
      const barWidth = Math.max(1, width / count);
      for (let i = 0; i < count; i++) {
        const h = Math.max(2, peaks[i] * height * 0.85);
        const x = i * barWidth;
        const y = (height - h) / 2;
        ctx.fillRect(x, y, Math.max(1, barWidth - 1), h);
      }
    }
  }

  function drawTimeline() {
    if (!current || !el("studio-timeline")) return;
    const duration = timelineDuration(), s = session(current.job_id), timeline = el("studio-timeline");
    const focused = timeline.contains(document.activeElement) ? document.activeElement.dataset.seek : null;
    timeline.style.width = `${s.zoom * 100}%`;
    el("studio-zoom-level").textContent = `${s.zoom}×`;
    el("studio-zoom-out").disabled = s.zoom === 1;
    el("studio-zoom-in").disabled = s.zoom === 128;
    el("studio-zoom-fit").disabled = s.zoom === 1;
    const existingCanvas = timeline.querySelector("#studio-waveform-canvas");
    timeline.innerHTML = current.cues.map((c, i) => {
      const isOverflow = Boolean(c.needs_review || Number(c.overflow_ms) > 0);
      const isActive = c.cue_id === s.active;
      const handles = (isActive && current.editable) ? '<span class="cue-handle-left" data-handle="left" aria-hidden="true"></span><span class="cue-handle-right" data-handle="right" aria-hidden="true"></span>' : '';
      return `<button type="button" data-seek="${text(c.cue_id)}" aria-current="${isActive}" aria-label="Tua đến câu ${i + 1}, ${text(c.cue_id)}${overflowLabel(c) ? `, ${overflowLabel(c)}` : ""}" title="${text(c.cue_id)} · ${formatTime(c.start_ms)} → ${formatTime(c.end_ms)} · ${text(c.source_text)}${overflowLabel(c) ? ` · ${overflowLabel(c)}` : ""}" style="left:${Math.max(0, c.start_ms / duration * 100)}%;width:${Math.max(0, (c.end_ms - c.start_ms) / duration * 100)}%" class="${c.stale ? "stale" : ""} ${isOverflow ? "overflow" : ""}">${i + 1}${isOverflow ? " ⚠" : ""}${handles}</button>`;
    }).join("");
    if (existingCanvas) timeline.prepend(existingCanvas);
    else {
      const can = document.createElement("canvas");
      can.id = "studio-waveform-canvas";
      can.className = "studio-waveform-canvas";
      can.setAttribute("aria-hidden", "true");
      timeline.prepend(can);
    }
    drawWaveform();
    if (focused) [...timeline.querySelectorAll("[data-seek]")].find(button => button.dataset.seek === focused)?.focus({preventScroll: true});
  }

  function setZoom(zoom) {
    const viewport = el("studio-timeline-scroll"), timeline = el("studio-timeline");
    const center = (viewport.scrollLeft + viewport.clientWidth / 2) / timeline.offsetWidth;
    session(current.job_id).zoom = Math.max(1, Math.min(128, zoom));
    drawTimeline();
    viewport.scrollLeft = center * timeline.offsetWidth - viewport.clientWidth / 2;
  }

  function choose(cueId, seek = true) {
    stopPreview();
    const s = session(current.job_id);
    s.active = cueId;
    const cue = current.cues.find(c => c.cue_id === cueId);
    if (seek && cue) { el("studio-video").currentTime = cue.start_ms / 1000; delete el("studio-video").dataset.stop; }
    renderCues(); renderActive(); drawTimeline();
    el("studio-timeline").querySelector('[aria-current="true"]')?.scrollIntoView({block: "nearest", inline: "nearest"});
  }

  function shiftTiming(deltaMs) {
    const s = session(current.job_id), cue = current.cues.find(c => c.cue_id === s.active);
    if (!cue || !current.editable) return;
    const draft = s.drafts.get(cue.cue_id) || { display_text: cue.display_text, spoken_text: cue.spoken_text };
    const curStart = draft.start_ms ?? cue.start_ms;
    const curEnd = draft.end_ms ?? cue.end_ms;
    const nextEnd = Math.max(curStart + 100, curEnd + deltaMs);
    draft.end_ms = nextEnd;
    s.drafts.set(cue.cue_id, draft);
    state.dirty = dirty();
    renderActive();
    drawTimeline();
  }

  async function saveDrafts() {
    if (state.busy || !current) return false;
    const jobId = current.job_id, s = session(jobId);
    dirty();
    if (!s.drafts.size && !s.defaults) { toast("Không có lời sửa chưa lưu."); return true; }
    if ([...s.drafts.values()].some(d => !d.display_text.trim() || !d.spoken_text.trim())) { toast("Phụ đề và lời đọc không được để trống.", true); return false; }
    state.busy = true;
    const sent = structuredClone(s.drafts), defaults = s.defaults;
    const controls = [...el("studio-editor").querySelectorAll("button,textarea,input,select")].map(control => [control, control.disabled]);
    controls.forEach(([control]) => control.disabled = true);
    const epoch = state.epoch;
    let ok = false;
    try {
      const payload = await api(url(jobId, "editor"), {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          revision: current.revision,
          defaults, cues: [...sent].map(([cue_id, draft]) => ({
            cue_id,
            display_text: draft.display_text,
            spoken_text: draft.spoken_text, speech: draft.speech,
            ...(draft.start_ms != null ? { start_ms: draft.start_ms } : {}),
            ...(draft.end_ms != null ? { end_ms: draft.end_ms } : {}),
          })),
        }),
      });
      for (const [id, draft] of sent) {
        if (JSON.stringify(s.drafts.get(id)) === JSON.stringify(draft)) s.drafts.delete(id);
      }
      if (s.defaults === defaults) delete s.defaults;
      state.dirty = s.drafts.size > 0 || Boolean(s.defaults);
      ok = !state.dirty;
      if (epoch !== state.epoch) return ok;
      current = { ...current, ...payload }; renderCues(); renderActive(); drawTimeline();
      toast(payload.tts_review_pending
        ? "Đã lưu lời sửa. Hoàn tất lượt duyệt TTS đang chờ rồi tiếp tục tạo giọng."
        : "Đã lưu lời sửa.");
    } catch (error) { toast(error.message, true); }
    finally { state.busy = false; controls.forEach(([control, disabled]) => control.disabled = disabled); renderActive(); }
    return ok;
  }

  function bind(jobId) {
    const viewport = el("studio-timeline-scroll");
    viewport.addEventListener("wheel", event => {
      if (event.ctrlKey || event.metaKey || Math.abs(event.deltaX) >= Math.abs(event.deltaY)) return;
      const limit = viewport.scrollWidth - viewport.clientWidth;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientWidth : 1;
      const next = Math.max(0, Math.min(limit, viewport.scrollLeft + event.deltaY * unit));
      if (next !== viewport.scrollLeft) {
        event.preventDefault();
        viewport.scrollLeft = next;
      }
    }, {passive: false});

    el("studio-timeline").addEventListener("mousedown", event => {
      const handle = event.target.closest("[data-handle]");
      if (!handle || !current?.editable) return;
      event.stopPropagation();
      event.preventDefault();
      const isLeft = handle.dataset.handle === "left";
      const startX = event.clientX;
      const duration = timelineDuration();
      const timelineWidth = el("studio-timeline").offsetWidth;
      const s = session(jobId);
      const cue = current.cues.find(c => c.cue_id === s.active);
      if (!cue) return;
      const draft = s.drafts.get(cue.cue_id) || { display_text: cue.display_text, spoken_text: cue.spoken_text };
      const origVal = isLeft ? (draft.start_ms ?? cue.start_ms) : (draft.end_ms ?? cue.end_ms);

      const onMouseMove = moveEvent => {
        const deltaPx = moveEvent.clientX - startX;
        const deltaMs = Math.round((deltaPx / timelineWidth) * duration);
        if (isLeft) {
          draft.start_ms = Math.max(0, Math.min((draft.end_ms ?? cue.end_ms) - 100, origVal + deltaMs));
        } else {
          draft.end_ms = Math.max((draft.start_ms ?? cue.start_ms) + 100, origVal + deltaMs);
        }
        s.drafts.set(cue.cue_id, draft);
        state.dirty = dirty();
        renderActive();
        drawTimeline();
      };
      const onMouseUp = () => {
        window.removeEventListener("mousemove", onMouseMove);
        window.removeEventListener("mouseup", onMouseUp);
      };
      window.addEventListener("mousemove", onMouseMove);
      window.addEventListener("mouseup", onMouseUp);
    });

    el("studio-cues").onclick = event => {
      if (event.target.matches("[data-check]")) {
        const s = session(jobId), id = event.target.dataset.check;
        if (event.target.checked) s.selected.add(id); else s.selected.delete(id);
      } else {
        const button = event.target.closest("[data-cue]");
        if (button) {
          choose(button.dataset.cue);
          const cue = current.cues.find(c => c.cue_id === button.dataset.cue);
          if (cue?.needs_review) state.activeCue = cue.cue_id;
        }
      }
    };
    el("studio-timeline").onclick = event => { const button = event.target.closest("[data-seek]"); if (button) choose(button.dataset.seek); };
    el("studio-zoom-in").onclick = () => setZoom(session(jobId).zoom * 2);
    el("studio-zoom-out").onclick = () => setZoom(session(jobId).zoom / 2);
    el("studio-zoom-fit").onclick = () => setZoom(1);
    el("studio-search").oninput = event => { session(jobId).search = event.target.value; renderCues(); };
    el("studio-filter").onchange = event => { session(jobId).filter = event.target.value; renderCues(); };
    el("studio-select").onclick = () => { const s = session(jobId), rows = filtered(), add = rows.some(c => !s.selected.has(c.cue_id)); rows.forEach(c => add ? s.selected.add(c.cue_id) : s.selected.delete(c.cue_id)); renderCues(); };

    ["studio-display", "studio-spoken"].forEach(id => el(id).oninput = () => {
      const s = session(jobId), cue = current.cues.find(c => c.cue_id === s.active);
      if (id === "studio-display" && el("studio-sync-text")?.checked) {
        el("studio-spoken").value = el("studio-display").value;
      }
      const prevDraft = s.drafts.get(cue.cue_id) || {};
      const draft = { ...prevDraft, display_text: el("studio-display").value, spoken_text: el("studio-spoken").value };
      if (isNoop(cue, draft)) s.drafts.delete(cue.cue_id);
      else s.drafts.set(cue.cue_id, draft);
      state.dirty = dirty();
      renderCues();
      renderTimingWarning();
      updatePacingMeter();
    });

    if (el("studio-time-start")) {
      el("studio-time-start").onchange = () => {
        const s = session(jobId), cue = current.cues.find(c => c.cue_id === s.active);
        const val = Number(el("studio-time-start").value);
        if (Number.isFinite(val) && val >= 0) {
          const draft = s.drafts.get(cue.cue_id) || { display_text: cue.display_text, spoken_text: cue.spoken_text };
          draft.start_ms = val;
          s.drafts.set(cue.cue_id, draft);
          state.dirty = dirty();
          drawTimeline();
        }
      };
    }
    if (el("studio-time-end")) {
      el("studio-time-end").onchange = () => {
        const s = session(jobId), cue = current.cues.find(c => c.cue_id === s.active);
        const val = Number(el("studio-time-end").value);
        if (Number.isFinite(val) && val >= 0) {
          const draft = s.drafts.get(cue.cue_id) || { display_text: cue.display_text, spoken_text: cue.spoken_text };
          draft.end_ms = val;
          s.drafts.set(cue.cue_id, draft);
          state.dirty = dirty();
          drawTimeline();
        }
      };
    }
    if (el("studio-shift-left")) el("studio-shift-left").onclick = () => shiftTiming(-50);
    if (el("studio-shift-right")) el("studio-shift-right").onclick = () => shiftTiming(50);

    if (el("studio-ai-shorten")) {
      el("studio-ai-shorten").onclick = async () => {
        const s = session(jobId), cue = current.cues.find(c => c.cue_id === s.active);
        if (!cue) return;
        state.busy = true;
        try {
          const res = await api(url(jobId, "editor/shorten"), {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ cue_id: cue.cue_id, text: el("studio-spoken").value }),
          });
          if (res?.shortened_text) {
            el("studio-spoken").value = res.shortened_text;
            const prevDraft = s.drafts.get(cue.cue_id) || {};
            s.drafts.set(cue.cue_id, { ...prevDraft, display_text: el("studio-display").value, spoken_text: res.shortened_text });
            state.dirty = dirty();
            renderCues();
            updatePacingMeter();
            toast("Đã rút gọn câu bằng AI.");
          }
        } catch (err) {
          toast(err.message, true);
        } finally {
          state.busy = false;
        }
      };
    }

    if (el("inline-apply-suggestion")) {
      el("inline-apply-suggestion").onclick = () => {
        const sug = el("inline-suggestion-text")?.textContent;
        if (sug) {
          el("studio-spoken").value = sug;
          el("studio-spoken").dispatchEvent(new Event("input"));
          toast("Đã điền đề xuất vào ô nội dung phát âm.");
        }
      };
    }

    async function submitInlineTTSDecision(actionName) {
      const s = session(jobId), cue = current.cues.find(c => c.cue_id === s.active);
      if (!cue || state.busy) return;
      if (actionName === "edit" && (!el("studio-display").value.trim() || !el("studio-spoken").value.trim())) {
        return toast("Phụ đề và lời đọc không được để trống.", true);
      }
      state.busy = true;
      try {
        const revId = cue.review_id || (await api(`/api/jobs/${encodeURIComponent(jobId)}/tts-review`)).review_id;
        const body = { review_id: revId, cue_id: cue.cue_id, action: actionName };
        if (actionName === "edit") {
          body.display_text = el("studio-display").value.trim();
          body.spoken_text = el("studio-spoken").value.trim();
        }
        const res = await api(`/api/jobs/${encodeURIComponent(jobId)}/tts-review/decisions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(body),
        });
        cue.needs_review = false;
        cue.stale = true;
        if (actionName === "edit") {
          cue.display_text = body.display_text;
          cue.spoken_text = body.spoken_text;
        }
        s.drafts.delete(cue.cue_id);
        state.dirty = dirty();
        toast(`Đã lưu quyết định cho ${cue.cue_id}.`);
        if (res?.resume_queued) {
          toast("Đã hoàn tất duyệt tất cả các câu! Đang tiếp tục pipeline...");
          state.busy = false;
          await refreshAll();
          await loadJob(jobId);
          return;
        }
        const nextPending = current.cues.find(c => c.needs_review && c.cue_id !== cue.cue_id);
        if (nextPending) choose(nextPending.cue_id);
        else { renderCues(); renderActive(); drawTimeline(); }
      } catch (err) {
        toast(err.message, true);
      } finally {
        state.busy = false;
      }
    }

    if (el("inline-save-decision")) el("inline-save-decision").onclick = () => submitInlineTTSDecision("edit");
    if (el("inline-retry-decision")) el("inline-retry-decision").onclick = () => submitInlineTTSDecision("retry");

    el("studio-save").onclick = () => saveDrafts();

    el("studio-regenerate").onclick = async () => {
      if (state.busy) return;
      if (dirty()) return toast("Lưu lời sửa trước khi tạo lại giọng.", true);
      const s = session(jobId), ids = new Set([...s.selected, ...current.cues.filter(c => c.stale).map(c => c.cue_id)]);
      if (!ids.size) return toast("Chọn câu muốn tạo lại giọng.");
      state.busy = true;
      try {
        await api(url(jobId, "editor/regenerate"), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ revision: current.revision, cue_ids: [...ids] }) });
        s.selected.clear(); state.queued.set(jobId, state.selectedJob.updated_at);
        toast(`Đã xếp hàng tạo lại ${ids.size} câu${current.workflow?.enabled ? ". Chưa xuất lại video." : " và phối âm."}`);
        state.busy = false; await loadJob(jobId);
      } catch (error) { toast(error.message, true); }
      finally { state.busy = false; }
    };

    el("studio-track").onchange = () => {
      const player = el("studio-video"), time = player.currentTime, playing = !player.paused;
      player.src = url(jobId, el("studio-track").value);
      player.addEventListener("loadedmetadata", () => { player.currentTime = time; if (playing) player.play().catch(() => {}); }, { once: true });
    };

    el("studio-listen-source").onclick = async () => {
      const cue = current.cues.find(c => c.cue_id === session(jobId).active), player = el("studio-video");
      try {
        if (el("studio-track").value !== "source") {
          el("studio-track").value = "source";
          player.src = url(jobId, "source");
          await new Promise((resolve, reject) => { player.addEventListener("loadedmetadata", resolve, { once: true }); player.addEventListener("error", reject, { once: true }); });
        }
        player.currentTime = cue.start_ms / 1000; await player.play(); player.dataset.stop = cue.end_ms;
      } catch { toast("Không phát được video nguồn trên trình duyệt này.", true); }
    };

    function assignVoice(multiple) {
      const s = session(jobId);
      const cues = current.cues.filter(c => multiple ? s.selected.has(c.cue_id) : c.cue_id === s.active);
      if (!cues.length || cues.some(c => !c.editable)) return toast("Hãy chọn các câu có thể sửa.", true);
      for (const cue of cues) {
        const draft = s.drafts.get(cue.cue_id) || { display_text: cue.display_text, spoken_text: cue.spoken_text };
        const speech = { ...(draft.speech || cue.speech_override) };
        for (const key of multiple ? ["voice", "speaker"] : ["voice", "speaker", "emotion"]) {
          const value = el("cue-" + key).value.trim();
          if (value) speech[key] = value; else delete speech[key];
        }
        s.drafts.set(cue.cue_id, { ...draft, speech });
      }
      state.dirty = dirty(); renderCues();
    }
    el("cue-emotion").onchange = el("cue-voice").oninput = el("cue-speaker").oninput = () => assignVoice(false);
    el("assign-speaker").onclick = () => assignVoice(true);
    function changeDefault(group, key, value) {
      if (current.tts_review_pending || state.busy) return toast("Hoàn tất lượt duyệt hoặc lưu trước.", true);
      const s = session(jobId), defaults = structuredClone(s.defaults || current.defaults || {});
      defaults[group] ||= {};
      if (value) defaults[group] = {...defaults[group], [key]: value};
      else delete defaults[group][key];
      s.defaults = defaults;
      state.dirty = true;
      renderActive();
    }
    el("speaker-default").onclick = () => {
      const speaker = el("cue-speaker").value.trim(), voice = el("cue-voice").value.trim();
      if (!speaker) return toast("Nhập tên người nói.", true);
      if (!confirm((voice ? "Đặt " + voice : "Xóa giọng mặc định") + " cho " + speaker + "? Các câu có giọng riêng sẽ giữ nguyên.")) return;
      el("cue-voice").value = "";
      assignVoice(false);
      changeDefault("speakers", speaker, voice);
    };
    el("studio-preview").onclick = event => {
      const s = session(jobId), cue = current.cues.find(c => c.cue_id === s.active);
      playPreview(event.currentTarget, {
        stream: el("studio-editor").dataset.pcm === "true", text: el("studio-spoken").value, job_id: jobId, speech: effectiveSpeech(cue, s.drafts.get(s.active)),
      });
    };
    el("pron-apply").onclick = () => {
      const term = el("pron-term").value.trim(), reading = el("pron-reading").value.trim();
      const ipa = el("pron-ipa").checked;
      if (!term || (!reading && !ipa)) return toast("Nhập thuật ngữ và cách đọc.", true);
      if (ipa) {
        if (confirm("Cập nhật IPA cho “" + term + "” trong dự án, kể cả câu mới? Phiên âm riêng của câu được giữ nguyên.")) {
          changeDefault("phoneme_dict", term, reading);
        }
        return;
      }
      const pattern = matchesTerm(term);
      const s = session(jobId), changes = [];
      for (const cue of current.cues) {
        const draft = s.drafts.get(cue.cue_id) || { display_text: cue.display_text, spoken_text: cue.spoken_text };
        const spoken_text = draft.spoken_text.replace(pattern, () => reading);
        if (spoken_text === draft.spoken_text) continue;
        if (!cue.editable) return toast("Có câu bị khóa. Hãy hoàn tất lượt duyệt trước.", true);
        changes.push([cue.cue_id, { ...draft, spoken_text }]);
      }
      if (!changes.length) return toast("Không có lời đọc phù hợp.");
      if (!confirm("Thay cách đọc trong " + changes.length + " câu? Các thay đổi sẽ nằm trong bản nháp.")) return;
      for (const [id, draft] of changes) s.drafts.set(id, draft);
      state.dirty = dirty();
      renderCues(); renderActive(); drawTimeline();
    };
    el("studio-listen-tts").onclick = () => {
      stopPreview();
      const cue = current.cues.find(c => c.cue_id === session(jobId).active), player = el("studio-audio");
      document.querySelectorAll("audio").forEach(other => other.pause());
      player.hidden = false; player.src = url(jobId, `editor/audio/${encodeURIComponent(cue.cue_id)}`);
      player.play().catch(() => toast("Chưa phát được audio TTS.", true));
      if (cue.stale) toast("Đang nghe audio trước khi sửa; cần tạo lại để nghe nội dung mới.");
    };

    if (el("studio-listen-sync")) {
      el("studio-listen-sync").onclick = async () => {
        const cue = current.cues.find(c => c.cue_id === session(jobId).active);
        const videoPlayer = el("studio-video");
        const audioPlayer = el("studio-audio");
        if (!cue || !cue.has_audio) return;
        try {
          if (el("studio-track").value !== "source") {
            el("studio-track").value = "source";
            videoPlayer.src = url(jobId, "source");
            await new Promise((resolve, reject) => { videoPlayer.addEventListener("loadedmetadata", resolve, { once: true }); videoPlayer.addEventListener("error", reject, { once: true }); });
          }
          videoPlayer.currentTime = cue.start_ms / 1000;
          videoPlayer.volume = 0.2; // ducking background
          videoPlayer.dataset.stop = cue.end_ms;
          audioPlayer.src = url(jobId, `editor/audio/${encodeURIComponent(cue.cue_id)}`);
          await Promise.all([videoPlayer.play(), audioPlayer.play()]);
        } catch {
          toast("Không phát đồng thời video và audio được trên trình duyệt này.", true);
        }
      };
    }
  }

  window.addEventListener("keydown", event => {
    if (!current || !el("studio-editor") || document.activeElement.tagName === "TEXTAREA" || document.activeElement.tagName === "INPUT") return;
    const jobId = current.job_id;
    if (event.altKey && event.key === "ArrowDown") {
      event.preventDefault();
      const s = session(jobId);
      const idx = current.cues.findIndex(c => c.cue_id === s.active);
      if (idx >= 0 && idx + 1 < current.cues.length) choose(current.cues[idx + 1].cue_id);
    } else if (event.altKey && event.key === "ArrowUp") {
      event.preventDefault();
      const s = session(jobId);
      const idx = current.cues.findIndex(c => c.cue_id === s.active);
      if (idx > 0) choose(current.cues[idx - 1].cue_id);
    } else if (event.altKey && event.key === "[") {
      event.preventDefault();
      shiftTiming(-50);
    } else if (event.altKey && event.key === "]") {
      event.preventDefault();
      shiftTiming(50);
    } else if (event.ctrlKey && (event.key === " " || event.code === "Space")) {
      event.preventDefault();
      el("studio-listen-sync")?.click();
    }
  });

  document.addEventListener("play", event => {
    if (!(event.target instanceof HTMLMediaElement)) return;
    document.querySelectorAll("audio,video").forEach(player => { if (player !== event.target && player.id !== "studio-video" && player.id !== "studio-audio") player.pause(); });
  }, true);

  return { mount, unmount, dirty, save: saveDrafts };
})();

/* The editor uses the same job workspace and review lifecycle as the monitor. */
const Studio = (() => {
  const sessions = new Map();
  let current = null;
  const el = (id) => document.getElementById(id);
  const url = (jobId, suffix) => `/api/jobs/${encodeURIComponent(jobId)}/${suffix}`;
  const text = escapeHtml;

  function session(jobId) {
    if (!sessions.has(jobId)) sessions.set(jobId, { drafts: new Map(), selected: new Set(), active: null, search: "", filter: "all", zoom: 1 });
    return sessions.get(jobId);
  }

  function dirty() {
    return current && session(current.job_id).drafts.size > 0;
  }

  async function mount(job, polling = false) {
    const epoch = state.epoch;
    const payload = await api(url(job.job_id, "editor"));
    if (epoch !== state.epoch) return;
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
        <div class="studio-grid"><div class="studio-media panel"><div class="studio-toolbar"><label>Nghe và xem<select id="studio-track" aria-label="Chọn video nguồn hoặc bản lồng tiếng"><option value="source">Video nguồn</option><option value="output">Bản lồng tiếng hiện tại</option></select></label><span id="studio-provider" class="badge"></span></div><video controls preload="metadata" id="studio-video" aria-label="Video đang biên tập"></video><p id="studio-media-status" role="status"></p><div class="studio-timeline-controls" role="group" aria-label="Thu phóng timeline"><span>Timeline</span><button type="button" class="button" id="studio-zoom-out" aria-label="Thu nhỏ timeline">−</button><output id="studio-zoom-level" aria-live="polite">1×</output><button type="button" class="button" id="studio-zoom-in" aria-label="Phóng to timeline">+</button><button type="button" class="button" id="studio-zoom-fit">Vừa khung</button></div><div class="studio-timeline-scroll" id="studio-timeline-scroll" tabindex="0" role="region" aria-label="Timeline câu thoại, cuộn ngang khi phóng to"><div class="studio-timeline" id="studio-timeline" aria-label="Mốc câu thoại"></div></div><audio id="studio-audio" controls preload="none" hidden aria-label="Giọng đọc của câu đang chọn"></audio><p class="muted">Khi phóng to, lăn chuột trên timeline, vuốt ngang hoặc kéo thanh cuộn để di chuyển. Câu màu đỏ có giọng tràn khung. Lời sửa vào video sau khi tạo giọng, nghe duyệt và xuất bản thành công.</p></div>
        <div class="panel studio-script"><div class="studio-toolbar"><input id="studio-search" type="search" placeholder="Tìm lời thoại…" aria-label="Tìm lời thoại"><select id="studio-filter" aria-label="Lọc lời thoại"><option value="all">Tất cả câu</option><option value="stale">Cần tạo lại giọng</option><option value="warning">Có cảnh báo</option></select><button class="button" id="studio-select">Chọn các câu đang lọc</button></div><div id="studio-cues" class="studio-cues"></div><div class="studio-fields" id="studio-fields"><p id="studio-cue-info"></p><p id="studio-timing-warning" class="studio-timing-warning" role="status" hidden></p><label>Phụ đề hiển thị<textarea id="studio-display" rows="3"></textarea></label><label>Nội dung phát âm<textarea id="studio-spoken" rows="3"></textarea></label><div class="studio-buttons"><button class="button" id="studio-listen-source">Nghe nguồn</button><button class="button" id="studio-listen-tts">Nghe giọng hiện tại</button></div><details><summary>Văn bản và thông số của audio hiện tại</summary><p id="studio-final-text"></p><p id="studio-quality"></p></details></div></div></div>`;
      bind(job.job_id);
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
    el("studio-regenerate").disabled = !payload.editable || state.busy || (payload.workflow?.enabled && payload.workflow.phase !== "audio");
    renderCues();
    if (!polling || !dirty()) renderActive();
    else renderTimingWarning();
    drawTimeline();
    if (el("studio-downloads")) el("studio-downloads").innerHTML = Object.entries(payload.downloads || {}).filter(([,available]) => available).map(([kind]) => `<a class="button" href="${url(job.job_id, `download/${kind}`)}" download>${kind === "subtitles" ? "Tải phụ đề ASS" : "Tải audio WAV"}</a>`).join(" ");
  }

  function filtered() {
    const s = session(current.job_id);
    return current.cues.filter(c => `${c.source_text} ${s.drafts.get(c.cue_id)?.display_text ?? c.display_text}`.toLocaleLowerCase("vi").includes(s.search.toLocaleLowerCase("vi")))
      .filter(c => s.filter === "all" || (s.filter === "stale" ? c.stale || s.drafts.has(c.cue_id) : c.risk_flags?.length || c.warnings?.length || Number(c.overflow_ms) > 0));
  }

  function renderCues() {
    const s = session(current.job_id);
    el("studio-search").value = s.search;
    el("studio-filter").value = s.filter;
    el("studio-cues").innerHTML = filtered().map(c => `<article class="studio-cue ${c.cue_id === s.active ? "active" : ""} ${overflowLabel(c) ? "overflow" : ""}"><input type="checkbox" data-check="${text(c.cue_id)}" aria-label="Chọn câu ${text(c.cue_id)}" ${s.selected.has(c.cue_id) ? "checked" : ""}><button data-cue="${text(c.cue_id)}" aria-current="${c.cue_id === s.active}"><span class="studio-cue-meta">${formatTime(c.start_ms)} → ${formatTime(c.end_ms)} · ${text(c.cue_id)} ${s.drafts.has(c.cue_id) ? '<b>Nháp chưa lưu</b>' : c.stale ? '<b>Cần tạo lại giọng</b>' : ""}</span>${overflowLabel(c) ? `<span class="studio-overflow-badge">⚠ ${overflowLabel(c)}</span>` : ""}<span class="studio-source">${text(c.source_text)}</span><span>${text(s.drafts.get(c.cue_id)?.display_text ?? c.display_text)}</span></button></article>`).join("") || '<p class="studio-empty">Chưa có câu thoại phù hợp. Nội dung sẽ xuất hiện sau bước dịch.</p>';
  }

  function overflowLabel(cue) {
    return Number(cue?.overflow_ms) > 0 ? `Giọng tràn khung +${(Number(cue.overflow_ms) / 1000).toFixed(2)} s` : "";
  }

  function renderTimingWarning() {
    const s = session(current.job_id), cue = current.cues.find(c => c.cue_id === s.active);
    const warning = el("studio-timing-warning"), label = overflowLabel(cue);
    const speechChanged = cue && (s.drafts.get(cue.cue_id)?.spoken_text ?? cue.spoken_text) !== cue.spoken_text;
    warning.hidden = !label;
    warning.textContent = label ? `${cue.cue_id}: ${label}. ${cue.stale || speechChanged ? "Cảnh báo thuộc audio cũ; tạo lại giọng để kiểm tra lời đã sửa." : "Kiểm tra giọng của câu này trước khi sửa câu kế bên."}` : "";
    el("studio-fields").classList.toggle("overflow", Boolean(label));
  }

  function renderActive() {
    const s = session(current.job_id), cue = current.cues.find(c => c.cue_id === s.active);
    const draft = s.drafts.get(s.active);
    el("studio-display").value = draft?.display_text ?? cue?.display_text ?? "";
    el("studio-spoken").value = draft?.spoken_text ?? cue?.spoken_text ?? "";
    ["studio-display", "studio-spoken"].forEach(id => el(id).disabled = !current.editable || !cue || state.busy);
    el("studio-cue-info").textContent = cue ? `${formatTime(cue.start_ms)} → ${formatTime(cue.end_ms)} · ${cue.cue_id}` : "Chưa có câu thoại";
    el("studio-final-text").textContent = cue?.final_text || "Chưa có audio được tạo cho câu này.";
    el("studio-quality").textContent = cue ? `${cue.tts_duration_ms == null ? "Chưa có thời lượng audio" : `Audio ${(cue.tts_duration_ms / 1000).toFixed(2)} giây`} · ${cue.fit_warning ? "Ước lượng lời dài hơn slot; nên kiểm tra hoặc rút gọn. " : ""}${(cue.warnings || []).join(", ") || overflowLabel(cue) || "Không có cảnh báo audio"}` : "";
    el("studio-listen-tts").disabled = !cue?.has_audio;
    el("studio-listen-source").disabled = !cue;
    renderTimingWarning();
  }

  function timelineDuration() {
    const media = el("studio-video")?.duration;
    return Number.isFinite(media) && media > 0 ? media * 1000 : Math.max(1, ...current.cues.map(c => c.end_ms));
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
    timeline.innerHTML = current.cues.map((c, i) => `<button type="button" data-seek="${text(c.cue_id)}" aria-current="${c.cue_id === s.active}" aria-label="Tua đến câu ${i + 1}, ${text(c.cue_id)}${overflowLabel(c) ? `, ${overflowLabel(c)}` : ""}" title="${text(c.cue_id)} · ${formatTime(c.start_ms)} → ${formatTime(c.end_ms)} · ${text(c.source_text)}${overflowLabel(c) ? ` · ${overflowLabel(c)}` : ""}" style="left:${Math.max(0, c.start_ms / duration * 100)}%;width:${Math.max(0, (c.end_ms - c.start_ms) / duration * 100)}%" class="${c.stale ? "stale" : ""} ${overflowLabel(c) ? "overflow" : ""}">${i + 1}${overflowLabel(c) ? " ⚠" : ""}</button>`).join("");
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
    const s = session(current.job_id);
    s.active = cueId;
    const cue = current.cues.find(c => c.cue_id === cueId);
    if (seek && cue) { el("studio-video").currentTime = cue.start_ms / 1000; delete el("studio-video").dataset.stop; }
    renderCues(); renderActive(); drawTimeline();
    el("studio-timeline").querySelector('[aria-current="true"]')?.scrollIntoView({block: "nearest", inline: "nearest"});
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
    el("studio-cues").onclick = event => {
      if (event.target.matches("[data-check]")) {
        const s = session(jobId), id = event.target.dataset.check;
        if (event.target.checked) s.selected.add(id); else s.selected.delete(id);
      } else {
        const button = event.target.closest("[data-cue]");
        if (button) choose(button.dataset.cue);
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
      const draft = { display_text: el("studio-display").value, spoken_text: el("studio-spoken").value };
      if (draft.display_text === cue.display_text && draft.spoken_text === cue.spoken_text) s.drafts.delete(cue.cue_id); else s.drafts.set(cue.cue_id, draft);
      state.dirty = dirty(); renderCues(); renderTimingWarning();
    });
    el("studio-save").onclick = async () => {
      if (state.busy) return;
      const s = session(jobId);
      if (!s.drafts.size) return toast("Không có lời sửa chưa lưu.");
      if ([...s.drafts.values()].some(d => !d.display_text.trim() || !d.spoken_text.trim())) return toast("Phụ đề và lời đọc không được để trống.", true);
      state.busy = true;
      const controls = [...el("studio-editor").querySelectorAll("button,textarea")].map(control => [control, control.disabled]);
      controls.forEach(([control]) => control.disabled = true);
      const epoch = state.epoch;
      try {
        const payload = await api(url(jobId, "editor"), { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ revision: current.revision, cues: [...s.drafts].map(([cue_id, draft]) => ({ cue_id, ...draft })) }) });
        s.drafts.clear(); state.dirty = false;
        if (epoch !== state.epoch) return;
        current = { ...current, ...payload }; renderCues(); renderActive(); drawTimeline();
        toast("Đã lưu lời sửa. Chốt lời và tạo giọng để cập nhật audio. Xuất bản khi nghe duyệt xong.");
      } catch (error) { toast(error.message, true); }
      finally { state.busy = false; controls.forEach(([control, disabled]) => control.disabled = disabled); renderActive(); }
    };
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
    el("studio-listen-tts").onclick = () => {
      const cue = current.cues.find(c => c.cue_id === session(jobId).active), player = el("studio-audio");
      document.querySelectorAll("audio").forEach(other => other.pause());
      player.hidden = false; player.src = url(jobId, `editor/audio/${encodeURIComponent(cue.cue_id)}`);
      player.play().catch(() => toast("Chưa phát được audio TTS.", true));
      if (cue.stale) toast("Đang nghe audio trước khi sửa; cần tạo lại để nghe nội dung mới.");
    };
  }

  document.addEventListener("play", event => {
    if (!(event.target instanceof HTMLMediaElement)) return;
    document.querySelectorAll("audio,video").forEach(player => { if (player !== event.target) player.pause(); });
  }, true);
  return { mount, dirty };
})();

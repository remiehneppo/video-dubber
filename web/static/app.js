
const state = {
  jobs: [], batches: [], meta: { stages: [] }, selectedJob: null, review: null,
  sourceMode: "host", sourceRoot: 0, sourcePath: "", sourceParent: null,
  selectedSource: null, sourcesConfigured: false
};
const STAGES = {job_init: "Khởi tạo", audio_extract: "Tách âm thanh", vad: "Phát hiện giọng nói", asr: "Nhận dạng", glossary: "Thuật ngữ", translation: "Dịch", tts: "Tạo giọng", mixing: "Phối âm"};
const PROVIDER_FIELDS = ["asr_model", "llm_model", "tts_model", "tts_voice"];
const EXTRA_STAGE_ROLE_SPECS = [
  ["glossary", "Model thuật ngữ (glossary)"],
  ["boundary", "Model tách ranh giới câu (boundary)"],
  ["semantic_retry", "Model dịch lại sau gate (semantic_retry)"],
  ["tts_rephrase", "Model rút gọn TTS (tts_rephrase)"],
  ["tts_semantic_gate", "Model kiểm duyệt rút gọn (tts_semantic_gate)"],
  ["source_normalization", "Model chuẩn hóa nguồn (source_normalization)"],
];
Object.assign(state, {
  route: "", epoch: 0, dirty: false, busy: false, queued: new Map(), reviewJob: null, reviewBaseline: null, cueDrafts: new Map(),
  searchQuery: "", sourceFilter: "", searchEpoch: 0, searchTimer: null, searchResults: null,
});
const labels = {
  paused: "Đã tạm dừng", pause_requested: "Đang tạm dừng", pending: "Đang chờ", running: "Đang chạy", waiting_review: "Cần duyệt",
  completed: "Hoàn tất", failed: "Thất bại", partial_failed: "Lỗi một phần", interrupted: "Bị gián đoạn"
};
const titles = { jobs: "Công việc", "new-job": "Tạo job mới", review: "Cần duyệt", batches: "Batch" };

document.addEventListener("DOMContentLoaded", () => {
  bindNavigation();
  bindFilters();
  bindUpload();
  document.getElementById("review-job-select").addEventListener("change", (event) => openJob(event.target.value, true));
  window.addEventListener("hashchange", route);
  window.addEventListener("beforeunload", (event) => { if (hasUnsavedChanges() || state.busy) { event.preventDefault(); event.returnValue = ""; } });
  document.getElementById("review-content").addEventListener("input", (event) => {
    if (event.target.matches("[data-field]")) state.dirty = true;
  });
  refreshAll().then(route);
  window.setInterval(() => { if (!document.hidden) refreshAll(); }, 5000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshAll(); });
});

function bindNavigation() {
  document.querySelectorAll("[data-view]").forEach((control) => {
    control.addEventListener("click", () => switchView(control.dataset.view));
  });
  document.getElementById("mobile-menu").addEventListener("click", () => document.body.classList.toggle("menu-open"));
}

function showView(view) {
  document.querySelectorAll(".view").forEach((item) => item.classList.toggle("active", item.id === `view-${view}`));
  document.querySelectorAll(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.view === view));
  document.getElementById("page-title").textContent = titles[view] || "Chi tiết công việc";
  document.body.classList.remove("menu-open");
}
function switchView(view) { navigate(`#${view}`); }
function hasUnsavedChanges() { return (typeof ReviewWorkflow !== "undefined" && ReviewWorkflow.dirty()) || state.dirty || (typeof Studio !== "undefined" && Studio.dirty()); }
function navigate(hash) {
  if (location.hash === hash) return;
  if (state.busy) return toast("Đang lưu thao tác, vui lòng chờ.", true);
  if (hasUnsavedChanges() && !window.confirm("Có nội dung chưa lưu. Rời vùng chỉnh sửa?")) return;
  state.dirty = false;
  location.hash = hash;
}
async function route() {
  if (location.hash === "#main") { document.getElementById("main").focus(); return; }
  const hash = location.hash || "#jobs";
  if (hash !== state.route && (state.busy || (hasUnsavedChanges() && !window.confirm("Có nội dung chưa lưu. Rời trang?")))) {
    history.replaceState(null, "", state.route || "#jobs"); return;
  }
  state.route = hash; state.epoch++; state.dirty = false; state.reviewJob = null; state.cueDrafts.clear();
  if (typeof Studio !== "undefined" && Studio.unmount) Studio.unmount();
  document.getElementById("job-review").hidden = true;
  document.getElementById("review-content").innerHTML = "";
  const match = hash.match(/^#jobs\/([^/]+)(\/review)?$/);
  if (match) {
    showView("job");
    document.getElementById("job-detail").innerHTML = '<div class="skeleton"></div>';
    try { await loadJob(decodeURIComponent(match[1]), Boolean(match[2])); }
    catch (error) { document.getElementById("job-detail").textContent = error.message; }
  } else {
    const view = hash.slice(1);
    showView(Object.hasOwn(titles, view) ? view : "jobs");
    if (view === "new-job" && !state.providerSettingsLoaded) loadProviderSettings();
    if (view === "review") renderReviewSelector(false);
  }
  document.getElementById("page-title").setAttribute("tabindex", "-1");
  document.getElementById("page-title").focus();
}
function openJob(jobId, review = false) { navigate(`#jobs/${encodeURIComponent(jobId)}${review ? "/review" : ""}`); }

function normalizeSearchText(value) {
  return String(value ?? "")
    .toLowerCase()
    .replace(/đ/g, "d")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[,.;:!?()[\]{}"'`~|/\\—–_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenizeSearchQuery(query) {
  const normalized = normalizeSearchText(query);
  if (!normalized) return [];
  return [...new Set(normalized.split(" ").filter(Boolean))];
}

function bindFilters() {
  document.getElementById("job-search").addEventListener("input", (event) => {
    state.searchQuery = event.target.value.trim();
    state.searchResults = null;
    renderJobs();
    window.clearTimeout(state.searchTimer);
    if (!state.searchQuery) {
      state.searchEpoch++;
      return;
    }
    state.searchTimer = window.setTimeout(fetchSearchedJobs, 250);
  });
  document.getElementById("source-filter").addEventListener("change", (event) => {
    state.sourceFilter = event.target.value;
    state.searchResults = null;
    renderJobs();
    if (state.searchQuery) fetchSearchedJobs();
  });
  document.getElementById("status-filter").addEventListener("change", renderJobs);
}

async function fetchSearchedJobs() {
  const query = state.searchQuery;
  if (!query) {
    state.searchResults = null;
    renderJobs();
    return;
  }
  const reqEpoch = ++state.searchEpoch;
  const params = new URLSearchParams({ q: query });
  if (state.sourceFilter) params.set("source_type", state.sourceFilter);
  try {
    const data = await api(`/api/jobs?${params}`);
    if (reqEpoch !== state.searchEpoch || state.searchQuery !== query) return;
    state.searchResults = data.jobs || [];
    renderJobs();
  } catch (error) {
    if (reqEpoch === state.searchEpoch) {
      state.searchResults = null;
      renderJobs();
    }
  }
}

let activePreview;
function stopPreview() {
  if (!activePreview) return;
  const { controller, audio, button, label, url } = activePreview;
  activePreview.context?.close();
  activePreview = null;
  controller.abort();
  audio.pause();
  if (url) URL.revokeObjectURL(url);
  button.textContent = label;
}

async function playPCM(preview, response) {
  const context = preview.context, reader = response.body.getReader();
  let end = 0, remainder = new Uint8Array(0), last;
  while (activePreview === preview) {
    const { done, value } = await reader.read();
    if (done || activePreview !== preview) break;
    const bytes = new Uint8Array(remainder.length + value.length);
    bytes.set(remainder); bytes.set(value, remainder.length);
    const samples = new Int16Array(bytes.buffer, 0, Math.floor(bytes.length / 2));
    remainder = bytes.slice(samples.byteLength);
    if (!samples.length) continue;
    const buffer = context.createBuffer(1, samples.length, 24000);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
    last = context.createBufferSource();
    last.buffer = buffer;
    last.connect(context.destination);
    end = Math.max(context.currentTime + 0.03, end);
    last.start(end);
    end += buffer.duration;
  }
  if (activePreview !== preview) return;
  if (!last || remainder.length) throw new Error("Dữ liệu giọng đọc chưa đầy đủ.");
  if (context.currentTime >= end) stopPreview();
  else last.onended = () => { if (activePreview === preview) stopPreview(); };
}

let previewBlockedUntil = 0;
async function playPreview(button, payload) {
  const toggle = activePreview?.button === button;
  stopPreview();
  if (toggle) return;
  if (Date.now() < previewBlockedUntil) return toast("Máy chủ đang bận. Vui lòng chờ trước khi nghe thử lại.", true);
  const preview = { controller: new AbortController(), audio: new Audio(), button, label: button.textContent };
  activePreview = preview;
  button.textContent = "■ Hủy nghe thử";
  try {
    if (window.AudioContext && window.ReadableStream && payload.stream) {
      try {
        preview.context = new AudioContext();
        await preview.context.resume();
      } catch { payload.stream = false; }
    } else payload.stream = false;
    const request = () => fetch("/api/tts/preview", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload), signal: preview.controller.signal,
    });
    let response = await request();
    if (payload.stream && response.status === 415) {
      payload.stream = false;
      response = await request();
    }
    if (response.status === 429) {
      const retry = response.headers.get("Retry-After") || "1";
      const delay = Number.isFinite(Number(retry)) ? Number(retry) : Math.ceil((Date.parse(retry) - Date.now()) / 1000);
      const seconds = Math.max(1, delay || 1);
      previewBlockedUntil = Date.now() + seconds * 1000;
      throw new Error("Máy chủ đang bận. Thử lại sau " + seconds + " giây.");
    }
    if (!response.ok) throw new Error((await response.json()).detail);
    if (payload.stream) return await playPCM(preview, response);
    const blob = await response.blob();
    if (activePreview !== preview) return;
    preview.url = URL.createObjectURL(blob);
    preview.audio.src = preview.url;
    preview.audio.onended = () => { if (activePreview === preview) stopPreview(); };
    await preview.audio.play();
  } catch (error) {
    if (activePreview === preview) { stopPreview(); toast(error.message, true); }
  }
}

async function manageVoice(event) {
  const button = event.currentTarget;
  const field = id => document.getElementById(id);
  const headers = {"X-Voice-Key": field("voice-key").value};
  let path = "/api/voices";
  const options = {method: "POST", headers};
  if (button.id === "voice-delete") {
    const id = field("tts-voice").value;
    if (!state.providerVoices?.some(v => v.id === id && v.source === "cloned")) return toast("Chọn giọng tùy chỉnh.", true);
    if (!confirm("Xóa " + id + " khỏi máy chủ dùng chung? Các dự án dùng giọng này sẽ không thể tạo lại audio.")) return;
    path += "/" + encodeURIComponent(id);
    options.method = "DELETE";
  } else {
    options.body = field("voice-file").files[0];
    if (!options.body || !field("voice-consent").checked) return toast("Chọn file và xác nhận quyền sử dụng.", true);
    path += button.id === "voice-clean" ? "/denoise" : "?consent=true&name=" + encodeURIComponent(field("voice-name").value);
  }
  button.disabled = true;
  try {
    const response = await fetch(path, options);
    if (!response.ok) throw new Error((await response.json()).detail);
    if (button.id === "voice-clean") {
      const player = field("voice-clean-player");
      if (player.src) URL.revokeObjectURL(player.src);
      player.src = URL.createObjectURL(await response.blob());
      player.hidden = false;
      await player.play();
    } else {
      field("voice-key").value = "";
      field("voice-consent").checked = false;
      field("voice-file").value = "";
      await loadProviderSettings();
      toast("Đã cập nhật thư viện giọng.");
    }
  } catch (err) { toast(err.message, true); }
  finally { button.disabled = false; }
}

function bindUpload() {
  for (const id of ["voice-clean", "voice-add", "voice-delete"]) document.getElementById(id).onclick = manageVoice;
  document.getElementById("voice-preview").onclick = event => playPreview(event.currentTarget, {
    stream: state.streamingPreview,
    text: document.getElementById("voice-sample").value,
    voice: document.getElementById("tts-voice").value,
    model: document.getElementById("tts-model").value,
  });
  const zone = document.getElementById("upload-zone");
  const input = document.getElementById("video-file");
  document.querySelectorAll("[data-source-mode]").forEach((button) => {
    button.addEventListener("click", () => setSourceMode(button.dataset.sourceMode));
  });
  document.getElementById("trusted-root").addEventListener("change", (event) => {
    state.sourceRoot = Number(event.target.value);
    state.selectedSource = null;
    browseSource("");
  });
  document.getElementById("source-back").addEventListener("click", () => {
    if (state.sourceParent !== null) browseSource(state.sourceParent);
  });
  ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (event) => {
    event.preventDefault();
    zone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (event) => {
    event.preventDefault();
    zone.classList.remove("dragging");
  }));
  zone.addEventListener("drop", (event) => {
    if (event.dataTransfer.files.length) {
      input.files = event.dataTransfer.files;
      showSelectedFile(input.files[0]);
    }
  });
  input.addEventListener("change", () => input.files[0] && showSelectedFile(input.files[0]));
  document.getElementById("new-job-form").addEventListener("submit", submitJob);
  document.getElementById("reload-provider-settings").addEventListener("click", loadProviderSettings);
  document.getElementById("tts-voice").addEventListener("change", showVoiceDescription);
}

function showVoiceDescription() {
  const selected = document.getElementById("tts-voice").value;
  const voice = (state.providerVoices || []).find(voice => voice.id === selected);
  document.getElementById("tts-voice-description").textContent = voice
    ? `${voice.source === "cloned" ? "Giọng clone" : "Giọng có sẵn"}: ${voice.name}${voice.description ? ` — ${voice.description}` : ""}`
    : selected ? `Giọng đã chọn: ${selected}. Chưa xác nhận được trong danh sách server; hãy tải lại để kiểm tra.`
      : "Dùng giọng mặc định trong cấu hình máy chủ. Giọng clone đã lưu sẽ xuất hiện trong danh sách khi tải lại.";
}

function ensureExtraStageRoleInputs() {
  const container = document.getElementById("stage-models-extra-grid");
  if (!container || container.childElementCount > 0) return;
  for (const [role, labelText] of EXTRA_STAGE_ROLE_SPECS) {
    const label = document.createElement("label");
    label.className = "field";
    const span = document.createElement("span");
    span.textContent = labelText;
    const input = document.createElement("input");
    input.id = `stage-model-${role}`;
    input.dataset.stageRole = role;
    input.setAttribute("list", `stage-models-${role}`);
    input.maxLength = 200;
    input.placeholder = "Kế thừa LLM mặc định";
    const datalist = document.createElement("datalist");
    datalist.id = `stage-models-${role}`;
    const meta = document.createElement("small");
    meta.id = `stage-meta-${role}`;
    meta.className = "muted";
    label.append(span, input, datalist, meta);
    container.append(label);
  }
}

function speechFeatures(data, model) {
  const entry = Object.entries(data.tts_capabilities || {}).find(([id]) => id.toLowerCase() === model?.toLowerCase());
  const info = entry?.[1] || {};
  return {...info, pcm: Boolean(info.capabilities?.streaming && info.sample_rates?.includes(24000))};
}

async function loadProviderSettings() {
  if (state.providerSettingsLoading) return;
  state.providerSettingsLoading = true;
  const button = document.getElementById("reload-provider-settings");
  const status = document.getElementById("provider-settings-status");
  button.disabled = true;
  status.textContent = "Đang lấy model và giọng đọc từ server…";
  try {
    ensureExtraStageRoleInputs();
    const data = await api("/api/provider-settings");
    const model = document.getElementById("tts-model");
    model.oninput = () => {
      const info = speechFeatures(data, model.value || data.defaults.tts_model);
      state.streamingPreview = info.pcm;
      document.getElementById("voice-library").hidden = !info.capabilities?.voice_enrollment;
      document.getElementById("voice-clean").hidden = !info.capabilities?.denoise;
      document.getElementById("voice-capabilities").textContent = [
        info?.mode, info?.sample_rate && (info.sample_rate / 1000 + " kHz"),
        info?.capabilities?.batching && ("Batch tối đa " + info.max_batch_size),
      ].filter(Boolean).join(" · ");
    };
    for (const kind of ["asr", "llm", "tts"]) {
      const input = document.getElementById(`${kind}-model`);
      if (!state.providerSettingsLoaded && !input.value) input.value = data.defaults[`${kind}_model`] || "";
      input.defaultValue = data.defaults[`${kind}_model`] || "";
      document.getElementById(`${kind}-models`).replaceChildren(...(data.models[kind] || []).map(id => new Option(id, id)));
    }
    const stageModels = data.stage_models || {};
    document.querySelectorAll("[data-stage-role]").forEach((input) => {
      const role = input.dataset.stageRole;
      const datalist = document.getElementById(`stage-models-${role}`);
      const meta = document.getElementById(`stage-meta-${role}`);
      const stage = stageModels[role];
      const choices = (stage && Array.isArray(stage.models) && stage.models.length) ? stage.models : (data.models.llm || []);
      if (datalist) datalist.replaceChildren(...choices.map(id => new Option(id, id)));
      if (stage && !stage.inherited && stage.model) {
        if (!state.providerSettingsLoaded && !input.value) input.value = stage.model;
        input.defaultValue = stage.model;
        input.placeholder = stage.model;
      } else {
        input.defaultValue = "";
        input.placeholder = stage && stage.model ? `Kế thừa LLM mặc định (${stage.model})` : "Kế thừa LLM mặc định";
      }
      if (meta) {
        if (!stage || stage.inherited) {
          meta.textContent = stage && stage.model ? `Kế thừa LLM mặc định (${stage.model})` : "Kế thừa LLM mặc định";
        } else {
          const providerLabel = stage.provider === "llama_cpp_server" ? "Local GGUF" : "HTTP";
          meta.textContent = stage.error ? `${providerLabel} · ${stage.mode} · ${stage.error}` : `${providerLabel} · ${stage.mode}`;
        }
      }
    });
    const select = document.getElementById("tts-voice");
    const wanted = select.value || data.defaults.tts_voice;
    state.providerVoices = data.voices;
    const hasDefault = data.voices.some(voice => voice.id === data.defaults.tts_voice);
    select.replaceChildren(new Option(`Mặc định trên máy chủ (${data.defaults.tts_voice || "chưa đặt"})`, "", !hasDefault));
    for (const [source, label] of [["preset", "Giọng có sẵn"], ["cloned", "Giọng clone"]]) {
      const group = document.createElement("optgroup");
      group.label = label;
      for (const voice of data.voices.filter(voice => voice.source === source)) {
        group.append(new Option(voice.name, voice.id, voice.id === data.defaults.tts_voice));
      }
      if (group.children.length) select.append(group);
    }
    if (wanted && !data.voices.some(voice => voice.id === wanted)) {
      select.append(new Option(`${wanted} — chưa xác nhận từ server`, wanted));
    }
    select.value = wanted || "";
    showVoiceDescription();
    const labels = {asr_models: "Model ASR", llm_models: "Model LLM", tts_models: "Model TTS", tts_voices: "Giọng TTS"};
    const errors = Object.entries(data.errors).map(([key, message]) => `${labels[key]}: ${message}`);
    const presets = data.voices.filter(voice => voice.source === "preset").length;
    status.textContent = errors.length ? errors.join(" · ") : `Đã tải ${presets} giọng có sẵn và ${data.voices.length - presets} giọng clone.`;
    model.oninput();
    state.providerSettingsLoaded = true;
  } catch (error) {
    status.textContent = `${error.message}. Có thể dùng cấu hình mặc định hoặc tải lại danh sách.`;
  } finally {
    state.providerSettingsLoading = false;
    button.disabled = false;
  }
}

function showSelectedFile(file) {
  document.getElementById("upload-zone").classList.add("has-file");
  document.getElementById("upload-title").textContent = file.name;
  document.getElementById("upload-subtitle").textContent = `${formatBytes(file.size)} · sẵn sàng tải lên`;
}

function setSourceMode(mode) {
  if (mode === "host" && !(state.meta.trusted_dirs || []).length) mode = "upload";
  state.sourceMode = mode;
  document.querySelectorAll("[data-source-mode]").forEach((button) => {
    const active = button.dataset.sourceMode === mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.getElementById("host-source-panel").hidden = mode !== "host";
  document.getElementById("upload-zone").hidden = mode !== "upload";
  document.getElementById("url-source-panel").hidden = mode !== "url";
  document.getElementById("video-url").disabled = mode !== "url";
  document.getElementById("video-url").required = mode === "url";
}

function configureSources() {
  if (state.sourcesConfigured) return;
  const roots = state.meta.trusted_dirs || [];
  const select = document.getElementById("trusted-root");
  select.innerHTML = roots.map((root) => `<option value="${root.id}">${escapeHtml(root.name)}</option>`).join("");
  const hostTab = document.querySelector('[data-source-mode="host"]');
  hostTab.disabled = roots.length === 0;
  state.sourcesConfigured = true;
  if (roots.length) {
    state.sourceRoot = Number(roots[0].id);
    setSourceMode("host");
    browseSource("");
  } else {
    setSourceMode("upload");
  }
}

async function browseSource(path) {
  const browser = document.getElementById("source-browser");
  browser.innerHTML = '<div class="skeleton"></div>';
  try {
    const listing = await api(`/api/sources?root_id=${state.sourceRoot}&path=${encodeURIComponent(path)}`);
    state.sourcePath = listing.path;
    state.sourceParent = listing.parent;
    document.getElementById("source-breadcrumb").textContent = `/${listing.path}`;
    document.getElementById("source-back").disabled = listing.parent === null;
    browser.innerHTML = listing.entries.length ? listing.entries.map((entry) => {
      const selected = state.selectedSource?.path === entry.path ? " selected" : "";
      const icon = entry.type === "directory" ? "▸" : "▶";
      const meta = entry.type === "directory" ? "Thư mục" : formatBytes(entry.size);
      return `<button type="button" class="source-entry${selected}" data-type="${entry.type}" data-path="${escapeHtml(entry.path)}" data-name="${escapeHtml(entry.name)}">
        <span class="source-entry-icon">${icon}</span><span class="source-entry-name">${escapeHtml(entry.name)}</span><span class="source-entry-meta">${meta}</span>
      </button>`;
    }).join("") : '<div class="source-browser-empty">Không có video trong thư mục này.</div>';
    browser.querySelectorAll(".source-entry").forEach((entry) => {
      entry.addEventListener("click", () => {
        if (entry.dataset.type === "directory") {
          browseSource(entry.dataset.path);
          return;
        }
        state.selectedSource = { path: entry.dataset.path, name: entry.dataset.name };
        browser.querySelectorAll(".selected").forEach((item) => item.classList.remove("selected"));
        entry.classList.add("selected");
        const selection = document.getElementById("source-selection");
        selection.className = "source-selection ready";
        selection.textContent = `Đã chọn: ${entry.dataset.name}`;
      });
    });
  } catch (error) {
    browser.innerHTML = `<div class="source-browser-empty">${escapeHtml(error.message)}</div>`;
  }
}

async function submitJob(event) {
  event.preventDefault();
  const file = document.getElementById("video-file").files[0];
  const videoUrl = document.getElementById("video-url").value.trim();
  if (state.sourceMode === "url" && !videoUrl) {
    return toast("Hãy nhập link video YouTube.", true);
  }
  if (state.sourceMode === "host" && !state.selectedSource) {
    return toast("Hãy chọn một video trong thư mục trên máy chủ.", true);
  }
  if (state.sourceMode === "upload" && !file) {
    return toast("Hãy chọn một video để tải lên.", true);
  }
  if (state.creating) return;
  const button = event.submitter || event.target.querySelector('[type="submit"]');
  state.creating = true;
  const status = document.getElementById("upload-status");
  const providerMode = document.getElementById("provider-mode").value;
  const glossaryReview = document.getElementById("glossary-review").checked;
  const domain = document.getElementById("domain").value.trim();
  const profile = document.getElementById("domain-profile").value.trim();
  const jobTitle = document.getElementById("job-title").value.trim();
  const jobTags = document.getElementById("job-tags").value
    .split(/[,;\n]+/)
    .map((item) => item.trim())
    .filter(Boolean);
  const jobMetaPayload = {};
  if (jobTitle) jobMetaPayload.title = jobTitle;
  if (jobTags.length) jobMetaPayload.tags = jobTags;
  const providerSelection = Object.fromEntries(PROVIDER_FIELDS.map(name => [name, document.getElementById(name.replace("_", "-")).value.trim() || null]));
  const stageModels = {};
  document.querySelectorAll("[data-stage-role]").forEach((input) => {
    const val = input.value.trim();
    if (val) stageModels[input.dataset.stageRole] = val;
  });
  if (Object.keys(stageModels).length) providerSelection.stage_models = stageModels;

  button.disabled = true;
  status.textContent = state.sourceMode === "host"
    ? "Đang tạo job từ video trên host..."
    : state.sourceMode === "url" ? "Đang tạo job từ link YouTube..." : `Đang tải ${formatBytes(file.size)}...`;
  try {
    let result;
    if (state.sourceMode === "url") {
      result = await api("/api/jobs/from-url", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          url: videoUrl, provider_mode: providerMode, domain: domain || null,
          domain_profile: profile || null, glossary_review: glossaryReview,
          ...jobMetaPayload,
          ...providerSelection,
        }),
      });
    } else if (state.sourceMode === "host") {
      result = await api("/api/jobs/from-source", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          root_id: state.sourceRoot,
          relative_path: state.selectedSource.path,
          provider_mode: providerMode,
          domain: domain || null,
          domain_profile: profile || null,
          glossary_review: glossaryReview,
          ...jobMetaPayload,
          ...providerSelection,
        }),
      });
    } else {
      const params = new URLSearchParams({
        filename: file.name,
        provider_mode: providerMode,
        glossary_review: glossaryReview,
      });
      if (domain) params.set("domain", domain);
      if (profile) params.set("domain_profile", profile);
      if (jobTitle) params.set("title", jobTitle);
      if (jobTags.length) params.set("tags", jobTags.join(","));
      for (const [name, value] of Object.entries(providerSelection)) {
        if (!value) continue;
        params.set(name, name === "stage_models" ? JSON.stringify(value) : value);
      }
      result = await api(`/api/jobs?${params}`, {
        method: "POST",
        headers: { "content-type": file.type || "application/octet-stream" },
        body: file,
      });
    }
    toast(`Đã xếp hàng ${result.job_id}`);
    event.target.reset();
    showVoiceDescription();
    state.selectedSource = null;
    document.getElementById("source-selection").className = "source-selection";
    document.getElementById("source-selection").textContent = "Chưa chọn video trên host.";
    document.getElementById("source-browser").querySelectorAll(".selected").forEach((item) => item.classList.remove("selected"));
    document.getElementById("upload-zone").classList.remove("has-file");
    document.getElementById("upload-title").textContent = "Thả video vào đây";
    document.getElementById("upload-subtitle").textContent = "hoặc nhấp để chọn file từ máy";
    await refreshAll();
    openJob(result.job_id);
  } catch (error) {
    toast(state.sourceMode === "url" && error.status === 422
      ? "Hãy nhập link một video YouTube hợp lệ, không phải playlist hoặc kênh."
      : error.message, true);
  } finally {
    state.creating = false;
    button.disabled = false;
    status.textContent = "";
  }
}

async function refreshAll() {
  if (state.refreshing) return;
  state.refreshing = true;
  const sync = document.getElementById("sync-state");
  sync.classList.add("loading");
  sync.querySelector("b").textContent = "Đang đồng bộ";
  try {
    const requests = [api("/api/jobs"), api("/api/batches")];
    if (!state.metaLoaded) requests.push(api("/api/meta"));
    const [jobs, batches, meta] = await Promise.all(requests);
    state.jobs = jobs.jobs || [];
    state.batches = batches.batches || [];
    if (meta) {
      state.meta = meta;
      state.metaLoaded = true;
    }
    for (const job of state.jobs) {
      const queued = state.queued.get(job.job_id);
      if (queued && (job.status === "running" || job.status === "completed" || job.updated_at !== queued)) state.queued.delete(job.job_id);
    }
    configureSources();
    if (state.searchQuery) await fetchSearchedJobs();
    else renderJobs();
    renderStats();
    const batchSignature = JSON.stringify(state.batches);
    if (state.batchSignature !== batchSignature) { state.batchSignature = batchSignature; renderBatches(); }
    renderReviewSelector(false);
    sync.querySelector("b").textContent = "Đã đồng bộ";
    sync.classList.remove("offline");
    if (state.route.startsWith("#jobs/") && !state.busy) await loadJob(decodeURIComponent(state.route.split("/")[1]), state.route.endsWith("/review"), true);
  } catch (error) {
    sync.querySelector("b").textContent = "Mất kết nối · đang thử lại";
    sync.classList.add("offline");
  } finally {
    sync.classList.remove("loading");
    state.refreshing = false;
  }
}

function renderStats() {
  const count = (status) => state.jobs.filter((job) => job.status === status).length;
  document.getElementById("stat-total").textContent = state.jobs.length;
  document.getElementById("stat-running").textContent = count("running") + count("pending") + count("pause_requested");
  document.getElementById("stat-review").textContent = count("waiting_review");
  document.getElementById("stat-completed").textContent = count("completed");
  document.getElementById("nav-job-count").textContent = state.jobs.length;
  document.getElementById("nav-review-count").textContent = count("waiting_review");
}

function sourceBadgeText(job) {
  if (job.source_type === "youtube") {
    return job.source_channel ? `YouTube · ${job.source_channel}` : "YouTube";
  }
  if (job.source_type === "upload") return "Tải lên";
  if (job.source_type === "host") return "Máy chủ";
  return "";
}

function renderJobs() {
  const query = document.getElementById("job-search").value.trim();
  const tokens = tokenizeSearchQuery(query);
  const sourceType = document.getElementById("source-filter")?.value || "";
  const status = document.getElementById("status-filter").value;
  const usingServerResults = Boolean(query && Array.isArray(state.searchResults));
  const pool = usingServerResults ? state.searchResults : state.jobs;

  let jobs = pool
    .filter((job) => !sourceType || job.source_type === sourceType)
    .filter((job) => !status || (job.interrupted_recoverable ? "interrupted" : job.status) === status);

  if (!usingServerResults && tokens.length) {
    jobs = jobs.filter((job) => {
      const hay = normalizeSearchText([
        job.job_id,
        job.video_name,
        job.auto_title_vi,
        job.content_summary,
        job.source_channel,
        job.youtube_id,
        job.domain,
        ...(job.tags || []),
        ...(job.keywords || []),
        job.current_stage,
      ].join(" "));
      return tokens.every((token) => hay.includes(token));
    });
  }
  if (!usingServerResults) {
    jobs = [...jobs].sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
  }

  const jobsSig = JSON.stringify([
    query,
    sourceType,
    status,
    jobs.map((job) => [
      job.job_id,
      job.video_name,
      job.auto_title_vi,
      job.content_summary,
      job.status,
      job.interrupted_recoverable,
      job.current_stage,
      job.progress,
      job.completed_stages,
      job.total_stages,
      job.updated_at,
      job.has_output,
      job.match_source,
      job.match_snippet,
      job.batch_id,
      job.source_type,
      job.source_channel,
      job.domain,
      (job.tags || []).join(","),
    ]),
  ]);
  if (state.jobsRenderSignature === jobsSig) return;
  state.jobsRenderSignature = jobsSig;

  const body = document.getElementById("jobs-body");
  body.innerHTML = jobs.map((job) => {
    const displayStatus = job.interrupted_recoverable ? "interrupted" : job.status;
    const statusClass = job.interrupted_recoverable ? "failed" : safeClass(job.status);
    const subtitle = job.auto_title_vi && job.auto_title_vi !== job.video_name
      ? job.auto_title_vi
      : (job.content_summary ? (job.content_summary.length > 110 ? `${job.content_summary.slice(0, 107)}...` : job.content_summary) : "");
    const sourceText = sourceBadgeText(job);
    const chips = [
      sourceText ? `<span class="meta-chip${job.source_type === "youtube" ? " youtube" : ""}">${escapeHtml(sourceText)}</span>` : "",
      job.domain && job.domain !== "generic" ? `<span class="meta-chip">${escapeHtml(job.domain)}</span>` : "",
      ...(job.tags || []).slice(0, 3).map((tag) => `<span class="meta-chip tag">#${escapeHtml(tag)}</span>`),
      job.batch_id ? `<span class="meta-chip">${escapeHtml(job.batch_id)}</span>` : "",
    ].filter(Boolean).join("");
    const snippetHtml = job.match_snippet
      ? `<div class="match-snippet"><span>${escapeHtml(job.match_source || "Khớp")}</span> ${escapeHtml(job.match_snippet)}</div>`
      : "";
    return `<tr data-job="${escapeHtml(job.job_id)}">
      <td><div class="job-id"><strong>${escapeHtml(job.video_name || "Video chưa xác định")}</strong>${subtitle ? `<div class="job-subtitle">${escapeHtml(subtitle)}</div>` : ""}<div class="job-meta-chips">${chips}<small>${escapeHtml(job.job_id)}</small></div>${snippetHtml}</div></td>
      <td><span class="badge ${statusClass}">${labels[displayStatus] || displayStatus}</span></td>
      <td><span class="stage-name">${formatStage(job.current_stage)}</span></td>
      <td><div class="progress"><div class="progress-track"><div class="progress-fill" style="width:${Number(job.progress || 0)}%"></div></div><small>${job.completed_stages || 0}/${job.total_stages || 8} bước hoàn tất</small></div></td>
      <td>${formatDate(job.updated_at)}</td>
      <td><button class="row-action" aria-label="Mở chi tiết ${escapeHtml(job.video_name || job.job_id)}">${job.status === "waiting_review" ? "Duyệt" : job.has_output ? "Xem kết quả" : "Theo dõi"}</button></td>
    </tr>`;
  }).join("");
  body.querySelectorAll("tr").forEach((row) => row.addEventListener("click", () => openJob(row.dataset.job, state.jobs.find(j => j.job_id === row.dataset.job)?.status === "waiting_review")));
  document.getElementById("jobs-empty").hidden = jobs.length > 0;
}

function renderJobHeading(job) {
  const jobId = job.job_id;
  const heading = document.getElementById("job-heading");
  if (!heading) return;
  const sourceText = sourceBadgeText(job);
  const safeYoutubeUrl = job.source_url && /^https?:\/\//i.test(job.source_url) ? job.source_url : "";
  const chips = [
    sourceText ? `<span class="meta-chip${job.source_type === "youtube" ? " youtube" : ""}">${escapeHtml(sourceText)}</span>` : "",
    job.domain && job.domain !== "generic" ? `<span class="meta-chip">${escapeHtml(job.domain)}</span>` : "",
    ...(job.tags || []).map((tag) => `<span class="meta-chip tag">#${escapeHtml(tag)}</span>`),
  ].filter(Boolean).join("");
  const summaryHtml = (job.auto_title_vi || job.content_summary || (job.keywords || []).length)
    ? `<div class="summary-card">
        ${job.auto_title_vi ? `<div class="summary-title"><strong>Gợi ý tiếng Việt:</strong> ${escapeHtml(job.auto_title_vi)}${job.auto_title_vi !== job.video_name ? ` <button type="button" class="button small" id="apply-auto-title">Dùng làm tên công việc</button>` : ""}</div>` : ""}
        ${job.content_summary ? `<p class="summary-text">${escapeHtml(job.content_summary)}</p>` : ""}
        ${(job.keywords || []).length ? `<div class="summary-keywords">${job.keywords.map((kw) => `<span class="meta-chip">${escapeHtml(kw)}</span>`).join("")}</div>` : ""}
      </div>`
    : "";
  heading.innerHTML = `<div class="detail-head">
    <div class="detail-head-top">
      <div>
        <p class="eyebrow">Công việc</p>
        <h2>${escapeHtml(job.video_name || jobId)}</h2>
        <p class="detail-job-id">${escapeHtml(jobId)}${safeYoutubeUrl ? ` · <a href="${escapeHtml(safeYoutubeUrl)}" target="_blank" rel="noopener noreferrer">Mở YouTube ↗</a>` : ""}</p>
      </div>
      <div class="detail-actions">
        <span class="badge ${safeClass(job.interrupted_recoverable ? "failed" : job.status)}">${labels[job.interrupted_recoverable ? "interrupted" : job.status] || escapeHtml(job.status)}</span>
        <button type="button" class="button" id="edit-metadata-btn">Sửa tên / thẻ</button>
        <button type="button" class="button" id="suggest-metadata-btn">Gợi ý tên &amp; tóm tắt</button>
      </div>
    </div>
    ${chips ? `<div class="detail-meta-bar">${chips}</div>` : ""}
    ${job.notes ? `<p class="detail-notes"><strong>Ghi chú:</strong> ${escapeHtml(job.notes)}</p>` : ""}
    ${summaryHtml}
    <form id="metadata-editor-form" class="metadata-editor" hidden>
      <div class="form-grid">
        <label class="field"><span>Tên công việc</span><input id="meta-edit-title" maxlength="500" value="${escapeHtml(job.video_name || "")}"></label>
        <label class="field"><span>Thẻ gắn nhãn (cách nhau bởi dấu phẩy)</span><input id="meta-edit-tags" maxlength="400" value="${escapeHtml((job.tags || []).join(", "))}"></label>
      </div>
      <label class="field"><span>Ghi chú</span><textarea id="meta-edit-notes" rows="2" maxlength="1000">${escapeHtml(job.notes || "")}</textarea></label>
      <div class="metadata-editor-actions">
        <button type="button" class="button" id="cancel-metadata-btn">Hủy</button>
        <button type="submit" class="button primary" id="save-metadata-btn">Lưu thông tin</button>
      </div>
    </form>
  </div>`;

  const initialTitle = String(job.video_name || "").trim();
  const editorForm = document.getElementById("metadata-editor-form");
  document.getElementById("edit-metadata-btn")?.addEventListener("click", () => {
    editorForm.hidden = !editorForm.hidden;
    if (!editorForm.hidden) document.getElementById("meta-edit-title")?.focus();
  });
  document.getElementById("cancel-metadata-btn")?.addEventListener("click", () => {
    editorForm.hidden = true;
  });
  editorForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.busy) return;
    state.busy = true;
    const btn = document.getElementById("save-metadata-btn");
    btn.disabled = true;
    try {
      const nextTitle = document.getElementById("meta-edit-title").value.trim();
      const patchBody = {
        tags: document.getElementById("meta-edit-tags").value.split(/[,;\n]+/).map((s) => s.trim()).filter(Boolean),
        notes: document.getElementById("meta-edit-notes").value.trim() || null,
      };
      if (nextTitle !== initialTitle) {
        patchBody.video_title = nextTitle || null;
      }
      const updated = await api(`/api/jobs/${encodeURIComponent(jobId)}/metadata`, {
        method: "PATCH",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(patchBody),
      });
      state.selectedJob = { ...job, ...updated };
      editorForm.hidden = true;
      toast("Đã cập nhật thông tin công việc.");
      renderJobHeading(state.selectedJob);
      await refreshAll();
    } catch (error) {
      toast(error.message, true);
    } finally {
      state.busy = false;
      btn.disabled = false;
    }
  });
  document.getElementById("suggest-metadata-btn")?.addEventListener("click", async (event) => {
    const btn = event.currentTarget;
    if (state.busy) return;
    state.busy = true;
    btn.disabled = true;
    try {
      const res = await api(`/api/jobs/${encodeURIComponent(jobId)}/suggest-metadata`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ use_llm: true, apply_title: false }),
      });
      state.selectedJob = { ...job, ...res.job };
      toast(res.mode === "llm" ? "Đã tạo gợi ý tên & tóm tắt bằng AI." : "Đã tạo tóm tắt nhanh từ nội dung.");
      renderJobHeading(state.selectedJob);
      await refreshAll();
    } catch (error) {
      toast(error.message, true);
    } finally {
      state.busy = false;
      btn.disabled = false;
    }
  });
  document.getElementById("apply-auto-title")?.addEventListener("click", async (event) => {
    const btn = event.currentTarget;
    if (state.busy || !job.auto_title_vi) return;
    state.busy = true;
    btn.disabled = true;
    try {
      const updated = await api(`/api/jobs/${encodeURIComponent(jobId)}/metadata`, {
        method: "PATCH",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ video_title: job.auto_title_vi }),
      });
      state.selectedJob = { ...job, ...updated };
      toast("Đã áp dụng tiêu đề tiếng Việt.");
      renderJobHeading(state.selectedJob);
      await refreshAll();
    } catch (error) {
      toast(error.message, true);
    } finally {
      state.busy = false;
      btn.disabled = false;
    }
  });
}

async function loadJob(jobId, review = false, polling = false) {
  const epoch = state.epoch;
  const detail = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
  if (epoch !== state.epoch) return;
  const job = {...state.jobs.find(j => j.job_id === jobId), ...detail};
  state.selectedJob = job;
  const container = document.getElementById("job-detail");
  if (!polling || container.dataset.job !== jobId) {
    container.dataset.job = jobId;
    container.innerHTML = `<div id="job-heading"></div><div class="job-layout"><aside class="panel job-progress"><h3>Tiến trình xử lý</h3><p id="step-count"></p><details><summary>Xem từng bước xử lý</summary><div id="stage-list"></div></details></aside><div class="job-workspace"><div id="job-action" class="panel"></div><div id="job-output" class="panel"></div></div></div>`;
  }
  const completed = Object.keys(STAGES).filter(name => job.stages?.[name]?.status === "completed").length;
  const existingEditor = document.getElementById("metadata-editor-form");
  const isEditingMeta = Boolean(polling && existingEditor && !existingEditor.hidden);
  const headingSig = JSON.stringify([
    job.job_id,
    job.video_name,
    job.status,
    job.interrupted_recoverable,
    job.source_type,
    job.source_channel,
    job.source_url,
    job.domain,
    job.tags,
    job.notes,
    job.auto_title_vi,
    job.content_summary,
    job.keywords,
  ]);
  const headingEl = document.getElementById("job-heading");
  if (!isEditingMeta && (!polling || headingEl?.dataset.signature !== headingSig)) {
    renderJobHeading(job);
    if (headingEl) headingEl.dataset.signature = headingSig;
  }
  const stageSig = JSON.stringify(job.stages || {});
  const stageList = document.getElementById("stage-list");
  if (stageList && (!polling || stageList.dataset.signature !== stageSig)) {
    stageList.dataset.signature = stageSig;
    document.getElementById("step-count").textContent = `${completed}/8 bước hoàn tất · không phải ước tính thời gian`;
    stageList.innerHTML = Object.entries(STAGES).map(([name, label], index) => {
      const stage = job.stages?.[name] || {};
      return `<div class="stage-row"><span class="stage-mark ${safeClass(stage.status)}">${stage.status === "completed" ? "✓" : index + 1}</span><strong>${label}${Number.isInteger(stage.total) && stage.total > 0 ? `<small>${stage.done || 0}/${stage.total}</small>` : ""}</strong><span class="badge ${safeClass(stage.status)}">${labels[stage.status] || "Đang chờ"}</span></div>`;
    }).join("");
  }
  const queued = state.queued.has(jobId);
  const active = queued || (!job.interrupted_recoverable && ["running", "pending", "pause_requested"].includes(job.status));
  const signature = JSON.stringify([job.status, job.interrupted_recoverable, job.tts_review_recoverable, job.last_error, queued, review]);
  const action = document.getElementById("job-action");
  if (action.dataset.signature !== signature) {
    action.dataset.signature = signature;
    const isWfPhase = ["source", "script", "audio"].includes(job.review_kind);
    action.innerHTML = active ? `<h3>${queued ? "Đã xếp hàng tiếp tục" : "Đang xử lý video"}</h3><p>Trạng thái tự cập nhật. Bạn có thể quay lại danh sách công việc.</p>` :
      isWfPhase ? `<h3>Quy trình lồng tiếng đang chờ duyệt</h3><p>Thực hiện kiểm tra và bấm nút xác nhận ở thanh workflow phía trên.</p><button class="button primary" id="scroll-to-workflow">Đi đến thanh workflow ↑</button>` :
      job.status === "waiting_review" || job.tts_review_recoverable ? `<h3>Cần bạn duyệt nội dung</h3><p>Lưu quyết định để tiếp tục từ bước đang chờ.</p><button class="button primary" id="detail-review">${review ? "Tải lại nội dung duyệt" : "Mở phần duyệt"}</button>` :
      job.status === "completed" ? '<h3>Xử lý hoàn tất</h3><p>Xem kết quả và thông tin kiểm tra bên dưới.</p>' :
      `<h3>${job.interrupted_recoverable ? "Bị gián đoạn" : "Xử lý bị dừng"} tại ${formatStage(job.current_stage)}</h3><p>${escapeHtml(job.last_error || "Checkpoint hiện có được giữ lại để tiếp tục.")}</p>${resumeControls(job)}`;
    document.getElementById("scroll-to-workflow")?.addEventListener("click", () => {
      document.getElementById("review-workflow")?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
    document.getElementById("detail-review")?.addEventListener("click", () => {
      if (review) { if (!state.dirty || window.confirm("Bỏ thay đổi chưa lưu và tải lại?")) { state.dirty = false; loadReview(jobId); } }
      else openJob(jobId, true);
    });
    bindResume(job);
  }
  const output = document.getElementById("job-output");
  const outputSignature = `${Boolean(job.has_output)}:${job.updated_at}`;
  if (output.dataset.available !== outputSignature) {
    output.dataset.available = outputSignature;
    output.innerHTML = job.has_output ? `<h3>Kết quả</h3><p>Chọn “Bản lồng tiếng hiện tại” trong trình biên tập để xem và so sánh với nguồn.</p><div class="output-downloads"><a class="button primary" href="/api/jobs/${encodeURIComponent(jobId)}/output" download>Tải video</a><span id="studio-downloads"></span></div><div id="job-qa"></div>` : '<h3>Kết quả</h3><p>Chưa có video đầu ra. Kết quả xuất hiện khi phối âm hoàn tất.</p>';
    if (job.has_output) api(`/api/jobs/${encodeURIComponent(jobId)}/qa`).then(qa => {
      if (epoch === state.epoch && document.getElementById("job-qa")) document.getElementById("job-qa").innerHTML = `<div class="qa-summary"><div><strong>${Number(qa.cues_total || 0)}</strong><span>Câu đã tạo giọng</span></div><div><strong>${Number(qa.tts_overflow_segments || 0)}</strong><span>Câu vượt thời lượng</span></div><div><strong>${Number(qa.max_overflow_ms || 0)} ms</strong><span>Vượt nhiều nhất</span></div></div><button class="button" id="qa-find-cues">Xem câu có cảnh báo</button><details><summary>Chi tiết kiểm tra</summary><pre>${escapeHtml(JSON.stringify(qa, null, 2))}</pre></details>`;
      document.getElementById("qa-find-cues")?.addEventListener("click", () => { const filter = document.getElementById("studio-filter"); if (filter) { filter.value = "warning"; filter.dispatchEvent(new Event("change")); document.getElementById("studio-cues").scrollIntoView({behavior:"smooth",block:"center"}); } });
    }).catch(error => { if (error.status !== 404 && epoch === state.epoch) toast("Chưa tải được QA: " + error.message, true); });
  }
  await Studio.mount(job, polling);
  await ReviewWorkflow.mount(job);
  if (review && !active && state.reviewJob !== jobId) await loadReview(jobId);
}
function resumeControls(job) {
  return `<div class="resume-box"><details><summary>Tùy chọn tiếp tục nâng cao</summary><div class="resume-options"><select id="resume-stage" aria-label="Bước chạy lại" ${job.interrupted_recoverable ? "disabled" : ""}><option value="">Tự động từ checkpoint</option>${Object.entries(STAGES).map(([key, label]) => `<option value="${key}">${label}</option>`).join("")}</select><label><input type="checkbox" id="resume-no-cache" ${job.interrupted_recoverable ? "disabled" : ""}> Bỏ cache</label></div></details><button class="button" id="preview-resume">Xem kế hoạch tiếp tục</button><div id="resume-plan" role="status"></div><button class="button primary" id="resume-button" hidden>${job.interrupted_recoverable ? "Khôi phục & tiếp tục" : "Tiếp tục xử lý"}</button></div>`;
}
function bindResume(job) {
  const preview = document.getElementById("preview-resume");
  if (!preview) return;
  let approvedParams = new URLSearchParams({no_cache: "false"});
  const resumeButton = document.getElementById("resume-button");
  resumeButton.hidden = false;
  document.getElementById("resume-plan").textContent = "Có thể tiếp tục ngay với checkpoint và cache hợp lệ. Xem kế hoạch nếu muốn đổi tùy chọn nâng cao.";
  const reset = () => { approvedParams = null; resumeButton.hidden = true; document.getElementById("resume-plan").textContent = "Hãy xem lại kế hoạch sau khi đổi tùy chọn."; };
  document.getElementById("resume-stage").addEventListener("change", reset);
  document.getElementById("resume-no-cache").addEventListener("change", reset);
  preview.addEventListener("click", async () => {
    if (state.busy) return;
    state.busy = true; preview.disabled = true;
    const epoch = state.epoch;
    const params = new URLSearchParams({no_cache: document.getElementById("resume-no-cache").checked});
    const stage = document.getElementById("resume-stage").value;
    if (stage) params.set("from_stage", stage);
    try {
      const plan = await api(`/api/jobs/${encodeURIComponent(job.job_id)}/resume-plan?${params}`);
      if (epoch !== state.epoch) return;
      approvedParams = params;
      document.getElementById("resume-plan").textContent = plan.already_completed ? "Công việc đã hoàn tất, không cần tiếp tục." : `Chạy từ ${formatStage(plan.start_stage)}. ${plan.reason || ""}${params.get("no_cache") === "true" ? " Sẽ bỏ cache." : " Giữ cache hợp lệ."}`;
      document.getElementById("resume-button").hidden = Boolean(plan.already_completed || !plan.start_stage);
    } catch(error) { toast(error.message, true); }
    finally { state.busy = false; preview.disabled = false; }
  });
  document.getElementById("resume-button").addEventListener("click", async () => {
    if (state.busy || state.queued.has(job.job_id) || !approvedParams) return;
    state.busy = true;
    const button = document.getElementById("resume-button"); button.disabled = true;
    try {
      if (job.interrupted_recoverable) await api(`/api/jobs/${encodeURIComponent(job.job_id)}/recover-interrupted`, {method:"POST"});
      await api(`/api/jobs/${encodeURIComponent(job.job_id)}/resume?${approvedParams}`, {method:"POST"});
      state.queued.set(job.job_id, job.updated_at); state.dirty = false;
      toast("Đã xếp hàng tiếp tục xử lý.");
      state.busy = false;
      if (state.route.endsWith("/review")) openJob(job.job_id); else await loadJob(job.job_id);
    } catch(error) { toast(error.message, true); button.disabled = false; }
    finally { state.busy = false; }
  });
}

function renderReviewSelector() {
  const reviewJobs = state.jobs.filter(job => job.status === "waiting_review" || job.tts_review_recoverable);
  const select = document.getElementById("review-job-select");
  select.innerHTML = '<option value="">Chọn công việc cần duyệt</option>' + reviewJobs.map(job => `<option value="${escapeHtml(job.job_id)}">${escapeHtml(job.video_name || job.job_id)}</option>`).join("");
  document.getElementById("review-queue").innerHTML = reviewJobs.length ? reviewJobs.map(job => `<article class="panel queue-item"><div><h3>${escapeHtml(job.video_name || job.job_id)}</h3><p>${formatStage(job.current_stage)} · ${escapeHtml(job.job_id)}</p></div><button class="button primary" data-review-job="${escapeHtml(job.job_id)}">Duyệt ngay →</button></article>`).join("") : '<div class="panel empty-state"><h3>Không có công việc cần duyệt</h3><p>Các nội dung cần xác nhận sẽ xuất hiện tại đây.</p></div>';
  document.querySelectorAll("[data-review-job]").forEach(button => button.addEventListener("click", () => openJob(button.dataset.reviewJob, true)));
}

async function loadReview(jobId) {
  if (!jobId) return renderNoReview();
  const container = document.getElementById("review-content");
  const job = state.selectedJob?.job_id === jobId ? state.selectedJob : state.jobs.find((item) => item.job_id === jobId);
  const epoch = state.epoch;
  state.reviewJob = jobId; state.dirty = false; state.cueDrafts.clear();
  document.getElementById("job-review").hidden = false;
  document.getElementById("review-notice").textContent = "";
  container.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div>';
  if (job?.tts_review_recoverable) {
    return renderTTSRecovery(jobId);
  }
  try {
    if (["source", "script", "audio"].includes(job?.review_kind)) {
      container.innerHTML = "<p>Duyệt nội dung trong vùng workflow phía trên.</p>";
    } else if (job?.review_kind === "tts") {
      const loaded = await api(`/api/jobs/${encodeURIComponent(jobId)}/tts-review`);
      if (epoch !== state.epoch) return;
      state.review = loaded;
      renderTTSReview(jobId);
    } else if (job?.review_kind === "glossary") {
      const loaded = await api(`/api/jobs/${encodeURIComponent(jobId)}/glossary-review`);
      if (epoch !== state.epoch) return;
      state.review = loaded; state.reviewBaseline = JSON.stringify(loaded);
      renderGlossaryReview(jobId);
    } else {
      const loaded = await api(`/api/jobs/${encodeURIComponent(jobId)}/review`);
      if (epoch !== state.epoch) return;
      state.review = loaded; state.reviewBaseline = JSON.stringify(loaded);
      renderReview(jobId);
    }
  } catch (error) {
    if (epoch !== state.epoch) return;
    container.innerHTML = `<div class="empty-state"><h3>Không đọc được review</h3><p>${escapeHtml(error.message)}</p></div>`;
  }
}

function renderNoReview() {
  document.getElementById("review-content").innerHTML = '<div class="panel empty-state"><div class="empty-icon">✓</div><h3>Không có checkpoint chờ duyệt</h3><p>Các job mới cần xác nhận sẽ xuất hiện tại đây.</p></div>';
}

function renderTTSRecovery(jobId) {
  document.getElementById("review-content").innerHTML = `<div class="panel empty-state">
    <div class="empty-icon">↻</div><h3>Khôi phục TTS review</h3>
    <p>Đọc manifest, quality report và WAV attempt hiện có. Bước này không gọi lại provider hoặc tổng hợp âm thanh.</p>
    <button class="button primary" id="recover-tts-review">Khôi phục review</button>
  </div>`;
  document.getElementById("recover-tts-review").addEventListener("click", async (event) => {
    event.currentTarget.disabled = true;
    try {
      await api(`/api/jobs/${encodeURIComponent(jobId)}/tts-review/recover`, { method: "POST" });
      toast("Đã khôi phục TTS review từ audio hiện có.");
      await refreshAll();
      document.getElementById("review-job-select").value = jobId;
      await loadReview(jobId);
    } catch (error) {
      toast(error.message, true);
      event.currentTarget.disabled = false;
    }
  });
}

function renderQualityAttempts(cue) {
  const qualityAttempts = cue.quality_attempts || [];
  if (!qualityAttempts.length) return `<p class="tts-warning">Không có quality attempts.</p>`;
  const rows = qualityAttempts.map((attempt, index) => {
    const warnings = (attempt.warnings || []).join(", ") || "Không có";
    const provider = attempt.provider_metadata && Object.keys(attempt.provider_metadata).length
      ? `<details class="quality-provider"><summary>Provider metadata</summary><pre>${escapeHtml(JSON.stringify(attempt.provider_metadata, null, 2))}</pre></details>`
      : "";
    return `<article class="quality-attempt">
      <div class="row-between"><strong>Quality attempt ${attempt.attempt ?? index + 1}</strong><span>${attempt.ok === true ? "Audio đạt" : attempt.ok === false ? "Audio lỗi" : "Chưa đánh giá"} · ${attempt.semantic_ok === true ? "Semantic đạt" : attempt.semantic_ok === false ? "Semantic mismatch" : "Chưa có semantic"}</span></div>
      <p><b>Audio:</b> ${escapeHtml(attempt.audio_path || "Không có file")} · <b>Duration:</b> ${Number(attempt.duration_ms || 0)} ms</p>
      <p><b>ASR:</b> ${escapeHtml(attempt.asr_transcript || "Không có ASR transcript")}</p>
      <p><b>Metrics:</b> CER ${formatMetric(attempt.cer)} · Recall ${formatMetric(attempt.token_recall)} · RMS ${formatMetric(attempt.rms)} · Peak ${formatMetric(attempt.peak)}</p>
      <p><b>Waveform:</b> clipped ${formatMetric(attempt.clipped_sample_ratio)} · leading ${Number(attempt.leading_silence_ms || 0)} ms · trailing ${Number(attempt.trailing_silence_ms || 0)} ms · internal max ${Number(attempt.max_internal_silence_ms || 0)} ms</p>
      <p class="${warnings === "Không có" ? "" : "tts-warning"}"><b>Warnings:</b> ${escapeHtml(warnings)}</p>
      ${provider}
    </article>`;
  }).join("");
  return `<details class="quality-history"><summary>Chi tiết ${qualityAttempts.length} lần tạo giọng</summary><div class="quality-attempt-list">${rows}</div></details>`;
}


function renderTTSReview(jobId) {
  const review = state.review || {};
  const cues = review.cues || [];
  const pending = cues.filter((cue) => cue.status !== "resolved").length;
  const content = document.getElementById("review-content");
  if (!cues.some(cue => cue.cue_id === state.activeCue)) state.activeCue = cues.find(cue => cue.status !== "resolved")?.cue_id || cues[0]?.cue_id;
  content.innerHTML = `<div class="tts-review-summary"><strong>${pending} câu cần xử lý</strong><span>Nghe, so sánh và quyết định từng câu</span></div><div class="tts-split"><nav class="cue-list" aria-label="Danh sách câu"><label>Tìm câu<input id="cue-search" type="search" value="${escapeHtml(state.cueSearch || "")}" placeholder="Nội dung hoặc mã câu"></label><div id="cue-items"></div></nav><div class="cue-detail">` + cues.map((cue, index) => {
    if (cue.cue_id !== state.activeCue) return "";
    const resolved = cue.status === "resolved";
    const previous = cue.previous_cue ? `${cue.previous_cue.cue_id} · ${cue.previous_cue.spoken_text || cue.previous_cue.display_text}` : "Không có";
    const next = cue.next_cue ? `${cue.next_cue.cue_id} · ${cue.next_cue.spoken_text || cue.next_cue.display_text}` : "Không có";
    const attempts = (cue.attempts || []).map((attempt, attemptIndex) => {
      const transcript = attempt.asr_transcript || "Không có ASR transcript";
      const metrics = `CER ${formatMetric(attempt.cer)} · Recall ${formatMetric(attempt.token_recall)}`;
      const warnings = (attempt.warnings || []).join(", ");
      const semanticValid = attempt.semantic_ok === false && attempt.ok === true && Boolean(String(attempt.asr_transcript || "").trim()) && Number(attempt.duration_ms) > 0;
      return `<label class="tts-attempt ${attempt.semantic_ok === false ? "semantic-mismatch" : ""}">
        <input type="radio" name="attempt-${escapeHtml(cue.cue_id)}" value="${escapeHtml(attempt.attempt_id)}" aria-label="Chọn attempt ${attempt.attempt ?? attemptIndex + 1} cho ${escapeHtml(cue.cue_id)}" ${resolved || !semanticValid ? "disabled" : ""}>
        <div class="tts-attempt-body"><div class="row-between"><strong>Attempt ${attempt.attempt ?? attemptIndex + 1}</strong><span>${metrics}</span></div>
          <audio controls preload="metadata" data-tts-attempt aria-label="Nghe audio attempt ${attempt.attempt ?? attemptIndex + 1} của ${escapeHtml(cue.cue_id)}" src="/api/jobs/${encodeURIComponent(jobId)}/tts-review/audio/${encodeURIComponent(cue.cue_id)}/${encodeURIComponent(attempt.attempt_id)}"></audio>
          <p><b>ASR:</b> ${escapeHtml(transcript)}</p>
          ${warnings ? `<p class="tts-warning">Waveform: ${escapeHtml(warnings)}</p>` : ""}
        </div>
      </label>`;
    }).join("");
    const acceptAllowed = (cue.allowed_actions || []).includes("accept_semantic");
    return `<article class="review-card tts-review-card ${resolved ? "resolved" : ""}" data-cue="${escapeHtml(cue.cue_id)}">
      <div class="review-time">${formatTime(cue.start_ms)}<br>→ ${formatTime(cue.end_ms)}<br><span>${index + 1}/${cues.length}</span></div>
      <div class="tts-review-body">
        <div class="row-between"><div><p class="eyebrow">${escapeHtml(cue.error_code || "TTS review")}</p><h3>${escapeHtml(cue.cue_id)}</h3></div><span class="badge ${resolved ? "completed" : "waiting_review"}">${resolved ? "Đã xử lý" : "Chờ quyết định"}</span></div>
        <div class="tts-context"><p><b>Nguồn:</b> ${escapeHtml(cue.source_text)}</p><p><b>Trước:</b> ${escapeHtml(previous)}</p><p><b>Sau:</b> ${escapeHtml(next)}</p></div>
        <div class="review-fields">
          <div class="review-field"><label>Phụ đề hiển thị</label><textarea data-field="display_text" aria-label="Phụ đề hiển thị ${escapeHtml(cue.cue_id)}" ${resolved ? "disabled" : ""}>${escapeHtml(state.cueDrafts.get(cue.cue_id)?.display_text ?? cue.decision?.display_text ?? cue.display_text ?? "")}</textarea></div>
          <div class="review-field"><label>Nội dung phát âm</label><textarea data-field="spoken_text" aria-label="Nội dung phát âm ${escapeHtml(cue.cue_id)}" ${resolved ? "disabled" : ""}>${escapeHtml(state.cueDrafts.get(cue.cue_id)?.spoken_text ?? cue.decision?.spoken_text ?? cue.spoken_text ?? "")}</textarea></div>
        </div>
        ${(cue.quality_attempts || []).filter(a => a.suggested_spoken_text).map(a => `<div class="notice"><b>Đề xuất lời ngắn hơn — chưa áp dụng:</b><p>${escapeHtml(a.suggested_spoken_text)}</p><p>Sao chép vào nội dung phát âm rồi lưu quyết định nếu bạn đồng ý.</p></div>`).join("")}
        <div class="tts-final-text"><b>Văn bản thực tế đã dùng để tạo audio (final_text):</b><p>${escapeHtml(cue.final_text || "Chưa có final_text từ lần tạo giọng này")}</p></div>
        <div class="tts-error"><b>Lỗi cuối:</b> ${escapeHtml(cue.final_error || "")}</div>
        <div class="tts-attempts">${attempts || `<p class="tts-warning">Không có audio attempt hợp lệ.</p>`}</div>
        ${renderQualityAttempts(cue)}
        ${resolved ? "" : `<div class="tts-actions"><button class="button" data-tts-action="retry">Thử lại</button><button class="button primary" data-tts-action="edit">Lưu nội dung & thử lại</button>${acceptAllowed ? '<button class="button danger" data-tts-action="accept_semantic" disabled>Chấp nhận sai khác ngữ nghĩa</button>' : ""}</div>`}
      </div>
    </article>`;
  }).join("") + "</div></div>";
  renderCueList(cues);
  document.getElementById("cue-search").addEventListener("input", event => { state.cueSearch = event.target.value; renderCueList(cues); });
  bindTTSPlayers(content);
  content.querySelectorAll(".tts-review-card").forEach((card) => {
    const accept = card.querySelector('[data-tts-action="accept_semantic"]');
    card.querySelectorAll('input[type="radio"]').forEach((radio) => radio.addEventListener("change", () => {
      if (accept) accept.disabled = false;
    }));
    card.querySelectorAll("[data-tts-action]").forEach((button) => button.addEventListener("click", () => submitTTSDecision(jobId, review, card, button.dataset.ttsAction)));
  });
}

function bindTTSPlayers(container) {
  container.querySelectorAll("audio[data-tts-attempt]").forEach((player) => player.addEventListener("play", () => {
    container.querySelectorAll("audio[data-tts-attempt]").forEach((other) => {
      if (other !== player) other.pause();
    });
  }));
}

function captureCueDraft() {
  const card = document.querySelector(".tts-review-card:not(.resolved)");
  if (!card) return;
  const cue = state.review.cues.find(c => c.cue_id === card.dataset.cue);
  const draft = {display_text: card.querySelector('[data-field="display_text"]').value, spoken_text: card.querySelector('[data-field="spoken_text"]').value};
  if (draft.display_text !== (cue.display_text || "") || draft.spoken_text !== (cue.spoken_text || "")) state.cueDrafts.set(card.dataset.cue, draft);
  else state.cueDrafts.delete(card.dataset.cue);
  state.dirty = state.cueDrafts.size > 0;
}
function renderCueList(cues) {
  const query = (state.cueSearch || "").toLocaleLowerCase();
  const filtered = cues.filter(cue => `${cue.cue_id} ${cue.source_text} ${cue.display_text}`.toLocaleLowerCase().includes(query));
  document.getElementById("cue-items").innerHTML = filtered.length ? filtered.map(cue => `<button type="button" data-select-cue="${escapeHtml(cue.cue_id)}" aria-current="${cue.cue_id === state.activeCue}"><strong>${escapeHtml(cue.cue_id)} ${cue.status === "resolved" ? "✓" : ""}</strong><small>${escapeHtml(cue.display_text || cue.source_text)}</small></button>`).join("") : '<p>Không tìm thấy câu phù hợp.</p>';
  document.querySelectorAll("[data-select-cue]").forEach(button => button.addEventListener("click", () => {
    if (state.busy) return;
    captureCueDraft(); state.activeCue = button.dataset.selectCue; renderTTSReview(state.reviewJob);
    document.querySelector(".cue-detail textarea")?.focus();
  }));
}
async function submitTTSDecision(jobId, review, card, action) {
  if (state.busy) return;
  captureCueDraft();
  const cue = (review.cues || []).find(item => item.cue_id === card.dataset.cue);
  const selected = card.querySelector('input[type="radio"]:checked');
  const payload = {review_id: review.review_id, cue_id: card.dataset.cue, action};
  if (action === "edit") {
    payload.display_text = card.querySelector('[data-field="display_text"]').value.trim();
    payload.spoken_text = card.querySelector('[data-field="spoken_text"]').value.trim();
  } else if (state.cueDrafts.has(cue.cue_id) && !window.confirm("Quyết định này không lưu nội dung vừa sửa. Tiếp tục?")) return;
  if (action === "accept_semantic") {
    if (!selected) return toast("Hãy chọn một lần tạo giọng trước.", true);
    const attempt = cue.attempts.find(item => item.attempt_id === selected.value);
    if (!window.confirm(`Chấp nhận sai khác ngữ nghĩa?\nASR: ${attempt?.asr_transcript || "—"}\nCER: ${formatMetric(attempt?.cer)} · Recall: ${formatMetric(attempt?.token_recall)}`)) return;
    payload.attempt_id = selected.value;
  }
  state.busy = true;
  const controls = [...card.querySelectorAll("button,textarea,input")].map(control => [control, control.disabled]);
  controls.forEach(([control]) => control.disabled = true);
  try {
    const result = await api(`/api/jobs/${encodeURIComponent(jobId)}/tts-review/decisions`, {method:"POST", headers:{"content-type":"application/json"}, body:JSON.stringify(payload)});
    state.review = result.review; state.cueDrafts.delete(cue.cue_id); state.dirty = state.cueDrafts.size > 0;
    if (result.resume_queued) {
      state.queued.set(jobId, state.selectedJob.updated_at); state.dirty = false; state.busy = false;
      toast("Đã lưu câu cuối. Pipeline đã được xếp hàng tiếp tục."); openJob(jobId);
    } else {
      toast("Đã lưu quyết định.");
      state.activeCue = result.review.cues.find(c => c.status !== "resolved")?.cue_id;
      renderTTSReview(jobId);
    }
  } catch(error) {
    toast(error.message, true);
    if (error.status === 409) document.getElementById("review-notice").textContent = "Dữ liệu duyệt đã thay đổi. Bản nháp vẫn được giữ; sao chép nội dung cần thiết rồi dùng Tải lại nội dung duyệt.";
    controls.forEach(([control, disabled]) => control.disabled = disabled);
  } finally { state.busy = false; }
}

function formatMetric(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "—";
}

function renderGlossaryReview(jobId) {
  const artifact = state.review.locked || state.review.draft || {};
  const terms = artifact.terms || [];
  const locked = state.review.locked != null;
  const content = document.getElementById("review-content");
  const summary = `<div class="tts-review-summary"><strong>${terms.length} thuật ngữ ${locked ? "đã khóa" : "cần duyệt"}</strong><span>${locked ? "Glossary locked" : "Glossary draft"}</span></div>`;
  const cards = terms.map((term, index) => {
    const protectedTerm = Boolean(term.protected);
    const disabled = locked || protectedTerm ? "disabled" : "";
    const sourceSegments = (term.source_segments || []).join(", ") || "Không xác định";
    return `<article class="review-card glossary-review-card ${protectedTerm ? "glossary-protected" : ""}" data-term="${escapeHtml(term.term_id || `term_${index + 1}`)}">
      <div class="review-time"><strong>${String(index + 1).padStart(2, "0")}</strong><br><span>${escapeHtml(term.category || "term")}</span></div>
      <div class="review-fields glossary-fields">
        <div class="row-between glossary-term-head"><div><p class="eyebrow">${protectedTerm ? "Domain protected" : "Glossary term"}</p><h3>${escapeHtml(term.term_id || `term_${index + 1}`)}</h3></div><span class="badge ${protectedTerm ? "completed" : locked ? "completed" : "waiting_review"}">${protectedTerm ? "Bảo vệ" : locked ? "Đã khóa" : "Chờ duyệt"}</span></div>
        <div class="review-source"><strong>Segment nguồn:</strong> ${escapeHtml(sourceSegments)}</div>
        <div class="review-field"><label>Thuật ngữ gốc</label><input data-field="original" value="${escapeHtml(term.original || "")}" ${disabled}></div>
        <div class="review-field"><label>Tiếng Việt</label><input data-field="vietnamese" value="${escapeHtml(term.vietnamese || "")}" ${disabled}></div>
        <div class="review-field"><label>Nhóm</label><input data-field="category" value="${escapeHtml(term.category || "term")}" ${disabled}></div>
        <div class="review-field"><label>Độ tin cậy (0–1)</label><input data-field="confidence" type="number" min="0" max="1" step="0.01" value="${escapeHtml(String(term.confidence ?? 1))}" ${disabled}></div>
        <div class="review-field glossary-notes"><label>Ghi chú</label><textarea data-field="notes" ${disabled}>${escapeHtml(term.notes || "")}</textarea></div>
      </div>
    </article>`;
  }).join("");
  const actions = !locked
    ? '<div class="review-actions"><button class="button" data-view="jobs">Để sau</button><button class="button primary" id="save-glossary-review">Lưu & khóa glossary</button></div>'
    : lockedReviewControls(jobId);
  content.innerHTML = summary + cards + actions;
  if (locked) bindResume(state.selectedJob);
  content.querySelector("[data-view]")?.addEventListener("click", () => switchView("jobs"));
  document.getElementById("save-glossary-review")?.addEventListener("click", () => saveGlossaryReview(jobId, artifact, terms));
}

async function saveGlossaryReview(jobId, artifact, terms) {
  const cards = [...document.querySelectorAll(".glossary-review-card")];
  const payload = {
    schema_version: artifact.schema_version || "1.0",
    status: "locked",
    terms: cards.map((card, index) => {
      const term = { ...(terms[index] || {}), term_id: card.dataset.term };
      ["original", "vietnamese", "category", "notes"].forEach((field) => {
        const control = card.querySelector(`[data-field="${field}"]`);
        if (control) term[field] = control.value.trim();
      });
      const confidence = Number(card.querySelector('[data-field="confidence"]')?.value);
      if (Number.isFinite(confidence)) term.confidence = confidence;
      term.locked = true;
      return term;
    }),
  };
  if (state.busy) return;
  state.busy = true;
  const button = document.getElementById("save-glossary-review");
  if (button) button.disabled = true;
  try {
    await assertReviewCurrent(jobId, "glossary-review");
    await api(`/api/jobs/${encodeURIComponent(jobId)}/glossary-review`, {
      method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify(payload)
    });
    state.dirty = false;
    toast("Đã lưu và khóa thuật ngữ.");
    await loadReview(jobId);
  } catch (error) {
    toast(error.message, true);
    if (button) button.disabled = false;
  } finally { state.busy = false; }
}


function translationReviewReasons(cue) {
  const flags = new Set([
    ...(cue.risk_flags || []),
    ...(cue.review_trigger_ids || []).map((item) => String(item).replace(/^risk:/, "")),
  ]);
  const reasons = [];
  if (flags.has("source_normalized_repetitive_asr_loop")) reasons.push({
    code: "ASR lặp nội dung",
    guidance: "Sửa nguồn chuẩn hóa, rồi chỉnh lại phụ đề và văn bản TTS theo câu nguồn đúng.",
  });
  if (flags.has("semantic_validation_failed")) reasons.push({
    code: "Chưa đạt kiểm tra ngữ nghĩa",
    guidance: "Đối chiếu nguồn với bản dịch: giữ đủ ý, số liệu, phủ định và thuật ngữ kỹ thuật.",
  });
  if (flags.has("tts_timing_density_high")) reasons.push({
    code: "Ước tính nguy cơ quá thời lượng",
    guidance: "Đây là dự báo trước TTS; pipeline sẽ kiểm tra lại bằng duration của audio thật.",
  });
  if (flags.has("word_timestamp_repaired")) reasons.push({
    code: "Mốc từ đã được sửa tự động",
    guidance: "Kiểm tra lại ranh giới và nội dung câu theo nguồn ASR.",
  });
  return reasons;
}

function renderReview(jobId) {
  const locked = state.review.status === "locked";
  const artifact = (locked ? state.review.locked : state.review.required) || {};
  const cues = artifact.cues || [];
  const advisories = state.review.advisories || [];
  const content = document.getElementById("review-content");
  if (state.review.status === "advisory") {
    content.innerHTML = `<div class="panel empty-state"><div class="empty-icon">i</div><h3>Không cần duyệt bản dịch</h3><p>${advisories.length} cue chỉ có cảnh báo ước tính thời lượng. Pipeline sẽ tạo audio và kiểm tra duration thật ở bước TTS.</p>${lockedReviewControls(jobId)}</div>`;
    bindResume(state.selectedJob);
    return;
  }
  const advisoryNotice = advisories.length ? `<div class="review-advisory"><strong>${advisories.length} cảnh báo timing không chặn xử lý</strong><p>Đây là dự báo trước TTS; duration thật sẽ được kiểm tra sau khi tạo audio.</p></div>` : "";
  content.innerHTML = advisoryNotice + cues.map((cue, index) => {
    const override = cue.review_overrides || {};
    const display = override.display_text ?? cue.display_text ?? "";
    const spoken = override.spoken_text ?? cue.spoken_text ?? "";
    const source = override.source_text_normalized ?? cue.source_text_normalized ?? cue.source_text_raw ?? "";
    const rawSource = cue.source_text_raw ?? cue.source_text ?? source;
    const reasons = translationReviewReasons(cue);
    const reasonMarkup = reasons.length
      ? reasons.map((item) => `<div class="review-reason"><span class="badge waiting_review">${escapeHtml(item.code)}</span><p>${escapeHtml(item.guidance)}</p></div>`).join("")
      : '<p class="muted">Kiểm tra nguồn, phụ đề và nội dung đọc trước khi khóa.</p>';
    return `<article class="review-card" data-cue="${escapeHtml(cue.cue_id)}">
      <div class="review-time">${formatTime(override.start_ms ?? cue.start_ms)}<br>→ ${formatTime(override.end_ms ?? cue.end_ms)}</div>
      <div class="review-fields">
        <div class="review-reasons"><strong>${String(index + 1).padStart(2, "0")} · Cần kiểm tra</strong>${reasonMarkup}</div>
        <div class="review-source"><strong>Nguồn ASR gốc:</strong> ${escapeHtml(rawSource)}</div>
        <div class="review-field review-field-wide"><label>Nguồn đã chuẩn hóa (source_text_normalized)</label><textarea data-field="source_text_normalized">${escapeHtml(source)}</textarea></div>
        <div class="review-field"><label>Phụ đề cuối (display_text)</label><textarea data-field="display_text">${escapeHtml(display)}</textarea></div>
        <div class="review-field"><label>Văn bản đưa vào TTS (spoken_text)</label><textarea data-field="spoken_text">${escapeHtml(spoken)}</textarea></div>
        <div class="review-final-preview"><b>Bản sẽ khóa để tạo giọng:</b><p data-final-text-preview>${escapeHtml(spoken || "Chưa có spoken_text")}</p><small>Pipeline chỉ tạo final_text thực tế ở bước tạo giọng, sau khi có thể rút gọn nội dung để khớp thời lượng.</small></div>
      </div>
    </article>`;
  }).join("") + (locked ? lockedReviewControls(jobId) : cues.length ? '<div class="review-actions"><button class="button" data-view="jobs">Để sau</button><button class="button primary" id="save-review">Lưu & khóa review</button></div>' : "");
  if (locked) { content.querySelectorAll("textarea").forEach(control => control.disabled = true); bindResume(state.selectedJob); }
  const fieldLabels = {source_text_normalized: "Nguồn đã chuẩn hóa", display_text: "Phụ đề cuối", spoken_text: "Văn bản đưa vào TTS"};
  content.querySelectorAll("textarea[data-field]").forEach((control) => control.setAttribute("aria-label", `${fieldLabels[control.dataset.field] || control.dataset.field} ${control.closest(".review-card")?.dataset.cue || ""}`));
  content.querySelectorAll(".review-card").forEach((card) => {
    const spokenControl = card.querySelector('[data-field="spoken_text"]');
    const preview = card.querySelector("[data-final-text-preview]");
    spokenControl?.addEventListener("input", () => { preview.textContent = spokenControl.value.trim() || "Chưa có spoken_text"; });
  });
  content.querySelector("[data-view]")?.addEventListener("click", () => switchView("jobs"));
  document.getElementById("save-review")?.addEventListener("click", () => saveReview(jobId, artifact, cues));
}

async function saveReview(jobId, artifact, cues) {
  if (state.busy) return;
  state.busy = true;
  const button = document.getElementById("save-review"); button.disabled = true;
  const cards = [...document.querySelectorAll(".review-card")];
  const payload = {
    schema_version: artifact.schema_version || "1.0",
    status: "locked",
    cues: cards.map((card, index) => {
      const cue = cues[index];
      const existing = cue.review_overrides || {};
      return {
        cue_id: card.dataset.cue,
        review_overrides: {
          source_text_normalized: card.querySelector('[data-field="source_text_normalized"]').value.trim(),
          display_text: card.querySelector('[data-field="display_text"]').value.trim(),
          spoken_text: card.querySelector('[data-field="spoken_text"]').value.trim(),
          protected_spans: existing.protected_spans || cue.protected_spans || [],
        },
      };
    }),
  };
  try {
    await assertReviewCurrent(jobId, "review");
    await api(`/api/jobs/${encodeURIComponent(jobId)}/review`, {
      method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify(payload)
    });
    state.dirty = false;
    toast("Đã lưu và khóa bản dịch.");
    await loadReview(jobId);
  } catch (error) {
    toast(error.message, true);
  } finally { state.busy = false; button.disabled = false; }
}

function lockedReviewControls(jobId) {
  return `<div class="panel locked-review"><h3>Đã lưu và khóa nội dung</h3><p>Sẵn sàng tiếp tục xử lý từ checkpoint.</p>${resumeControls(state.selectedJob)}</div>`;
}
async function assertReviewCurrent(jobId, kind) {
  const current = await api(`/api/jobs/${encodeURIComponent(jobId)}/${kind}`);
  if (JSON.stringify(current) !== state.reviewBaseline) {
    document.getElementById("review-notice").textContent = "Nội dung trên máy chủ đã thay đổi. Bản nháp vẫn được giữ. Sao chép phần cần thiết trước khi tải lại nội dung duyệt.";
    throw new Error("Chưa lưu: dữ liệu duyệt đã thay đổi trên máy chủ.");
  }
}
function renderBatches() {
  const grid = document.getElementById("batch-grid");
  grid.innerHTML = state.batches.length ? state.batches.map((batch) => `
    <article class="batch-card">
      <div class="meta-row"><span>${formatDate(batch.updated_at)}</span><span class="badge ${safeClass(batch.status)}">${labels[batch.status] || batch.status}</span></div>
      <h3 style="margin-top:14px;font-family:var(--mono)">${escapeHtml(batch.batch_id)}</h3><p style="color:var(--muted)">${batch.jobs} video trong lô</p><button class="button" data-batch="${escapeHtml(batch.batch_id)}">Xem công việc trong lô</button><div class="batch-members"></div>
    </article>`).join("") : '<div class="panel empty-state"><h3>Chưa có batch</h3><p>Các lô đã tạo sẽ xuất hiện tại đây.</p></div>';
  grid.querySelectorAll("[data-batch]").forEach(button => button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      const batch = await api(`/api/batches/${encodeURIComponent(button.dataset.batch)}`);
      const members = button.nextElementSibling;
      members.innerHTML = (batch.jobs || []).map(job => `<a href="#jobs/${encodeURIComponent(job.job_id)}">${escapeHtml(job.input_name || job.job_id)} →</a>`).join("") || "Chưa có công việc trong lô.";
    } catch(error) { toast(error.message, true); }
    finally { button.disabled = false; }
  }));
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) { const error = new Error(typeof data.detail === "string" ? data.detail : `Yêu cầu thất bại (${response.status})`); error.status = response.status; throw error; }
  return data;
}

function toast(message, error = false) {
  const item = document.createElement("div");
  item.className = `toast${error ? " error" : ""}`;
  item.textContent = message;
  document.getElementById("toast-region").append(item);
  window.setTimeout(() => item.remove(), 4500);
}

function formatStage(value) {
  return STAGES[value] || "Chưa bắt đầu";
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : new Intl.DateTimeFormat("vi-VN", { dateStyle: "short", timeStyle: "short" }).format(date);
}

function formatTime(ms) {
  if (!Number.isFinite(ms)) return "—";
  const seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function formatBytes(bytes) {
  if (bytes < 1024 ** 2) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function safeClass(value) {
  return String(value || "pending").replace(/[^a-z0-9_-]/gi, "");
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[character]);
}

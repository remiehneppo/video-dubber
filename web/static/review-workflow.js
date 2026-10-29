/* Human checkpoints use backend revisions; polling never submits work. */
const ReviewWorkflow = (() => {
  const drafts = new Map();
  let sourceRevision = null, sourceJob = null;
  const dirty = () => drafts.size > 0;
  async function mount(job) {
    const epoch = state.epoch;
    const base = `/api/jobs/${encodeURIComponent(job.job_id)}`;
    const flow = await api(`${base}/workflow`);
    if (epoch !== state.epoch) return;
    let root = document.getElementById("review-workflow");
    if (!flow.enabled) { root?.remove(); return; }
    if (!root) {
      root = document.createElement("section"); root.id = "review-workflow"; root.className = "panel";
      document.getElementById("studio-editor").before(root);
    }
    const labels = {source: "Duyệt lời gốc", script: "Duyệt lời dịch và lời đọc", audio: "Nghe duyệt trước khi xuất"};
    // Keep focused source inputs and their original revision intact during polling.
    if (sourceJob === job.job_id && dirty() && root.querySelector("[data-source]")) return;
    if (sourceJob !== job.job_id) { drafts.clear(); sourceRevision = null; sourceJob = job.job_id; }
    const signature = JSON.stringify([job.job_id, flow]);
    if (root.dataset.signature === signature) return;
    root.dataset.signature = signature;
    const waiting = flow.status === "waiting_review";
    root.innerHTML = `<h3>${escapeHtml(labels[flow.phase] || "Workflow lồng tiếng")}</h3><p>Nhận dạng → duyệt lời gốc → thuật ngữ và dịch → duyệt lời → tạo giọng → nghe sửa → xuất bản</p><p role="status">${flow.output_stale ? "Bản đang chỉnh chưa được xuất. Các nút tải vẫn lấy bản xuất thành công trước đó." : ""}</p><div id="workflow-source"></div><div class="studio-buttons" id="workflow-actions"></div>`;
    const actions = root.querySelector("#workflow-actions");
    async function action(suffix, body, message) {
      if (state.busy || dirty() || Studio.dirty()) return toast("Lưu nội dung đang sửa trước khi tiếp tục.", true);
      state.busy = true;
      try {
        await api(`${base}/${suffix}`, {method: "POST", headers: {"content-type": "application/json"}, ...(body ? {body: JSON.stringify(body)} : {})});
        toast(message); state.busy = false; await refreshAll(); await loadJob(job.job_id);
      } catch (error) { toast(error.message, true); }
      finally { state.busy = false; }
    }
    function button(label, fn, disabled = false) {
      const b = document.createElement("button"); b.className = "button"; b.textContent = label; b.disabled = disabled; b.onclick = fn; actions.append(b);
    }
    if (flow.phase === "source") {
      const source = await api(`${base}/source-script`);
      if (epoch !== state.epoch) return;
      sourceRevision = source.revision;
      root.querySelector("#workflow-source").innerHTML = source.segments.map(row => `<label class="workflow-source-row">${formatTime(row.start_ms)} → ${formatTime(row.end_ms)}<button type="button" class="button" data-source-seek="${Number(row.start_ms)}">Nghe nguồn</button><textarea rows="2" data-source="${escapeHtml(row.segment_id)}" ${!source.editable ? "disabled" : ""}>${escapeHtml(drafts.get(row.segment_id) ?? row.source_text)}</textarea></label>`).join("");
      root.querySelectorAll("[data-source]").forEach(input => input.oninput = () => {
        const row = source.segments.find(row => row.segment_id === input.dataset.source);
        if (input.value === row.source_text) drafts.delete(row.segment_id); else drafts.set(row.segment_id, input.value);
      });
      root.querySelectorAll("[data-source-seek]").forEach(b => b.onclick = () => {
        const video = document.getElementById("studio-video");
        document.getElementById("studio-track").value = "source";
        if (!video.src.includes("/source")) {
          video.src = `${base}/source`;
          video.addEventListener("loadedmetadata", () => { video.currentTime = Number(b.dataset.sourceSeek) / 1000; video.play().catch(() => {}); }, {once: true});
        } else { video.currentTime = Number(b.dataset.sourceSeek) / 1000; video.play().catch(() => {}); }
      });
      button("Lưu lời gốc", async () => {
        if (state.busy || !drafts.size) return;
        state.busy = true;
        try {
          await api(`${base}/source-script`, {method: "PUT", headers: {"content-type": "application/json"}, body: JSON.stringify({revision: sourceRevision, segments: [...drafts].map(([segment_id, source_text]) => ({segment_id, source_text}))})});
          drafts.clear(); delete root.dataset.signature; toast("Đã lưu lời gốc."); state.busy = false; await mount(job);
        } catch (error) { toast(error.message, true); }
        finally { state.busy = false; }
      }, !source.editable);
    }
    if (waiting && ["source", "script"].includes(flow.phase)) button(flow.phase === "source" ? "Chốt lời gốc và dịch" : "Chốt lời và tạo giọng", () => action(`workflow/approve/${flow.phase}`, {revision: flow.revision}, "Đã xác nhận nội dung."));
    if (flow.phase === "audio") {
      const audio = document.createElement("audio"); audio.controls = true; audio.preload = "none"; audio.src = `${base}/editor/preview`; audio.setAttribute("aria-label", "Nghe toàn bộ giọng đọc đang chỉnh"); root.insertBefore(audio, actions);
      audio.onplay = () => { document.getElementById("studio-video")?.pause(); document.getElementById("studio-audio")?.pause(); };
      button("Xuất bản video", () => action("workflow/publish", {revision: flow.revision}, "Đang xuất bản video."), !["waiting_review", "completed", "failed"].includes(flow.status));
    }
    if (flow.status === "running") button(flow.pause_requested ? "Đang chờ tạm dừng…" : "Tạm dừng an toàn", () => action("workflow/pause", null, "Đã yêu cầu tạm dừng; chờ tác vụ đang chạy kết thúc."), flow.pause_requested);
    if (flow.status === "paused") button("Tiếp tục từ checkpoint", () => action("resume", null, "Đã tiếp tục tác vụ."));
  }
  return {mount, dirty};
})();

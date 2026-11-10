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
    if (sourceJob === job.job_id && dirty() && root.querySelector("[data-source]")) return;
    if (sourceJob !== job.job_id) { drafts.clear(); sourceRevision = null; sourceJob = job.job_id; }

    const reviewKind = job.review_kind || "";
    const signature = JSON.stringify([job.job_id, flow, reviewKind, job.current_stage, Boolean(job.has_output)]);
    if (root.dataset.signature === signature) return;
    root.dataset.signature = signature;

    const waiting = flow.status === "waiting_review";
    const isSource = flow.phase === "source";
    const isTTSReview = waiting && reviewKind === "tts";
    const isGlossaryReview = waiting && reviewKind === "glossary";
    const isTranslationReview = waiting && reviewKind === "translation";
    const isScript = flow.phase === "script" || isTTSReview || isGlossaryReview || isTranslationReview;
    const isAudio = flow.phase === "audio";
    const isPublished = isAudio && !flow.output_stale && (flow.published_revision || job.has_output) && flow.status === "completed";

    const step1Class = isSource ? "active" : (job.stages?.asr?.status === "completed" || !isSource ? "done" : "");
    const step2Class = isTTSReview || isGlossaryReview || isTranslationReview ? "warn" : isScript ? "active" : (isAudio ? "done" : "");
    const step3Class = isPublished ? "done" : isAudio ? "active" : "";

    let heading = "Workflow lồng tiếng";
    let desc = "";
    if (isSource) {
      heading = "Bước 1: Duyệt lời gốc (ASR)";
      desc = "Nghe và chỉnh sửa lời tiếng Anh nếu nhận dạng sai trước khi trích xuất thuật ngữ và dịch.";
    } else if (isTTSReview) {
      heading = "Bước 2: Cần duyệt giọng đọc (TTS Review)";
      desc = "Một số câu có lỗi thời lượng hoặc ngữ nghĩa. Chọn câu cần duyệt ngay trong trình biên tập bên dưới để sửa và chốt.";
    } else if (isGlossaryReview) {
      heading = "Bước 2: Cần duyệt bảng thuật ngữ";
      desc = "Kiểm tra và khóa các thuật ngữ chuyên ngành bên dưới trước khi dịch.";
    } else if (isTranslationReview) {
      heading = "Bước 2: Cần duyệt bản dịch rủi ro cao";
      desc = "Kiểm tra các câu có cảnh báo bên dưới trước khi tạo giọng.";
    } else if (flow.phase === "script") {
      heading = "Bước 2: Duyệt lời dịch và lời đọc";
      desc = "Kiểm tra phụ đề và nội dung phát âm bên dưới, sau đó bấm nút để tạo giọng TTS.";
    } else if (isPublished) {
      heading = "✓ Đã xuất bản video hoàn tất";
      desc = "Bạn có thể tải video, chỉnh sửa câu thoại bên dưới và xuất bản lại bất kỳ lúc nào.";
    } else if (isAudio) {
      heading = "Bước 3: Nghe duyệt trước khi xuất";
      desc = "Nghe thử bản phối hoặc từng câu bên dưới, sau đó bấm Xuất bản video để xuất file MP4 cuối cùng.";
    } else if (flow.status === "running") {
      heading = `Đang chạy: ${formatStage(job.current_stage)}`;
      desc = "Hệ thống đang xử lý tự động theo checkpoint.";
    } else if (flow.status === "paused") {
      heading = "Đã tạm dừng an toàn";
      desc = "Tiến trình hiện tại đã được lưu. Bấm Tiếp tục để chạy tiếp từ checkpoint.";
    }

    const stepperHtml = `
      <div class="wf-header-row">
        <div>
          <h3 style="margin:0">${escapeHtml(heading)}</h3>
        </div>
        <div class="wf-stepper" aria-label="Các bước lồng tiếng">
          <span class="wf-step ${step1Class}">${step1Class === "done" ? "✓ " : ""}1. Lời gốc</span>
          <span class="wf-step-arrow">→</span>
          <span class="wf-step ${step2Class}">${step2Class === "done" ? "✓ " : ""}2. Dịch & Tạo giọng</span>
          <span class="wf-step-arrow">→</span>
          <span class="wf-step ${step3Class}">${step3Class === "done" ? "✓ " : ""}3. Nghe & Xuất bản</span>
        </div>
      </div>`;

    const staleHtml = flow.output_stale
      ? `<p class="wf-stale-notice" role="status">Bản đang chỉnh chưa được xuất. Các nút tải vẫn lấy bản xuất thành công trước đó.</p>`
      : "";

    root.innerHTML = `${stepperHtml}<p class="wf-desc">${escapeHtml(desc)}</p>${staleHtml}<div id="workflow-source"></div><div class="studio-buttons" id="workflow-actions"></div>`;
    const actions = root.querySelector("#workflow-actions");

    async function action(suffix, body, message) {
      if (state.busy) return toast("Đang xử lý thao tác trước, vui lòng chờ giây lát.", true);
      if (dirty()) return toast("Bấm \"Lưu lời gốc\" để lưu phần lời gốc đang sửa trước khi tiếp tục.", true);
      if (Studio.dirty() && !(await Studio.save())) return;
      state.busy = true;
      try {
        if (body && body.revision) body = { ...body, revision: (await api(`${base}/workflow`)).revision };
        await api(`${base}/${suffix}`, { method: "POST", headers: { "content-type": "application/json" }, ...(body ? { body: JSON.stringify(body) } : {}) });
        toast(message); state.busy = false; await refreshAll(); await loadJob(job.job_id);
      } catch (error) { toast(error.message, true); }
      finally { state.busy = false; }
    }

    function button(label, fn, disabled = false, primary = false) {
      const b = document.createElement("button");
      b.className = primary ? "button primary" : "button";
      b.textContent = label;
      b.disabled = disabled;
      b.onclick = fn;
      actions.append(b);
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
          video.addEventListener("loadedmetadata", () => { video.currentTime = Number(b.dataset.sourceSeek) / 1000; video.play().catch(() => {}); }, { once: true });
        } else { video.currentTime = Number(b.dataset.sourceSeek) / 1000; video.play().catch(() => {}); }
      });
      button("Lưu lời gốc", async () => {
        if (state.busy || !drafts.size) return;
        state.busy = true;
        try {
          await api(`${base}/source-script`, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ revision: sourceRevision, segments: [...drafts].map(([segment_id, source_text]) => ({ segment_id, source_text })) }) });
          drafts.clear(); delete root.dataset.signature; toast("Đã lưu lời gốc."); state.busy = false; await mount(job);
        } catch (error) { toast(error.message, true); }
        finally { state.busy = false; }
      }, !source.editable);
    }

    if (waiting && ["source", "script"].includes(flow.phase)) {
      button(flow.phase === "source" ? "Chốt lời gốc và dịch" : "Chốt lời và tạo giọng", () => action(`workflow/approve/${flow.phase}`, { revision: flow.revision }, "Đã xác nhận nội dung."), false, true);
    }

    if (isTTSReview) {
      button("Lọc câu cần duyệt trong Editor", () => {
        const filter = document.getElementById("studio-filter");
        if (filter) {
          filter.value = "review";
          filter.dispatchEvent(new Event("change"));
          document.getElementById("studio-cues")?.querySelector("[data-cue]")?.click();
          document.getElementById("studio-editor")?.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      }, false, true);
      button("Mở bảng duyệt TTS đầy đủ", () => {
        openJob(job.job_id, true);
        setTimeout(() => document.getElementById("job-review")?.scrollIntoView({ behavior: "smooth" }), 200);
      });
    } else if (isGlossaryReview || isTranslationReview) {
      button("Mở phần duyệt bên dưới", () => {
        openJob(job.job_id, true);
        setTimeout(() => document.getElementById("job-review")?.scrollIntoView({ behavior: "smooth" }), 200);
      }, false, true);
    }

    if (flow.phase === "audio") {
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = `${base}/editor/preview`;
      audio.setAttribute("aria-label", "Nghe toàn bộ giọng đọc đang chỉnh");
      root.insertBefore(audio, actions);
      audio.onplay = () => { document.getElementById("studio-video")?.pause(); document.getElementById("studio-audio")?.pause(); };
      button("Xuất bản video", () => action("workflow/publish", { revision: flow.revision }, "Đang xuất bản video."), !["waiting_review", "completed", "failed"].includes(flow.status), !isPublished);
      if (isPublished) {
        const dl = document.createElement("a");
        dl.className = "button primary";
        dl.href = `${base}/output`;
        dl.download = "";
        dl.textContent = "⬇ Tải video MP4";
        actions.append(dl);
      }
    }

    if (flow.status === "running") button(flow.pause_requested ? "Đang chờ tạm dừng…" : "Tạm dừng an toàn", () => action("workflow/pause", null, "Đã yêu cầu tạm dừng; chờ tác vụ đang chạy kết thúc."), flow.pause_requested);
    if (flow.status === "paused") button("Tiếp tục từ checkpoint", () => action("resume", null, "Đã tiếp tục tác vụ."), false, true);
  }
  return { mount, dirty };
})();

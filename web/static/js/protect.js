/* Protect page workflow: upload validation, job polling, cancel, side-by-side & range slider */
(() => {
  const MAX_BYTES = 10 * 1024 * 1024;
  const POLL_MS = 450;

  const form = document.getElementById("protect-form");
  const dropzone = document.getElementById("dropzone");
  const photoInput = document.getElementById("photo-input");
  const selectedPreview = document.getElementById("selected-preview");
  const selectedThumb = document.getElementById("selected-thumb");
  const selectedName = document.getElementById("selected-name");
  const selectedMeta = document.getElementById("selected-meta");
  const clearFileBtn = document.getElementById("clear-file-btn");
  const submitBtn = document.getElementById("submit-btn");
  const emptyHint = document.getElementById("empty-state-hint");
  const jumpBtn = document.getElementById("jump-to-upload");

  const serviceBanner = document.getElementById("service-banner");
  const errorBanner = document.getElementById("error-banner");

  const progressPanel = document.getElementById("progress-panel");
  const progressStage = document.getElementById("progress-stage");
  const progressPct = document.getElementById("progress-pct");
  const progressBar = document.getElementById("progress-bar");
  const queueNote = document.getElementById("queue-note");
  const cancelBtn = document.getElementById("cancel-btn");

  const resultPanel = document.getElementById("result-panel");
  const doneBanner = document.getElementById("done-banner");
  const viewSideBtn = document.getElementById("view-side-btn");
  const viewSliderBtn = document.getElementById("view-slider-btn");
  const sideView = document.getElementById("side-by-side-view");
  const sliderView = document.getElementById("slider-view");
  const origImg = document.getElementById("orig-img");
  const protImg = document.getElementById("prot-img");
  const sliderOrigImg = document.getElementById("slider-orig-img");
  const sliderProtImg = document.getElementById("slider-prot-img");
  const compareStage = document.getElementById("compare-stage");
  const compareRange = document.getElementById("compare-range");
  const presetBtns = Array.from(document.querySelectorAll(".preset-btn"));

  const qCloseness = document.getElementById("q-closeness");
  const qClosenessSub = document.getElementById("q-closeness-sub");
  const qPrivacy = document.getElementById("q-privacy");
  const qPrivacySub = document.getElementById("q-privacy-sub");
  const qTime = document.getElementById("q-time");
  const qLevelSub = document.getElementById("q-level-sub");
  const downloadBtn = document.getElementById("download-btn");
  const resetBtn = document.getElementById("reset-btn");

  let selectedFile = null;
  let origObjectUrl = null;
  let protObjectUrl = null;
  let activeJobId = null;
  let pollTimer = null;

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function revokeUrl(url) {
    if (url) URL.revokeObjectURL(url);
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function plainCloseness(psnr, ssim) {
    if (typeof ssim === "number" && ssim >= 0.97) return ["Virtually identical", "Extremely close to your original"];
    if (typeof psnr === "number" && psnr >= 36) return ["Very high", "Changes stay subtle to human eyes"];
    if (typeof psnr === "number" && psnr >= 32) return ["High", "Natural look with stronger defense"];
    return ["Balanced", "Strong protection applied"];
  }

  function selectedLevel() {
    const checked = form.querySelector('input[name="level"]:checked');
    return checked ? checked.value : "mid";
  }

  function setFile(file) {
    clearError();
    if (!file) return;

    if (file.size === 0) {
      showError("This file appears to be empty. Please choose a valid JPG or PNG portrait.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("This photo is larger than 10 MB. Please choose a smaller JPG or PNG file.");
      return;
    }
    if (file.type && !["image/jpeg", "image/png"].includes(file.type)) {
      showError("Please choose a JPG or PNG photo. Other file types are not supported.");
      return;
    }

    revokeUrl(origObjectUrl);
    selectedFile = file;
    origObjectUrl = URL.createObjectURL(file);

    selectedThumb.src = origObjectUrl;
    selectedName.textContent = "Portrait ready";
    selectedMeta.textContent = `${formatBytes(file.size)} · Checked in memory when you start`;
    selectedPreview.hidden = false;
    dropzone.hidden = true;
    submitBtn.disabled = false;
    emptyHint.hidden = true;
  }

  function clearSelection() {
    clearError();
    selectedFile = null;
    photoInput.value = "";
    revokeUrl(origObjectUrl);
    origObjectUrl = null;
    selectedPreview.hidden = true;
    dropzone.hidden = false;
    submitBtn.disabled = true;
    emptyHint.hidden = false;
  }

  function stopPolling() {
    if (pollTimer !== null) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function resetAll() {
    stopPolling();
    activeJobId = null;
    revokeUrl(protObjectUrl);
    protObjectUrl = null;
    clearSelection();
    progressPanel.hidden = true;
    resultPanel.hidden = true;
    form.hidden = false;
    progressBar.value = 0;
    progressPct.textContent = "0%";
    queueNote.hidden = true;
  }

  function syncSlider() {
    const val = Number(compareRange.value);
    compareStage.style.setProperty("--split", `${val}%`);
    compareRange.style.setProperty("--slider-progress", `${val}%`);
    compareRange.setAttribute("aria-valuetext", `${val}% original, ${100 - val}% protected`);
    presetBtns.forEach((btn) => {
      const target = Number(btn.dataset.split);
      btn.setAttribute("aria-pressed", String(target === val));
    });
  }

  function setComparisonMode(mode) {
    const isSide = mode === "side";
    viewSideBtn.setAttribute("aria-pressed", String(isSide));
    viewSliderBtn.setAttribute("aria-pressed", String(!isSide));
    sideView.hidden = !isSide;
    sliderView.hidden = isSide;
    if (!isSide) syncSlider();
  }

  async function checkServiceHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      if (data.queued_jobs > 0 || data.active_jobs >= data.max_concurrent) {
        serviceBanner.textContent =
          `The protection service is currently handling ${data.active_jobs} photo(s) (${data.queued_jobs} waiting). Your photo will join the queue automatically.`;
        serviceBanner.hidden = false;
      } else if (data.engine === "mock") {
        serviceBanner.textContent =
          "Demo preview mode is active (mock engine). Upload validation, face check, memory-only cleanup, and metadata stripping are all live.";
        serviceBanner.hidden = false;
      }
    } catch {
      // Quietly ignore initial health check failure; submit handles network errors directly
    }
  }

  async function finishJob(jobData) {
    stopPolling();
    const jobId = jobData.job_id;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/result`, { cache: "no-store" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Could not retrieve the protected photo.");
      }
      const blob = await res.blob();
      revokeUrl(protObjectUrl);
      protObjectUrl = URL.createObjectURL(blob);

      origImg.src = origObjectUrl;
      protImg.src = protObjectUrl;
      sliderOrigImg.src = origObjectUrl;
      sliderProtImg.src = protObjectUrl;

      const quality = jobData.quality || {};
      const [label, sub] = plainCloseness(quality.psnr, quality.ssim);
      qCloseness.textContent = label;
      qClosenessSub.textContent = sub;

      const exifCount = Number(jobData.exif_removed_count || 0);
      qPrivacy.textContent = "Removed";
      qPrivacySub.textContent =
        exifCount > 0
          ? `${exifCount} hidden metadata field(s) stripped`
          : "Saved cleanly with zero camera metadata";

      const secs = typeof quality.runtime_seconds === "number" ? quality.runtime_seconds.toFixed(1) : "—";
      qTime.textContent = `${secs} s`;
      qLevelSub.textContent = `${jobData.level.toUpperCase()} level · Server memory cleared`;

      downloadBtn.href = protObjectUrl;
      downloadBtn.download = `apips-protected-${jobData.level}.png`;
      doneBanner.textContent =
        "Your protected photo is ready. The server copy has already been deleted from memory.";

      setComparisonMode("side");
      progressPanel.hidden = true;
      resultPanel.hidden = false;
      activeJobId = null;
    } catch (err) {
      progressPanel.hidden = true;
      form.hidden = false;
      showError(err.message || "Could not load your protected photo. Please try again.");
    }
  }

  async function pollJob(jobId) {
    if (activeJobId !== jobId) return;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { cache: "no-store" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "We lost track of this job. Please try again.");
      }
      const data = await res.json();

      if (data.status === "queued") {
        progressBar.removeAttribute("value");
        progressStage.textContent = "Waiting in queue";
        progressPct.textContent = "Queued";
        queueNote.textContent =
          data.queue_position > 1
            ? `The system is busy — ${data.queue_position - 1} photo(s) ahead of yours.`
            : "You are next in line. Starting shortly…";
        queueNote.hidden = false;
        pollTimer = setTimeout(() => pollJob(jobId), POLL_MS);
        return;
      }

      if (data.status === "processing") {
        queueNote.hidden = true;
        progressBar.value = Number(data.progress || 10);
        progressStage.textContent = data.stage || "Protecting your photo in memory";
        progressPct.textContent = `${progressBar.value}%`;
        pollTimer = setTimeout(() => pollJob(jobId), POLL_MS);
        return;
      }

      if (data.status === "done") {
        progressBar.value = 100;
        progressPct.textContent = "100%";
        progressStage.textContent = "Finishing up";
        await finishJob(data);
        return;
      }

      if (data.status === "cancelled") {
        stopPolling();
        activeJobId = null;
        progressPanel.hidden = true;
        form.hidden = false;
        return;
      }

      throw new Error(data.error || "Protection could not be completed. Please try again.");
    } catch (err) {
      stopPolling();
      activeJobId = null;
      progressPanel.hidden = true;
      form.hidden = false;
      showError(err.message || "Something went wrong while checking progress.");
    }
  }

  // Event bindings
  if (jumpBtn) {
    jumpBtn.addEventListener("click", () => {
      if (!dropzone.hidden) photoInput.focus();
    });
  }

  photoInput.addEventListener("change", () => {
    if (photoInput.files && photoInput.files[0]) setFile(photoInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) setFile(file);
  });

  clearFileBtn.addEventListener("click", clearSelection);

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();
    if (!selectedFile) {
      showError("Please select a portrait photo first.");
      return;
    }

    const body = new FormData();
    body.append("photo", selectedFile);
    body.append("level", selectedLevel());

    form.hidden = true;
    resultPanel.hidden = true;
    progressPanel.hidden = false;
    progressBar.value = 5;
    progressPct.textContent = "5%";
    progressStage.textContent = "Checking your photo in memory";
    queueNote.hidden = true;
    cancelBtn.disabled = false;

    try {
      const res = await fetch("/api/protect", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        progressPanel.hidden = true;
        form.hidden = false;
        showError(data.detail || "We could not accept this photo. Please try a different JPG or PNG.");
        return;
      }
      activeJobId = data.job_id;
      pollJob(activeJobId);
    } catch {
      progressPanel.hidden = true;
      form.hidden = false;
      showError("Could not reach the protection service. Please check your connection and try again.");
    }
  });

  cancelBtn.addEventListener("click", async () => {
    if (!activeJobId) return;
    const jid = activeJobId;
    cancelBtn.disabled = true;
    stopPolling();
    try {
      await fetch(`/api/jobs/${encodeURIComponent(jid)}`, { method: "DELETE" });
    } catch {
      // Ignore network errors on cancel
    }
    activeJobId = null;
    progressPanel.hidden = true;
    form.hidden = false;
    cancelBtn.disabled = false;
  });

  viewSideBtn.addEventListener("click", () => setComparisonMode("side"));
  viewSliderBtn.addEventListener("click", () => setComparisonMode("slider"));
  compareRange.addEventListener("input", syncSlider);
  presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      compareRange.value = String(btn.dataset.split || 50);
      syncSlider();
    });
  });
  resetBtn.addEventListener("click", resetAll);

  window.addEventListener("beforeunload", () => {
    revokeUrl(origObjectUrl);
    revokeUrl(protObjectUrl);
  });

  // Pre-select protection level if linked via /protect?level=low|mid|high
  const params = new URLSearchParams(window.location.search);
  const requestedLevel = (params.get("level") || "").toLowerCase();
  if (["low", "mid", "high"].includes(requestedLevel)) {
    const radio = form.querySelector(`input[name="level"][value="${requestedLevel}"]`);
    if (radio) radio.checked = true;
  }

  checkServiceHealth();
})();

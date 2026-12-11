(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const previewEmpty = document.getElementById("previewEmpty");
  const previewSelected = document.getElementById("previewSelected");
  const previewImg = document.getElementById("previewImg");
  const previewFileName = document.getElementById("previewFileName");
  const previewFileSize = document.getElementById("previewFileSize");
  const resetBtn = document.getElementById("resetBtn");
  const errorBanner = document.getElementById("errorBanner");
  const predictBtn = document.getElementById("predictBtn");
  const predictBtnText = document.getElementById("predictBtnText");
  const predictSpinner = document.getElementById("predictSpinner");

  const loadingPanel = document.getElementById("loadingPanel");
  const resultContent = document.getElementById("resultContent");
  const resultThumb = document.getElementById("resultThumb");
  const resultThumbPlaceholder = document.getElementById("resultThumbPlaceholder");
  const predictedClassEl = document.getElementById("predictedClass");
  const confidenceScoreEl = document.getElementById("confidenceScore");
  const confidenceBar = document.getElementById("confidenceBar");
  const scoresList = document.getElementById("scoresList");
  const aboutDiseaseText = document.getElementById("aboutDiseaseText");
  const recommendedActionText = document.getElementById("recommendedActionText");
  const viewDetailsBtn = document.getElementById("viewDetailsBtn");
  const viewTreatmentBtn = document.getElementById("viewTreatmentBtn");

  const infoModal = document.getElementById("infoModal");
  const modalTitle = document.getElementById("modalTitle");
  const modalBody = document.getElementById("modalBody");
  const closeModalBtn = document.getElementById("closeModalBtn");
  const openHistoryNav = document.getElementById("openHistoryNav");

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/jpg"];
  const MIN_LOADING_MS = 1500;

  let selectedFile = null;
  let previewDataUrl = null;
  let lastResult = null;
  const sessionHistory = [];

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function handleFile(file) {
    clearError();
    if (!file) return;
    if (!ALLOWED_TYPES.includes(file.type)) {
      showError("Invalid file type. Please upload a JPG, JPEG, or PNG image.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("File exceeds 10MB limit. Please choose a smaller image.");
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewDataUrl = e.target.result;
      previewImg.src = previewDataUrl;
      previewFileName.textContent = file.name;
      previewFileSize.textContent = formatBytes(file.size);
      previewEmpty.hidden = true;
      previewSelected.hidden = false;
      resetBtn.hidden = false;
      predictBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  function resetAll() {
    selectedFile = null;
    previewDataUrl = null;
    lastResult = null;
    fileInput.value = "";
    previewEmpty.hidden = false;
    previewSelected.hidden = true;
    previewImg.src = "";
    resetBtn.hidden = true;
    predictBtn.disabled = true;
    clearError();

    loadingPanel.hidden = true;
    resultContent.hidden = false;

    resultThumb.hidden = true;
    resultThumb.src = "";
    resultThumbPlaceholder.hidden = false;
    predictedClassEl.textContent = "Ready to Analyze";
    confidenceScoreEl.textContent = "--";
    confidenceBar.style.width = "0%";

    aboutDiseaseText.textContent =
      "Upload an image and click Predict Disease to view diagnostic details.";
    recommendedActionText.textContent =
      "Recommended agricultural actions will appear here after prediction.";
    viewDetailsBtn.disabled = true;
    viewTreatmentBtn.disabled = true;

    renderScores([
      { class_name: "Early Blight", score: null },
      { class_name: "Late Blight", score: null },
      { class_name: "Healthy", score: null }
    ]);
  }

  function renderScores(scores) {
    scoresList.innerHTML = "";
    scores.forEach((item) => {
      const tr = document.createElement("tr");
      const pct = item.score === null ? 0 : item.score;
      const label = item.score === null ? "--" : `${item.score.toFixed(2)}%`;
      tr.innerHTML = `
        <td>${item.class_name}</td>
        <td><div class="score-bar-track"><div class="score-bar-fill" style="width: ${pct}%;"></div></div></td>
        <td class="score-val-cell">${label}</td>
      `;
      scoresList.appendChild(tr);
    });
  }

  async function runPrediction() {
    if (!selectedFile) return;
    clearError();

    predictBtn.disabled = true;
    predictBtnText.textContent = "Analyzing...";
    predictSpinner.hidden = false;
    resultContent.hidden = true;
    loadingPanel.hidden = false;

    const startTime = Date.now();
    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await response.json();

      const elapsed = Date.now() - startTime;
      if (elapsed < MIN_LOADING_MS) {
        await sleep(MIN_LOADING_MS - elapsed);
      }

      if (!response.ok) throw new Error(data.error || "Prediction failed. Please try again.");

      lastResult = data;
      if (previewDataUrl) {
        resultThumb.src = previewDataUrl;
        resultThumb.hidden = false;
        resultThumbPlaceholder.hidden = true;
      }

      predictedClassEl.textContent = data.predicted_class;
      confidenceScoreEl.textContent = `${data.confidence.toFixed(2)}%`;
      confidenceBar.style.width = `${Math.min(100, Math.max(0, data.confidence))}%`;

      renderScores(data.scores);
      aboutDiseaseText.textContent = data.short_about;
      recommendedActionText.textContent = data.short_action;
      viewDetailsBtn.disabled = false;
      viewTreatmentBtn.disabled = false;

      sessionHistory.unshift({
        time: new Date().toLocaleTimeString(),
        fileName: selectedFile.name,
        predictedClass: data.predicted_class,
        confidence: data.confidence
      });
    } catch (err) {
      showError(err.message || "Could not connect to the prediction server.");
    } finally {
      loadingPanel.hidden = true;
      resultContent.hidden = false;
      predictBtn.disabled = !selectedFile;
      predictBtnText.textContent = "Predict Disease";
      predictSpinner.hidden = true;
    }
  }

  function openModal(title, htmlContent) {
    modalTitle.textContent = title;
    modalBody.innerHTML = htmlContent;
    infoModal.hidden = false;
  }

  function closeModal() {
    infoModal.hidden = true;
  }

  function openDiseaseModal(diseaseName, focusSection = "all") {
    const info = window.DISEASE_INFO[diseaseName];
    if (!info) return;
    const symptomsHtml = info.symptoms.map((s) => `<li>${s}</li>`).join("");
    const treatmentHtml = info.treatment.map((t) => `<li>${t}</li>`).join("");
    let body = `<p>${info.short_about}</p>`;
    if (focusSection === "all" || focusSection === "details") {
      body += `<h4>Key Symptoms</h4><ul>${symptomsHtml}</ul>`;
    }
    if (focusSection === "all" || focusSection === "treatment") {
      body += `<h4>Recommended Treatment &amp; Management</h4><ul>${treatmentHtml}</ul>`;
    }
    openModal(diseaseName, body);
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  resetBtn.addEventListener("click", resetAll);
  predictBtn.addEventListener("click", runPrediction);
  viewDetailsBtn.addEventListener("click", () => {
    if (lastResult) openDiseaseModal(lastResult.predicted_class, "details");
  });
  viewTreatmentBtn.addEventListener("click", () => {
    if (lastResult) openDiseaseModal(lastResult.predicted_class, "treatment");
  });

  document.querySelectorAll(".guide-learn-btn").forEach((btn) => {
    btn.addEventListener("click", () => openDiseaseModal(btn.dataset.disease, "all"));
  });

  openHistoryNav.addEventListener("click", (e) => {
    e.preventDefault();
    if (!sessionHistory.length) {
      openModal("Results History", "<p>No predictions made in this session yet.</p>");
      return;
    }
    const rows = sessionHistory
      .map((h) => `<li><strong>${h.predictedClass}</strong> (${h.confidence.toFixed(2)}%) &mdash; ${h.fileName} <em>at ${h.time}</em></li>`)
      .join("");
    openModal("Results History (Current Session)", `<ul>${rows}</ul>`);
  });

  closeModalBtn.addEventListener("click", closeModal);
  infoModal.addEventListener("click", (e) => {
    if (e.target === infoModal) closeModal();
  });
})();

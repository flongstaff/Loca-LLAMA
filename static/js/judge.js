/**
 * Judge configuration UI — summary card in Settings + polished modal.
 * All DOM built with createElement/textContent (CSP-safe).
 */
import { api } from "./api.js";

const PROVIDER_AVATARS = {
  omlx: "\u2B22", ollama: "\u25CE", "lm-studio": "\u25A3", sglang: "\u25C8",
  "llama-cpp": "\u25B7", litellm: "\u25C6", anthropic: "\u2756",
  openrouter: "\u2740", openai: "\u25CB", "claude-code": "\u2726",
};

let cachedProviders = [];
let cachedConfig = { url: "", model: "", api_key_env: "" };

export async function renderJudgeConfig(container) {
  if (!container) return;
  container.textContent = "";

  // Load current config
  try {
    cachedConfig = await api.get("/judge/config");
  } catch {
    cachedConfig = { url: "", model: "", api_key_env: "" };
  }

  // Load providers
  try {
    const pdata = await api.get("/providers");
    cachedProviders = (pdata.providers || []).filter(
      (p) => p.status === "online" || p.status === "configured"
    );
  } catch {
    cachedProviders = [];
  }

  // Section heading
  const heading = document.createElement("h3");
  heading.textContent = "LLM Judge";
  container.appendChild(heading);

  const desc = document.createElement("p");
  desc.className = "text-muted mb-3";
  desc.textContent = "Configure an LLM to score benchmark responses (0-3 rubric).";
  container.appendChild(desc);

  // Summary card showing current config
  const summary = document.createElement("div");
  summary.className = "judge-summary";

  if (cachedConfig.url && cachedConfig.model) {
    const provider = _findProviderByUrl(cachedConfig.url);
    const avatar = document.createElement("span");
    avatar.className = "judge-summary-avatar";
    avatar.textContent = provider ? (PROVIDER_AVATARS[provider.name] || "\u25CF") : "\u25CF";

    const info = document.createElement("div");
    info.className = "judge-summary-info";
    const name = document.createElement("div");
    name.className = "judge-summary-name";
    name.textContent = provider ? provider.label : cachedConfig.url;
    const model = document.createElement("div");
    model.className = "judge-summary-model text-muted";
    model.textContent = cachedConfig.model;
    info.appendChild(name);
    info.appendChild(model);

    const dot = document.createElement("span");
    dot.className = "status-dot online";

    summary.appendChild(avatar);
    summary.appendChild(info);
    summary.appendChild(dot);
  } else {
    const placeholder = document.createElement("span");
    placeholder.className = "text-muted";
    placeholder.textContent = "No judge configured";
    summary.appendChild(placeholder);
  }

  const configBtn = document.createElement("button");
  configBtn.className = "btn btn-secondary";
  configBtn.textContent = "Configure";
  configBtn.addEventListener("click", () => _openModal());
  summary.appendChild(configBtn);

  container.appendChild(summary);
}

// ── Modal ────────────────────────────────────────────────────────────

function _openModal() {
  // Remove existing modal if any
  document.querySelector(".judge-overlay")?.remove();

  const overlay = document.createElement("div");
  overlay.className = "judge-overlay";
  overlay.addEventListener("click", (e) => {
    if (e.target === overlay) _closeModal();
  });

  const modal = document.createElement("div");
  modal.className = "judge-modal";

  // Header
  const header = document.createElement("div");
  header.className = "judge-modal-header";
  const title = document.createElement("h3");
  title.textContent = "Configure LLM Judge";
  const closeBtn = document.createElement("button");
  closeBtn.className = "judge-modal-close";
  closeBtn.textContent = "\u00D7";
  closeBtn.addEventListener("click", _closeModal);
  header.appendChild(title);
  header.appendChild(closeBtn);
  modal.appendChild(header);

  // Provider cards
  const provLabel = document.createElement("div");
  provLabel.className = "judge-modal-label";
  provLabel.textContent = "Select Provider";
  modal.appendChild(provLabel);

  const grid = document.createElement("div");
  grid.className = "judge-provider-grid";

  let selectedUrl = cachedConfig.url;
  let selectedProvider = null;

  for (const p of cachedProviders) {
    const card = _createProviderCard(p, p.url === selectedUrl);
    card.addEventListener("click", () => {
      grid.querySelectorAll(".judge-provider-card").forEach((c) => c.classList.remove("selected"));
      card.classList.add("selected");
      selectedUrl = p.url;
      selectedProvider = p;
      urlInput.value = p.url;
      _loadModelsIntoSelect(p.url, modelSelect, cachedConfig.model);
      keyInput.value = "";
      manualRow.style.display = "none";
    });
    grid.appendChild(card);
  }

  // Manual URL card
  const manualCard = document.createElement("div");
  manualCard.className = "judge-provider-card" + (!_findProviderByUrl(selectedUrl) && selectedUrl ? " selected" : "");
  const manualAvatar = document.createElement("span");
  manualAvatar.className = "judge-provider-avatar";
  manualAvatar.textContent = "\u270E"; // ✎
  const manualInfo = document.createElement("div");
  manualInfo.className = "judge-provider-info";
  const manualName = document.createElement("div");
  manualName.className = "judge-provider-name";
  manualName.textContent = "Manual URL";
  const manualDesc = document.createElement("div");
  manualDesc.className = "judge-provider-desc text-muted";
  manualDesc.textContent = "OpenAI-compatible endpoint";
  manualInfo.appendChild(manualName);
  manualInfo.appendChild(manualDesc);
  manualCard.appendChild(manualAvatar);
  manualCard.appendChild(manualInfo);
  manualCard.addEventListener("click", () => {
    grid.querySelectorAll(".judge-provider-card").forEach((c) => c.classList.remove("selected"));
    manualCard.classList.add("selected");
    selectedProvider = null;
    manualRow.style.display = "";
    urlInput.value = "";
    urlInput.focus();
  });
  grid.appendChild(manualCard);
  modal.appendChild(grid);

  // Manual URL + API Key row (hidden when provider is selected)
  const manualRow = document.createElement("div");
  manualRow.className = "judge-manual-row";
  manualRow.style.display = _findProviderByUrl(selectedUrl) ? "none" : "";

  const urlGroup = document.createElement("label");
  urlGroup.className = "judge-field";
  urlGroup.textContent = "Judge URL";
  const urlInput = document.createElement("input");
  urlInput.type = "text";
  urlInput.placeholder = "http://localhost:11434/v1/chat/completions";
  urlInput.value = cachedConfig.url;
  urlGroup.appendChild(urlInput);

  const keyGroup = document.createElement("label");
  keyGroup.className = "judge-field";
  keyGroup.textContent = "API Key Env Var";
  const keyInput = document.createElement("input");
  keyInput.type = "text";
  keyInput.placeholder = "e.g., OLLAMA_API_KEY (optional)";
  keyInput.value = cachedConfig.api_key_env;
  keyGroup.appendChild(keyInput);

  manualRow.appendChild(urlGroup);
  manualRow.appendChild(keyGroup);
  modal.appendChild(manualRow);

  // Model selector
  const modelLabel = document.createElement("div");
  modelLabel.className = "judge-modal-label mt-3";
  modelLabel.textContent = "Model";
  modal.appendChild(modelLabel);

  const modelSelect = document.createElement("select");
  modelSelect.className = "judge-model-select";

  // Add current model as initial option
  if (cachedConfig.model) {
    const opt = document.createElement("option");
    opt.value = cachedConfig.model;
    opt.textContent = cachedConfig.model;
    opt.selected = true;
    modelSelect.appendChild(opt);
  }
  modal.appendChild(modelSelect);

  // Load models for current provider
  if (selectedUrl && selectedUrl !== "cli://claude") {
    _loadModelsIntoSelect(selectedUrl, modelSelect, cachedConfig.model);
  } else if (selectedUrl === "cli://claude") {
    _populateClaudeModels(modelSelect, cachedConfig.model);
  }

  // Buttons
  const btnRow = document.createElement("div");
  btnRow.className = "judge-modal-actions";

  const testBtn = document.createElement("button");
  testBtn.className = "btn btn-secondary";
  testBtn.textContent = "Test Judge";
  testBtn.addEventListener("click", async () => {
    testBtn.disabled = true;
    testBtn.textContent = "Testing\u2026";
    testResult.textContent = "";
    try {
      // Save first so the test uses the new config
      await _saveConfig(urlInput.value, modelSelect.value, keyInput.value);
      const result = await api.post("/judge/score", {
        task_prompt: "What is 2+2?",
        response: "4",
        rubric: {},
      });
      testResult.textContent = `Score: ${result.score.toFixed(2)}`;
      testResult.className = "judge-test-result success";
    } catch (err) {
      testResult.textContent = "Failed: " + (err.message || "unknown error");
      testResult.className = "judge-test-result error";
    } finally {
      testBtn.textContent = "Test Judge";
      testBtn.disabled = false;
    }
  });

  const saveBtn = document.createElement("button");
  saveBtn.className = "btn";
  saveBtn.textContent = "Save";
  saveBtn.addEventListener("click", async () => {
    saveBtn.disabled = true;
    saveBtn.textContent = "Saving\u2026";
    try {
      await _saveConfig(urlInput.value, modelSelect.value, keyInput.value);
      // Refresh the summary card
      const container = document.getElementById("settings-config");
      if (container) await renderJudgeConfig(container);
      _closeModal();
    } catch {
      saveBtn.textContent = "Error";
      setTimeout(() => { saveBtn.textContent = "Save"; saveBtn.disabled = false; }, 2000);
    }
  });

  const testResult = document.createElement("span");
  testResult.className = "judge-test-result";

  btnRow.appendChild(testBtn);
  btnRow.appendChild(testResult);
  btnRow.appendChild(saveBtn);
  modal.appendChild(btnRow);

  // ARIA dialog attributes
  modal.setAttribute("role", "dialog");
  modal.setAttribute("aria-modal", "true");
  title.id = "judge-modal-title";
  modal.setAttribute("aria-labelledby", "judge-modal-title");

  overlay.appendChild(modal);
  document.body.appendChild(overlay);

  // Save trigger for focus return
  overlay._triggerEl = document.activeElement;

  // Focus trap + Escape key
  const _handleKeyDown = (e) => {
    if (e.key === "Escape") {
      _closeModal();
      return;
    }
    if (e.key === "Tab") {
      const focusable = modal.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])');
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  };
  overlay.addEventListener("keydown", _handleKeyDown);

  // Animate in and move focus
  requestAnimationFrame(() => {
    overlay.classList.add("visible");
    closeBtn.focus();
  });
}

function _closeModal() {
  const overlay = document.querySelector(".judge-overlay");
  if (!overlay) return;
  const triggerEl = overlay._triggerEl;
  overlay.classList.remove("visible");
  setTimeout(() => {
    overlay.remove();
    if (triggerEl && triggerEl.focus) triggerEl.focus();
  }, 200);
}

function _createProviderCard(provider, isSelected) {
  const card = document.createElement("div");
  card.className = "judge-provider-card" + (isSelected ? " selected" : "");

  const avatar = document.createElement("span");
  avatar.className = "judge-provider-avatar";
  avatar.textContent = PROVIDER_AVATARS[provider.name] || "\u25CF";

  const info = document.createElement("div");
  info.className = "judge-provider-info";

  const name = document.createElement("div");
  name.className = "judge-provider-name";
  name.textContent = provider.label;

  const desc = document.createElement("div");
  desc.className = "judge-provider-desc text-muted";
  if (provider.name === "claude-code") {
    desc.textContent = "Uses your Claude subscription";
  } else {
    desc.textContent = `${provider.model_count || 0} models`;
  }

  info.appendChild(name);
  info.appendChild(desc);
  card.appendChild(avatar);
  card.appendChild(info);
  return card;
}

async function _loadModelsIntoSelect(providerUrl, selectEl, currentModel) {
  try {
    const data = await api.post("/providers/fetch-models", { api_url: providerUrl });
    const models = data.models || [];
    selectEl.textContent = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.id;
      if (m.id === currentModel) opt.selected = true;
      selectEl.appendChild(opt);
    }
    if (models.length === 0) {
      const opt = document.createElement("option");
      opt.value = currentModel || "";
      opt.textContent = currentModel || "(no models found)";
      selectEl.appendChild(opt);
    }
  } catch {
    // Keep existing options
  }
}

function _populateClaudeModels(selectEl, currentModel) {
  selectEl.textContent = "";
  for (const id of ["claude-sonnet-4-6", "claude-haiku-4-5", "claude-opus-4-6"]) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = id;
    if (id === currentModel) opt.selected = true;
    selectEl.appendChild(opt);
  }
}

async function _saveConfig(url, model, apiKeyEnv) {
  cachedConfig = { url, model, api_key_env: apiKeyEnv };
  await api.post("/judge/config", cachedConfig);
}

function _findProviderByUrl(url) {
  return cachedProviders.find((p) => p.url === url) || null;
}

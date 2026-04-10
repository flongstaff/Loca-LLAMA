/**
 * Settings tab — provider configuration, API key status, connection testing.
 * All data from own API; no user-supplied HTML rendered.
 */
import { api } from "./api.js";
import { renderJudgeConfig } from "./judge.js";

let loaded = false;

export function initSettings() {
  // Loads on-demand when tab is switched to
}

export async function loadSettings() {
  if (loaded) return;
  await Promise.all([
    renderProviders(),
    renderKeyStatus(),
    renderJudgeConfig(document.getElementById("settings-config")),
  ]);
  loaded = true;
}

async function renderProviders() {
  const container = document.getElementById("settings-providers");
  if (!container) return;

  container.textContent = "";
  const loading = document.createElement("p");
  loading.className = "loading";
  loading.textContent = "Loading providers…";
  container.appendChild(loading);

  try {
    const data = await api.get("/providers");
    const providers = data.providers || [];

    container.textContent = "";

    const heading = document.createElement("h3");
    heading.textContent = "Providers";
    container.appendChild(heading);

    if (providers.length === 0) {
      const msg = document.createElement("p");
      msg.className = "placeholder";
      msg.textContent = "No providers configured.";
      container.appendChild(msg);
      return;
    }

    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const headerRow = document.createElement("tr");
    for (const label of ["Provider", "Status", "Models", "URL", "Action"]) {
      const th = document.createElement("th");
      th.textContent = label;
      headerRow.appendChild(th);
    }
    thead.appendChild(headerRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    for (const p of providers) {
      const tr = document.createElement("tr");
      tr.style.setProperty("--row-i", String(providers.indexOf(p)));
      tr.className = "stagger-row";

      // Provider name
      const tdName = document.createElement("td");
      tdName.textContent = p.label;
      tdName.style.fontWeight = "600";
      tr.appendChild(tdName);

      // Status dot
      const tdStatus = document.createElement("td");
      const dot = document.createElement("span");
      dot.className = "status-dot " + statusClass(p.status);
      tdStatus.appendChild(dot);
      const statusText = document.createTextNode(" " + p.status);
      tdStatus.appendChild(statusText);
      tr.appendChild(tdStatus);

      // Model count
      const tdModels = document.createElement("td");
      tdModels.className = "num";
      tdModels.textContent = String(p.model_count || 0);
      tr.appendChild(tdModels);

      // URL
      const tdUrl = document.createElement("td");
      tdUrl.className = "text-muted";
      tdUrl.style.fontSize = "var(--text-xs)";
      tdUrl.textContent = p.url;
      tr.appendChild(tdUrl);

      // Test button
      const tdAction = document.createElement("td");
      if (p.status !== "offline") {
        const testBtn = document.createElement("button");
        testBtn.className = "btn btn-ghost";
        testBtn.textContent = "Test";
        testBtn.addEventListener("click", () => testConnection(p, testBtn));
        tdAction.appendChild(testBtn);
      }
      tr.appendChild(tdAction);

      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    container.appendChild(table);
  } catch (err) {
    container.textContent = "";
    const errEl = document.createElement("p");
    errEl.className = "error-message";
    errEl.textContent = "Failed to load providers: " + err.message;
    container.appendChild(errEl);
  }
}

async function renderKeyStatus() {
  const container = document.getElementById("settings-keys");
  if (!container) return;

  container.textContent = "";

  try {
    const data = await api.get("/providers/keys");
    const keys = data.keys || {};

    const heading = document.createElement("h3");
    heading.textContent = "API Keys";
    container.appendChild(heading);

    const desc = document.createElement("p");
    desc.className = "text-muted mb-3";
    desc.textContent = "Environment variables detected (values never exposed):";
    container.appendChild(desc);

    const grid = document.createElement("div");
    grid.className = "detail-grid";

    for (const [key, isSet] of Object.entries(keys)) {
      const item = document.createElement("div");
      item.className = "detail-item";

      const label = document.createElement("span");
      label.className = "label";
      label.textContent = key;

      const value = document.createElement("span");
      value.className = "value";
      const dot = document.createElement("span");
      dot.className = "status-dot " + (isSet ? "online" : "offline");
      value.appendChild(dot);
      const text = document.createTextNode(isSet ? " Set" : " Not set");
      value.appendChild(text);

      item.appendChild(label);
      item.appendChild(value);
      grid.appendChild(item);
    }

    container.appendChild(grid);
  } catch {
    // Silent — keys section is optional
  }
}

async function testConnection(provider, btn) {
  const originalText = btn.textContent;
  btn.textContent = "Testing…";
  btn.disabled = true;

  try {
    const result = await api.post("/providers/test", {
      api_url: provider.url,
      api_key_env: null,
    });

    btn.textContent = result.ok ? "Connected" : "Failed";
    btn.style.color = result.ok ? "var(--success)" : "var(--danger)";

    setTimeout(() => {
      btn.textContent = originalText;
      btn.style.color = "";
      btn.disabled = false;
    }, 2000);
  } catch {
    btn.textContent = "Error";
    btn.style.color = "var(--danger)";
    setTimeout(() => {
      btn.textContent = originalText;
      btn.style.color = "";
      btn.disabled = false;
    }, 2000);
  }
}

function statusClass(status) {
  if (status === "online" || status === "configured") return "online";
  if (status === "auth_error") return "loading";
  return "offline";
}

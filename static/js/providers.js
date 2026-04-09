/**
 * Provider status module — fetches discovered providers and renders
 * status pills in the topbar. All data comes from own API; labels
 * are escaped via textContent before insertion.
 */
import { api } from "./api.js";

const AVATARS = {
  omlx: "\u2B22",        // ⬢
  ollama: "\u25CE",       // ◎
  "lm-studio": "\u25A3",  // ▣
  sglang: "\u25C8",       // ◈
  "llama-cpp": "\u25B7",  // ▷
  litellm: "\u25C6",      // ◆
  anthropic: "\u2756",    // ❖
  openrouter: "\u2740",   // ❀
  openai: "\u25CB",       // ○
};

let providers = [];

export function initProviders() {
  loadProviders();
}

export async function loadProviders() {
  const container = document.getElementById("topbar-providers");
  if (!container) return;

  try {
    const data = await api.get("/providers");
    providers = data.providers || [];
    renderProviderPills(container);
  } catch {
    container.textContent = "";
  }
}

function renderProviderPills(container) {
  // Clear existing content
  container.textContent = "";

  const online = providers.filter(
    (p) => p.status === "online" && p.model_count > 0
  );

  for (const p of online) {
    const pill = document.createElement("span");
    pill.className = "provider-pill";

    const avatar = document.createElement("span");
    avatar.className = "provider-avatar";
    avatar.textContent = AVATARS[p.name] || "\u25CB";

    const name = document.createElement("span");
    name.className = "provider-name";
    name.textContent = p.label;

    const dot = document.createElement("span");
    dot.className = "status-dot online";

    const count = document.createElement("span");
    count.className = "provider-count";
    count.textContent = p.model_count === 1 ? "1 model" : `${p.model_count} models`;

    pill.append(avatar, name, dot, count);
    container.appendChild(pill);
  }
}

export function getProviders() {
  return providers;
}

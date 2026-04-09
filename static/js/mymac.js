import { api } from "./api.js";
import { escapeHtml } from "./utils.js";

let macData = null;

const LLAMA_SVG = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="80" height="80" class="llama-hero">
  <g fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <ellipse cx="60" cy="72" rx="28" ry="18" fill="var(--accent-subtle)"/>
    <path d="M48 58 Q44 38 46 22"/><path d="M56 56 Q54 38 52 22"/>
    <ellipse cx="49" cy="20" rx="8" ry="7" fill="var(--accent-subtle)"/>
    <path d="M43 14 L40 4 L45 12"/><path d="M55 14 L58 4 L53 12"/>
    <circle cx="47" cy="19" r="1.5" fill="var(--accent)"/>
    <path d="M44 23 Q49 26 54 23"/>
    <line x1="40" y1="86" x2="38" y2="102"/><line x1="50" y1="88" x2="49" y2="102"/>
    <line x1="70" y1="88" x2="71" y2="102"/><line x1="80" y1="86" x2="82" y2="102"/>
    <path d="M88 65 Q96 55 92 45"/>
    <line x1="36" y1="102" x2="40" y2="102"/><line x1="47" y1="102" x2="51" y2="102"/>
    <line x1="69" y1="102" x2="73" y2="102"/><line x1="80" y1="102" x2="84" y2="102"/>
  </g>
</svg>`;

export async function loadMyMac() {
  const container = document.getElementById("mymac-content");
  const memSection = document.getElementById("mymac-memory");

  if (!container || !memSection) {
    console.error("My Mac: missing DOM elements", { container, memSection });
    return;
  }

  container.innerHTML = '<p class="loading">Detecting hardware…</p>';
  memSection.innerHTML = "";

  try {
    const detect = await api.get("/hardware/detect");
    if (!detect.detected || !detect.name) {
      container.innerHTML = '<p class="error-message">Could not detect Apple Silicon hardware. This feature requires a Mac with Apple Silicon.</p>';
      return;
    }

    const [spec, mem] = await Promise.all([
      api.get(`/hardware/${encodeURIComponent(detect.name)}`),
      api.get("/memory/current"),
    ]);

    macData = { detect, spec, mem };
    renderHardware(spec);
    renderMemory(mem);
    startMemoryPoll();
    loadTopModels(detect.name);
  } catch (err) {
    container.innerHTML = `<p class="error-message">${escapeHtml(err.message)}</p>`;
  }
}

function renderHardware(spec) {
  const container = document.getElementById("mymac-content");
  // All dynamic values are escaped via escapeHtml or are numeric properties from our own API
  container.innerHTML = `
    <div class="mymac-hero">
      ${LLAMA_SVG}
      <div class="mymac-hero-text">
        <h3>${escapeHtml(spec.chip)}</h3>
        <span class="badge comfortable">${escapeHtml(spec.name)}</span>
        <p class="text-muted">${spec.memory_gb} GB unified memory &middot; ${spec.memory_bandwidth_gbs} GB/s bandwidth</p>
      </div>
    </div>
    <div class="detail-grid compact">
      <div class="detail-item"><span class="label">CPU</span><span class="value">${spec.cpu_cores} cores</span></div>
      <div class="detail-item"><span class="label">GPU</span><span class="value">${spec.gpu_cores} cores</span></div>
      <div class="detail-item"><span class="label">Neural Engine</span><span class="value">${spec.neural_engine_cores} cores</span></div>
      <div class="detail-item"><span class="label">Usable for LLMs</span><span class="value">${spec.usable_memory_gb.toFixed(1)} GB</span></div>
      <div class="detail-item"><span class="label">GPU TFLOPS</span><span class="value">${spec.gpu_tflops}</span></div>
      <div class="detail-item"><span class="label">Bandwidth</span><span class="value">${spec.memory_bandwidth_gbs} GB/s</span></div>
    </div>
    <div id="mymac-top-models"></div>`;
}

async function loadTopModels(hardwareName) {
  const container = document.getElementById("mymac-top-models");
  if (!container) return;

  try {
    const resp = await api.post("/recommend", {
      hardware_name: hardwareName,
      use_case: "general",
      top_n: 3,
    });
    const models = resp.recommendations || [];
    if (models.length === 0) return;

    // All dynamic values escaped or numeric from our own API
    container.innerHTML = `
      <h4 class="section-label">Top Models for Your Mac</h4>
      <div class="rec-cards">
        ${models.map((m, i) => {
          const tierClass = (m.tier || "comfortable").toLowerCase().replace(/\s+/g, "-");
          const score = m.overall_score != null
            ? `<span class="rec-card-score ${scoreClassFromPct(m.overall_score)}">${m.overall_score}%</span>`
            : "";
          return `
            <div class="rec-card" style="--card-i:${i}">
              <div class="rec-card-header">
                <span class="rec-card-rank">#${i + 1}</span>
                ${score}
              </div>
              <div class="rec-card-name">${escapeHtml(m.model || m.name || "")}</div>
              <div class="rec-card-meta">
                <span class="badge ${tierClass}">${escapeHtml(m.quant || "")}</span>
                ${m.estimated_tps ? `<span class="text-muted">~${m.estimated_tps.toFixed(0)} tok/s</span>` : ""}
              </div>
            </div>`;
        }).join("")}
      </div>`;
  } catch {
    // Silent — recommendations are optional enhancement
  }
}

function scoreClassFromPct(pct) {
  if (pct >= 75) return "score-3";
  if (pct >= 50) return "score-2";
  if (pct >= 25) return "score-1";
  return "score-0";
}

function renderMemory(data) {
  const section = document.getElementById("mymac-memory");
  const pct = Math.min(100, Math.max(0, data.usage_pct));

  const pressureClass = data.pressure === "critical" ? "pressure-critical"
    : data.pressure === "warn" ? "pressure-warn"
    : "pressure-normal";

  section.innerHTML = `
    <h3>Live Memory</h3>
    <div class="memory-gauge">
      <div class="memory-bar">
        <div class="memory-fill ${pressureClass}" style="width:${pct}%"></div>
      </div>
      <div class="memory-gauge-label">${data.used_gb.toFixed(1)} / ${data.total_gb.toFixed(1)} GB (${pct.toFixed(0)}%)</div>
    </div>
    <div class="detail-grid">
      <div class="detail-item"><span class="label">Used</span><span class="value">${data.used_gb.toFixed(2)} GB</span></div>
      <div class="detail-item"><span class="label">Free</span><span class="value">${data.free_gb.toFixed(2)} GB</span></div>
      <div class="detail-item"><span class="label">Pressure</span><span class="value"><span class="pressure-badge ${pressureClass}">${escapeHtml(data.pressure)}</span></span></div>
    </div>`;
}

let mymacPollTimer = null;

function startMemoryPoll() {
  stopMemoryPoll();
  mymacPollTimer = setInterval(async () => {
    const tab = document.getElementById("tab-mymac");
    if (!tab || !tab.classList.contains("active")) {
      stopMemoryPoll();
      return;
    }
    try {
      const mem = await api.get("/memory/current");
      renderMemory(mem);
    } catch {
      // silent — keep showing last data
    }
  }, 3000);
}

export function stopMemoryPoll() {
  clearInterval(mymacPollTimer);
  mymacPollTimer = null;
}

export function initMyMac() {
  // Loads on-demand when tab is switched to
}

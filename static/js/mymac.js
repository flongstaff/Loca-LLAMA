import { api } from "./api.js";
import { escapeHtml, tierToCssClass } from "./utils.js";

let macData = null;

export async function loadMyMac() {
  const container = document.getElementById("mymac-content");
  const memSection = document.getElementById("mymac-memory");

  if (!container || !memSection) {
    console.error("My Mac: missing DOM elements", { container, memSection });
    return;
  }

  container.textContent = "";
  const loadingP = document.createElement("p");
  loadingP.className = "loading";
  loadingP.textContent = "Detecting hardware…";
  container.appendChild(loadingP);
  memSection.textContent = "";

  try {
    const detect = await api.get("/hardware/detect");
    if (!detect.detected || !detect.name) {
      container.textContent = "";
      const errP = document.createElement("p");
      errP.className = "error-message";
      errP.textContent = "Could not detect Apple Silicon hardware. This feature requires a Mac with Apple Silicon.";
      container.appendChild(errP);
      return;
    }

    const [spec, mem, recData] = await Promise.all([
      api.get(`/hardware/${encodeURIComponent(detect.name)}`),
      api.get("/memory/current"),
      api.post("/recommend", { hardware_name: detect.name, use_case: "general" }).catch(() => null),
    ]);

    macData = { detect, spec, mem };
    renderLanding(spec, recData);
    renderMemory(mem);
    startMemoryPoll();
  } catch (err) {
    container.textContent = "";
    const errP = document.createElement("p");
    errP.className = "error-message";
    errP.textContent = err.message;
    container.appendChild(errP);
  }
}

function renderLanding(spec, recData) {
  const container = document.getElementById("mymac-content");
  container.textContent = "";

  // 1. Hardware identity — show first so users see their specs before recommendations
  const hwHeader = document.createElement("div");
  hwHeader.className = "mymac-header";
  const h3 = document.createElement("h3");
  h3.textContent = spec.chip;

  // Hardware spec pill badges
  const hwPills = document.createElement("div");
  hwPills.className = "hw-pills";
  const specs = [
    { label: spec.name, cls: "accent" },
    { label: spec.memory_gb + " GB", cls: "" },
    { label: spec.memory_bandwidth_gbs + " GB/s", cls: "" },
    { label: spec.gpu_cores + " GPU cores", cls: "" },
  ];
  for (const s of specs) {
    const pill = document.createElement("span");
    pill.className = "hw-pill" + (s.cls ? " hw-pill--" + s.cls : "");
    pill.textContent = s.label;
    hwPills.appendChild(pill);
  }

  hwHeader.appendChild(h3);
  hwHeader.appendChild(hwPills);
  container.appendChild(hwHeader);

  // Stats strip
  const strip = document.createElement("div");
  strip.className = "stats-strip";
  const cells = [
    ["CPU", spec.cpu_cores, "cores"],
    ["GPU", spec.gpu_cores, "cores"],
    ["Memory", spec.memory_gb, "GB"],
    ["Available for LLMs", spec.usable_memory_gb.toFixed(1), "GB"],
    ["Bandwidth", spec.memory_bandwidth_gbs, "GB/s"],
    ["GPU TFLOPS", spec.gpu_tflops, ""],
  ];
  for (const [label, val, unit] of cells) {
    const cell = document.createElement("div");
    cell.className = "stat-cell";
    const lbl = document.createElement("div");
    lbl.className = "stat-label";
    lbl.textContent = label;
    const value = document.createElement("div");
    value.className = "stat-val";
    value.textContent = val + (unit ? " " : "");
    if (unit) {
      const u = document.createElement("span");
      u.className = "unit";
      u.textContent = unit;
      value.appendChild(u);
    }
    cell.appendChild(lbl);
    cell.appendChild(value);
    strip.appendChild(cell);
  }
  container.appendChild(strip);

  // 2. Hero tagline
  const hero = document.createElement("div");
  hero.className = "mymac-hero mymac-hero--compact";
  const llama = document.createElement("pre");
  llama.className = "hero-llama";
  llama.textContent = "  ^__^\n  (oo)\\_______\n  (__)\\       )\\/\\\n      ||----w |\n      ||     ||";
  const tagline = document.createElement("p");
  tagline.className = "hero-tagline";
  tagline.textContent = "Your Mac. Your models. No cloud required.";
  hero.appendChild(llama);
  hero.appendChild(tagline);
  container.appendChild(hero);

  // 3. Top 3 recommendations
  const recs = recData?.recommendations;
  if (recs && recs.length > 0) {
    const recSection = document.createElement("div");
    recSection.className = "mymac-recs";

    const recHeader = document.createElement("h3");
    recHeader.textContent = "Top Models for Your Mac";
    recSection.appendChild(recHeader);

    const grid = document.createElement("div");
    grid.className = "rec-card-grid";

    const top3 = recs.slice(0, 3);
    top3.forEach((r, i) => {
      const card = document.createElement("div");
      card.className = "rec-card";
      card.style.setProperty("--card-i", i);
      if (i === 0) card.classList.add("rec-card--top");

      const rank = document.createElement("span");
      rank.className = "rec-card-rank";
      rank.textContent = "#" + r.rank;

      const name = document.createElement("div");
      name.className = "rec-card-name";
      name.textContent = r.model_name;

      const quant = document.createElement("div");
      quant.className = "rec-card-quant";
      quant.textContent = r.quant_name;

      const stats = document.createElement("div");
      stats.className = "rec-card-stats";

      const speed = document.createElement("span");
      speed.className = "rec-card-stat";
      speed.textContent = r.estimated_tok_per_sec != null
        ? r.estimated_tok_per_sec.toFixed(1) + " tok/s"
        : "\u2014";

      const mem = document.createElement("span");
      mem.className = "rec-card-stat";
      mem.textContent = r.total_memory_gb.toFixed(1) + " GB";

      const badge = document.createElement("span");
      badge.className = "badge " + tierToCssClass(r.tier);
      badge.textContent = r.tier_label;

      stats.appendChild(speed);
      stats.appendChild(mem);
      stats.appendChild(badge);

      card.appendChild(rank);
      card.appendChild(name);
      card.appendChild(quant);
      card.appendChild(stats);

      const link = document.createElement("button");
      link.className = "btn btn-ghost rec-card-action";
      link.textContent = "Benchmark \u2192";
      link.addEventListener("click", () => {
        const tab = document.querySelector("[data-tab=benchmark]");
        if (tab) tab.click();
      });
      card.appendChild(link);

      grid.appendChild(card);
    });

    recSection.appendChild(grid);

    const seeAll = document.createElement("button");
    seeAll.className = "btn btn-ghost mt-2";
    seeAll.textContent = "See all recommendations \u2192";
    seeAll.addEventListener("click", () => {
      const tab = document.querySelector("[data-tab=whatcanrun]");
      if (tab) tab.click();
    });
    recSection.appendChild(seeAll);

    container.appendChild(recSection);
  }
}

function renderMemory(data) {
  const section = document.getElementById("mymac-memory");
  const pct = Math.min(100, Math.max(0, data.usage_pct));

  const pressureClass = data.pressure === "critical" ? "pressure-critical"
    : data.pressure === "warn" ? "pressure-warn"
    : "pressure-normal";

  section.textContent = "";

  const h3 = document.createElement("h3");
  h3.textContent = "Memory Usage (Live)";
  section.appendChild(h3);

  const gauge = document.createElement("div");
  gauge.className = "memory-gauge";

  const bar = document.createElement("div");
  bar.className = "memory-bar";
  const fill = document.createElement("div");
  fill.className = "memory-fill " + pressureClass;
  fill.style.width = pct + "%";
  bar.appendChild(fill);
  gauge.appendChild(bar);

  const label = document.createElement("div");
  label.className = "memory-gauge-label";
  label.textContent = `${data.used_gb.toFixed(1)} / ${data.total_gb.toFixed(1)} GB (${pct.toFixed(0)}%)`;
  gauge.appendChild(label);
  section.appendChild(gauge);

  const grid = document.createElement("div");
  grid.className = "detail-grid";

  const items = [
    ["Used", data.used_gb.toFixed(2) + " GB"],
    ["Free", data.free_gb.toFixed(2) + " GB"],
  ];
  items.forEach(([lbl, val]) => {
    const item = document.createElement("div");
    item.className = "detail-item";
    const labelEl = document.createElement("span");
    labelEl.className = "label";
    labelEl.textContent = lbl;
    const valueEl = document.createElement("span");
    valueEl.className = "value";
    valueEl.textContent = val;
    item.appendChild(labelEl);
    item.appendChild(valueEl);
    grid.appendChild(item);
  });

  // Pressure badge
  const pressureItem = document.createElement("div");
  pressureItem.className = "detail-item";
  const pressureLabel = document.createElement("span");
  pressureLabel.className = "label";
  pressureLabel.textContent = "Pressure";
  const pressureValue = document.createElement("span");
  pressureValue.className = "value";
  const badge = document.createElement("span");
  badge.className = "pressure-badge " + pressureClass;
  const pressureText = data.pressure === "warn" ? "Warning" : data.pressure.charAt(0).toUpperCase() + data.pressure.slice(1);
  badge.textContent = pressureText;
  pressureValue.appendChild(badge);
  pressureItem.appendChild(pressureLabel);
  pressureItem.appendChild(pressureValue);
  grid.appendChild(pressureItem);

  section.appendChild(grid);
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
  _initLlamaBlink();
}

// ── Llama Blink Easter Egg ──────────────────────────────────────────

function _initLlamaBlink() {
  const BLINK_MIN = 4000;
  const BLINK_MAX = 6000;
  const BLINK_MS = 150;

  function schedule() {
    const delay = BLINK_MIN + Math.random() * (BLINK_MAX - BLINK_MIN);
    setTimeout(() => {
      if (matchMedia("(prefers-reduced-motion: reduce)").matches) { schedule(); return; }
      const el = document.querySelector(".hero-llama");
      if (!el || !el.closest(".tab-content.active")) { schedule(); return; }
      const original = el.textContent;
      el.textContent = original.replace("(oo)", "(--)");
      setTimeout(() => { el.textContent = original; schedule(); }, BLINK_MS);
    }, delay);
  }

  schedule();
}

/**
 * What Can I Run? — Unified tab merging Recommendations, Compatibility, and VRAM Calculator.
 * Sub-pills switch between three views with a shared hardware selector.
 */
import { api } from "./api.js";
import { escapeHtml, tierToCssClass, detectHardware } from "./utils.js";
import { drawBarChart, observeResize, getChartPalette } from "./chart.js";

// ── Shared state ────────────────────────────────────────────────────

let hwList = [];
let quantList = [];
let familyList = [];
let activeView = "recommend"; // "recommend" | "allmodels" | "calculator"

// ── Recommend state ─────────────────────────────────────────────────

let recResults = [];
let recSortCol = "rank";
let recSortAsc = true;
let recSelectedModel = null;

// ── Compat state ────────────────────────────────────────────────────

let compatResults = [];
let compatSortCol = "tier";
let compatSortAsc = true;

const TIER_ORDER = { full_gpu: 0, comfortable: 1, tight_fit: 2, partial: 3, wont_fit: 4 };

// ── Calculator state ────────────────────────────────────────────────

let calcModels = [];
let calcDebounce = null;

function contextFromRange(val) {
  return Math.round(Math.pow(2, val));
}

function formatContextLabel(ctx) {
  return ctx >= 1024 ? `${(ctx / 1024).toFixed(0)}K` : String(ctx);
}

// ── Initialization ──────────────────────────────────────────────────

export function initWhatCanRun() {
  // Sub-pill switching
  document.querySelectorAll("#wcr-pills .pill").forEach(pill => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("#wcr-pills .pill").forEach(p => p.classList.remove("active"));
      pill.classList.add("active");
      switchView(pill.dataset.view);
    });
  });

  // Detect hardware button
  const hwSelect = document.getElementById("wcr-hw-select");
  const detectBtn = document.getElementById("wcr-detect-btn");
  const feedbackEl = document.getElementById("wcr-detect-feedback");
  detectBtn.addEventListener("click", () => detectHardware(hwSelect, detectBtn, feedbackEl));

  // Load shared dropdowns
  loadDropdowns();

  // Recommend: use case change
  document.getElementById("wcr-usecase-select").addEventListener("change", () => {
    if (hwSelect.value && recResults.length > 0) runRecommend();
  });

  // Recommend: analyze button
  document.getElementById("wcr-rec-btn").addEventListener("click", runRecommend);

  // Compat: analyze button
  document.getElementById("wcr-compat-btn").addEventListener("click", runCompat);

  // Compat: filter changes
  document.getElementById("wcr-only-fits").addEventListener("change", () => {
    if (compatResults.length > 0) runCompat();
  });
  document.getElementById("wcr-family-select").addEventListener("change", () => {
    if (hwSelect.value) runCompat();
  });

  // Calculator: model autofill
  document.getElementById("wcr-calc-model").addEventListener("change", (e) => {
    if (e.target.value) fillCalcModel(parseInt(e.target.value, 10));
  });

  // Calculator: context range
  const ctxRange = document.getElementById("wcr-calc-context-range");
  ctxRange.addEventListener("input", () => {
    document.getElementById("wcr-calc-context-label").textContent =
      formatContextLabel(contextFromRange(parseFloat(ctxRange.value)));
    scheduleCalcEstimate();
  });

  // Calculator: numeric inputs
  ["wcr-calc-params", "wcr-calc-bpw", "wcr-calc-layers", "wcr-calc-kv-heads", "wcr-calc-head-dim"].forEach(id => {
    document.getElementById(id).addEventListener("input", scheduleCalcEstimate);
  });

  // Calculator: selects
  document.getElementById("wcr-calc-kv-bits").addEventListener("change", scheduleCalcEstimate);
  document.getElementById("wcr-calc-inference").addEventListener("change", scheduleCalcEstimate);
  document.addEventListener("themechange", () => scheduleCalcEstimate());

  // Initial calculator estimate
  runCalcEstimate();
}

// ── Dropdown loading ────────────────────────────────────────────────

async function loadDropdowns() {
  try {
    const [hwData, quantData, modelData, calcData] = await Promise.all([
      api.get("/hardware"),
      api.get("/quantizations"),
      api.get("/models"),
      api.get("/calculator/models"),
    ]);

    hwList = hwData.hardware;
    quantList = quantData;
    familyList = modelData.families;
    calcModels = calcData.models;

    // Hardware (shared)
    const hwSelect = document.getElementById("wcr-hw-select");
    hwSelect.textContent = "";
    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = "Choose your Mac model…";
    hwSelect.appendChild(defaultOpt);
    hwList.forEach(hw => {
      const opt = document.createElement("option");
      opt.value = hw.name;
      opt.textContent = `${hw.name} (${hw.memory_gb}GB, ${hw.memory_bandwidth_gbs} GB/s)`;
      hwSelect.appendChild(opt);
    });

    hwSelect.addEventListener("change", updateButtonStates);

    // Quant (compat)
    const quantSelect = document.getElementById("wcr-quant-select");
    quantSelect.textContent = "";
    const quantDefault = document.createElement("option");
    quantDefault.value = "";
    quantDefault.textContent = "Select quantization…";
    quantSelect.appendChild(quantDefault);
    quantData.formats.forEach(q => {
      const opt = document.createElement("option");
      opt.value = q.name;
      const rec = quantData.recommended.includes(q.name) ? " ★" : "";
      opt.textContent = `${q.name} (${q.bits_per_weight} bpw)${rec}`;
      quantSelect.appendChild(opt);
    });
    quantSelect.addEventListener("change", updateButtonStates);

    // Family (compat)
    const familySelect = document.getElementById("wcr-family-select");
    familySelect.textContent = "";
    const famDefault = document.createElement("option");
    famDefault.value = "";
    famDefault.textContent = "All Families";
    familySelect.appendChild(famDefault);
    familyList.forEach(f => {
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = f;
      familySelect.appendChild(opt);
    });

    // Calculator models
    const calcSelect = document.getElementById("wcr-calc-model");
    calcSelect.textContent = "";
    const calcDefault = document.createElement("option");
    calcDefault.value = "";
    calcDefault.textContent = "Custom parameters…";
    calcSelect.appendChild(calcDefault);
    calcModels.forEach((m, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${m.name} (${m.params_billion}B, ${m.num_layers}L)`;
      calcSelect.appendChild(opt);
    });

    // Auto-detect hardware
    const detectBtn = document.getElementById("wcr-detect-btn");
    const feedbackEl = document.getElementById("wcr-detect-feedback");
    detectHardware(hwSelect, detectBtn, feedbackEl);

    updateButtonStates();
  } catch (err) {
    console.error("What Can I Run: failed to load dropdowns", err);
    const container = document.getElementById("wcr-content");
    container.textContent = "";
    const p = document.createElement("p");
    p.className = "error-message";
    p.textContent = "Failed to load: " + err.message + " ";
    const retry = document.createElement("span");
    retry.className = "retry-link";
    retry.textContent = "Retry";
    retry.addEventListener("click", loadDropdowns);
    p.appendChild(retry);
    container.appendChild(p);
  }
}

function updateButtonStates() {
  const hw = document.getElementById("wcr-hw-select").value;
  const quant = document.getElementById("wcr-quant-select").value;
  document.getElementById("wcr-rec-btn").disabled = !hw;
  document.getElementById("wcr-compat-btn").disabled = !hw || !quant;
}

// ── View switching ──────────────────────────────────────────────────

function switchView(view) {
  activeView = view;
  document.querySelectorAll(".wcr-view").forEach(el => {
    el.classList.toggle("hidden", el.dataset.view !== view);
  });
}

// ── Recommend ───────────────────────────────────────────────────────

async function runRecommend() {
  const hwName = document.getElementById("wcr-hw-select").value;
  const useCase = document.getElementById("wcr-usecase-select").value;
  if (!hwName) return;

  const container = document.getElementById("wcr-rec-results");
  const summary = document.getElementById("wcr-rec-summary");
  const detail = document.getElementById("wcr-detail");
  container.textContent = "";
  const loadingP = document.createElement("p");
  loadingP.className = "loading";
  loadingP.textContent = "Finding best models…";
  container.appendChild(loadingP);
  summary.textContent = "";
  detail.classList.add("hidden");
  recSelectedModel = null;

  try {
    const data = await api.post("/recommend", { hardware_name: hwName, use_case: useCase });
    recResults = data.recommendations;

    if (data.count === 0) {
      summary.textContent = "";
      const msg = document.createElement("p");
      msg.className = "text-muted";
      msg.textContent = "No models fit in your VRAM for this use case. Try 'General' or switch to a higher-memory Mac configuration.";
      summary.appendChild(msg);
      container.textContent = "";
      return;
    }

    renderRecSummary(data);
    renderRecTable();
  } catch (err) {
    container.textContent = "";
    const errP = document.createElement("p");
    errP.className = "error-message";
    errP.textContent = err.message;
    container.appendChild(errP);
  }
}

function renderRecSummary(data) {
  const div = document.getElementById("wcr-rec-summary");
  div.textContent = "";
  const wrapper = document.createElement("div");
  wrapper.className = "tier-summary";
  const span = document.createElement("span");
  span.className = "text-muted";
  span.textContent = `${data.count} recommendations for `;
  const strong = document.createElement("strong");
  strong.textContent = data.hardware;
  span.appendChild(strong);
  span.appendChild(document.createTextNode(` (${data.use_case})`));
  wrapper.appendChild(span);
  div.appendChild(wrapper);
}

function renderRecTable() {
  const container = document.getElementById("wcr-rec-results");
  if (recResults.length === 0) {
    container.textContent = "";
    const p = document.createElement("p");
    p.className = "placeholder";
    p.textContent = "No models matched. Try selecting a different use case or check your hardware selection.";
    container.appendChild(p);
    return;
  }

  const sorted = sortResults(recResults, recSortCol, recSortAsc);

  const columns = [
    { key: "rank", label: "#" },
    { key: "model_name", label: "Model" },
    { key: "quant_name", label: "Quant" },
    { key: "total_memory_gb", label: "Memory (GB)" },
    { key: "memory_utilization_pct", label: "Util %" },
    { key: "tier", label: "Tier" },
    { key: "estimated_tok_per_sec", label: "Est. tok/s" },
    { key: "max_context_k", label: "Max Ctx" },
  ];

  const table = buildTable(columns, sorted, recSortCol, recSortAsc, (r) => {
    const tr = document.createElement("tr");
    tr.dataset.model = r.model_name;
    tr.className = "cursor-pointer" + (recSelectedModel === r.model_name ? " active-row" : "");
    tr.setAttribute("role", "button");
    tr.setAttribute("tabindex", "0");

    const cells = [
      { text: String(r.rank), cls: "num" },
      { text: r.model_name, cls: "model-name" },
      { text: r.quant_name },
      { text: r.total_memory_gb.toFixed(1), cls: "num" },
      { text: r.memory_utilization_pct.toFixed(0) + "%", cls: "num" },
      { badge: true, tier: r.tier, label: r.tier_label },
      { text: r.estimated_tok_per_sec != null ? r.estimated_tok_per_sec.toFixed(1) : "—", cls: "num" },
      { text: r.max_context_k || "—", cls: "num" },
    ];

    cells.forEach(c => {
      const td = document.createElement("td");
      if (c.cls) td.className = c.cls;
      if (c.badge) {
        const badge = document.createElement("span");
        badge.className = "badge " + tierToCssClass(c.tier);
        badge.textContent = c.label;
        td.appendChild(badge);
      } else {
        td.textContent = c.text;
      }
      tr.appendChild(td);
    });

    return tr;
  });

  container.textContent = "";
  container.appendChild(table);
  bindSortHeaders(container, "rec");
  bindRowClicks(container, "rec");
}

// ── Compat (All Models) ─────────────────────────────────────────────

async function runCompat() {
  const hwName = document.getElementById("wcr-hw-select").value;
  const quantName = document.getElementById("wcr-quant-select").value;
  const family = document.getElementById("wcr-family-select").value || undefined;
  const onlyFits = document.getElementById("wcr-only-fits").checked;
  if (!hwName || !quantName) return;

  const container = document.getElementById("wcr-compat-results");
  const summary = document.getElementById("wcr-compat-summary");
  const detail = document.getElementById("wcr-detail");
  container.textContent = "";
  const loadingP = document.createElement("p");
  loadingP.className = "loading";
  loadingP.textContent = "Analyzing…";
  container.appendChild(loadingP);
  summary.textContent = "";
  detail.classList.add("hidden");

  try {
    const data = await api.post("/analyze/all", {
      hardware_name: hwName,
      quant_names: [quantName],
      family,
      only_fits: onlyFits,
      include_partial: true,
    });

    compatResults = data.results;
    renderCompatSummary(data.summary, data.count);
    renderCompatTable();
  } catch (err) {
    container.textContent = "";
    const errP = document.createElement("p");
    errP.className = "error-message";
    errP.textContent = err.message;
    container.appendChild(errP);
  }
}

function renderCompatSummary(summary, count) {
  const div = document.getElementById("wcr-compat-summary");
  div.textContent = "";

  const tiers = [
    { key: "full_gpu", label: "Full GPU", css: "full-gpu" },
    { key: "comfortable", label: "Comfortable", css: "comfortable" },
    { key: "tight_fit", label: "Tight Fit", css: "tight-fit" },
    { key: "partial_offload", label: "Partial Offload", css: "partial-offload" },
    { key: "wont_fit", label: "Won't Fit", css: "wont-fit" },
  ];

  const wrapper = document.createElement("div");
  wrapper.className = "tier-summary";
  const countSpan = document.createElement("span");
  countSpan.className = "text-muted";
  countSpan.textContent = `${count} results:`;
  wrapper.appendChild(countSpan);

  tiers.filter(t => summary[t.key] > 0).forEach(t => {
    const span = document.createElement("span");
    span.className = "tier-count";
    const dot = document.createElement("span");
    dot.className = "tier-dot " + t.css;
    span.appendChild(dot);
    span.appendChild(document.createTextNode(` ${summary[t.key]} ${t.label}`));
    wrapper.appendChild(span);
  });

  div.appendChild(wrapper);
}

function renderCompatTable() {
  const container = document.getElementById("wcr-compat-results");
  if (compatResults.length === 0) {
    container.textContent = "";
    const p = document.createElement("p");
    p.className = "placeholder";
    p.textContent = "No models match these filters. Try a different quantization or uncheck 'Only show models that fit'.";
    container.appendChild(p);
    return;
  }

  const sorted = sortResults(compatResults, compatSortCol, compatSortAsc);

  const columns = [
    { key: "model_name", label: "Model" },
    { key: "total_memory_gb", label: "Total Mem (GB)" },
    { key: "headroom_gb", label: "Headroom (GB)" },
    { key: "memory_utilization_pct", label: "Util %" },
    { key: "tier", label: "Tier" },
    { key: "estimated_tok_per_sec", label: "Est. tok/s" },
  ];

  const table = buildTable(columns, sorted, compatSortCol, compatSortAsc, (r) => {
    const tr = document.createElement("tr");
    tr.dataset.model = r.model_name;
    tr.className = "cursor-pointer";
    tr.setAttribute("role", "button");
    tr.setAttribute("tabindex", "0");

    const cells = [
      { text: r.model_name, cls: "model-name" },
      { text: r.total_memory_gb.toFixed(1), cls: "num" },
      { text: r.headroom_gb.toFixed(1), cls: "num" },
      { text: r.memory_utilization_pct.toFixed(0) + "%", cls: "num" },
      { badge: true, tier: r.tier, label: r.tier_label },
      { text: r.estimated_tok_per_sec != null ? r.estimated_tok_per_sec.toFixed(1) : "—", cls: "num" },
    ];

    cells.forEach(c => {
      const td = document.createElement("td");
      if (c.cls) td.className = c.cls;
      if (c.badge) {
        const badge = document.createElement("span");
        badge.className = "badge " + tierToCssClass(c.tier);
        badge.textContent = c.label;
        td.appendChild(badge);
      } else {
        td.textContent = c.text;
      }
      tr.appendChild(td);
    });

    return tr;
  });

  container.textContent = "";
  container.appendChild(table);
  bindSortHeaders(container, "compat");
  bindRowClicks(container, "compat");
}

// ── Shared table helpers ────────────────────────────────────────────

function sortResults(results, sortCol, sortAsc) {
  return [...results].sort((a, b) => {
    let va, vb;
    if (sortCol === "tier") { va = TIER_ORDER[a.tier] ?? 5; vb = TIER_ORDER[b.tier] ?? 5; }
    else if (sortCol === "model_name") { va = a.model_name.toLowerCase(); vb = b.model_name.toLowerCase(); }
    else { va = a[sortCol] ?? 0; vb = b[sortCol] ?? 0; }
    if (va < vb) return sortAsc ? -1 : 1;
    if (va > vb) return sortAsc ? 1 : -1;
    return 0;
  });
}

function buildTable(columns, rows, sortCol, sortAsc, rowBuilder) {
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");

  columns.forEach(col => {
    const th = document.createElement("th");
    th.className = "sortable";
    th.dataset.sort = col.key;
    th.textContent = col.label;
    if (sortCol === col.key) th.classList.add(sortAsc ? "sort-asc" : "sort-desc");
    headerRow.appendChild(th);
  });

  thead.appendChild(headerRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  rows.forEach(r => tbody.appendChild(rowBuilder(r)));
  table.appendChild(tbody);

  return table;
}

function bindSortHeaders(container, type) {
  container.querySelectorAll("th.sortable").forEach(th => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (type === "rec") {
        if (recSortCol === col) recSortAsc = !recSortAsc;
        else { recSortCol = col; recSortAsc = true; }
        renderRecTable();
      } else {
        if (compatSortCol === col) compatSortAsc = !compatSortAsc;
        else { compatSortCol = col; compatSortAsc = true; }
        renderCompatTable();
      }
    });
  });
}

function bindRowClicks(container, type) {
  container.querySelectorAll("tr[data-model]").forEach(tr => {
    const handler = () => {
      const name = tr.dataset.model;
      if (type === "rec") {
        if (recSelectedModel === name) {
          recSelectedModel = null;
          document.getElementById("wcr-detail").classList.add("hidden");
          renderRecTable();
        } else {
          recSelectedModel = name;
          showRecDetail(name);
          renderRecTable();
        }
      } else {
        showCompatDetail(name);
      }
    };
    tr.addEventListener("click", handler);
    tr.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); handler(); }
    });
  });
}

// ── Detail panels ───────────────────────────────────────────────────

function showRecDetail(modelName) {
  const detail = document.getElementById("wcr-detail");
  const r = recResults.find(x => x.model_name === modelName);
  if (!r) return;

  detail.classList.remove("hidden");
  detail.textContent = "";
  detail.appendChild(buildDetailPanel(r, r.quant_name));
}

async function showCompatDetail(modelName) {
  const detail = document.getElementById("wcr-detail");
  const r = compatResults.find(x => x.model_name === modelName);
  if (!r) return;

  const hwName = document.getElementById("wcr-hw-select").value;
  const quantName = document.getElementById("wcr-quant-select").value;

  let maxCtx = "—";
  try {
    const mc = await api.post("/analyze/max-context", { hardware_name: hwName, model_name: modelName, quant_name: quantName });
    maxCtx = mc.max_context_k;
  } catch { /* ignore */ }

  detail.classList.remove("hidden");
  detail.textContent = "";
  detail.appendChild(buildDetailPanel(r, null, maxCtx));
}

function buildDetailPanel(r, quantName, maxCtxOverride) {
  const frag = document.createDocumentFragment();

  const h3 = document.createElement("h3");
  h3.textContent = r.model_name + " ";
  const badge = document.createElement("span");
  badge.className = "badge " + tierToCssClass(r.tier);
  badge.textContent = r.tier_label;
  h3.appendChild(badge);
  frag.appendChild(h3);

  if (quantName) {
    const p = document.createElement("p");
    p.className = "text-muted mb-2";
    p.textContent = "Recommended quantization: ";
    const strong = document.createElement("strong");
    strong.textContent = quantName;
    p.appendChild(strong);
    frag.appendChild(p);
  }

  const grid = document.createElement("div");
  grid.className = "detail-grid";

  const maxCtx = maxCtxOverride !== undefined ? maxCtxOverride : (r.max_context_k || "—");
  const items = [
    ["Model Size", r.model_size_gb.toFixed(2) + " GB"],
    ["KV Cache", r.kv_cache_gb.toFixed(2) + " GB"],
    ["Overhead", r.overhead_gb.toFixed(2) + " GB"],
    ["Total Memory", r.total_memory_gb.toFixed(2) + " GB"],
    ["Available", r.available_memory_gb.toFixed(1) + " GB"],
    ["Headroom", r.headroom_gb.toFixed(1) + " GB"],
    ["Utilization", r.memory_utilization_pct.toFixed(1) + "%"],
    ["Est. Speed", r.estimated_tok_per_sec != null ? r.estimated_tok_per_sec.toFixed(1) + " tok/s" : "—"],
    ["GPU Layers", r.gpu_layers != null ? r.gpu_layers + " / " + r.total_layers : "—"],
    ["GPU Offload", r.offload_pct != null ? r.offload_pct.toFixed(0) + "%" : "—"],
    ["Context", (r.context_length / 1024).toFixed(0) + "K"],
    ["Max Context", String(maxCtx)],
  ];

  items.forEach(([label, value]) => {
    const item = document.createElement("div");
    item.className = "detail-item";
    const lbl = document.createElement("span");
    lbl.className = "label";
    lbl.textContent = label;
    const val = document.createElement("span");
    val.className = "value";
    val.textContent = value;
    item.appendChild(lbl);
    item.appendChild(val);
    grid.appendChild(item);
  });

  frag.appendChild(grid);
  return frag;
}

// ── Calculator ──────────────────────────────────────────────────────

function fillCalcModel(index) {
  const m = calcModels[index];
  if (!m) return;
  document.getElementById("wcr-calc-params").value = m.params_billion;
  document.getElementById("wcr-calc-layers").value = m.num_layers;
  document.getElementById("wcr-calc-kv-heads").value = m.num_kv_heads;
  document.getElementById("wcr-calc-head-dim").value = m.head_dim;
  const logVal = Math.log2(m.default_context_length);
  const range = document.getElementById("wcr-calc-context-range");
  range.value = Math.max(7, Math.min(18, logVal));
  document.getElementById("wcr-calc-context-label").textContent = formatContextLabel(contextFromRange(range.value));
  scheduleCalcEstimate();
}

function scheduleCalcEstimate() {
  clearTimeout(calcDebounce);
  calcDebounce = setTimeout(runCalcEstimate, 150);
}

async function runCalcEstimate() {
  const params = {
    params_billion: parseFloat(document.getElementById("wcr-calc-params").value),
    bits_per_weight: parseFloat(document.getElementById("wcr-calc-bpw").value),
    num_layers: parseInt(document.getElementById("wcr-calc-layers").value, 10),
    num_kv_heads: parseInt(document.getElementById("wcr-calc-kv-heads").value, 10),
    head_dim: parseInt(document.getElementById("wcr-calc-head-dim").value, 10),
    context_length: contextFromRange(parseFloat(document.getElementById("wcr-calc-context-range").value)),
    kv_bits: parseInt(document.getElementById("wcr-calc-kv-bits").value, 10),
    inference_mode: document.getElementById("wcr-calc-inference").value,
  };

  if (Object.values(params).some(v => isNaN(v))) return;

  try {
    const data = await api.post("/calculator/estimate", params);
    document.getElementById("wcr-calc-model-size").textContent = data.model_size_gb.toFixed(2) + " GB";
    document.getElementById("wcr-calc-kv-cache").textContent = data.kv_cache_gb.toFixed(2) + " GB";
    document.getElementById("wcr-calc-overhead").textContent = data.overhead_gb.toFixed(2) + " GB";
    document.getElementById("wcr-calc-total").textContent = data.total_memory_gb.toFixed(2) + " GB";
    document.getElementById("wcr-calc-disk-size").textContent = data.on_disk_size_gb.toFixed(2) + " GB";
    renderCalcChart(data);
    renderCalcHardware(data.compatible_hardware);
  } catch (err) {
    document.getElementById("wcr-calc-total").textContent = "Error";
    const container = document.getElementById("wcr-calc-hw-table");
    container.textContent = "";
    const p = document.createElement("p");
    p.className = "error-message";
    p.textContent = err.message;
    container.appendChild(p);
  }
}

function renderCalcChart(data) {
  const canvas = document.getElementById("wcr-calc-chart");
  if (!canvas) return;

  const chartData = [{
    label: "Required",
    segments: [
      { label: "Model", value: data.model_size_gb, color: getChartPalette(3)[0] },
      { label: "KV Cache", value: data.kv_cache_gb, color: getChartPalette(3)[1] },
      { label: "Overhead", value: data.overhead_gb, color: getChartPalette(3)[2] },
    ],
  }];

  if (data.compatible_hardware?.length > 0) {
    for (const hw of data.compatible_hardware.slice(0, 5)) {
      chartData.push({
        label: hw.name,
        value: hw.memory_gb,
        color: hw.headroom_gb >= 8 ? getChartPalette(4)[1] : hw.headroom_gb >= 0 ? getChartPalette(4)[2] : getChartPalette(4)[3],
      });
    }
  }

  const opts = { title: "Memory Breakdown vs Hardware", unit: " GB", height: 200 };
  drawBarChart(canvas, chartData, opts);
  observeResize(canvas, () => drawBarChart(canvas, chartData, opts));
}

function renderCalcHardware(hardware) {
  const container = document.getElementById("wcr-calc-hw-table");
  container.textContent = "";

  if (!hardware?.length) {
    const p = document.createElement("p");
    p.className = "placeholder";
    p.textContent = "No compatible hardware found for this configuration.";
    container.appendChild(p);
    return;
  }

  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  ["Hardware", "Memory", "Tier", "Headroom", "Est. tok/s"].forEach(label => {
    const th = document.createElement("th");
    th.textContent = label;
    headerRow.appendChild(th);
  });
  thead.appendChild(headerRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  hardware.forEach(hw => {
    const tr = document.createElement("tr");

    const tdName = document.createElement("td");
    tdName.textContent = hw.name;
    tr.appendChild(tdName);

    const tdMem = document.createElement("td");
    tdMem.className = "num";
    tdMem.textContent = hw.memory_gb + " GB";
    tr.appendChild(tdMem);

    const tdTier = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "badge " + tierToCssClass(hw.tier);
    badge.textContent = hw.tier_label;
    tdTier.appendChild(badge);
    tr.appendChild(tdTier);

    const tdHead = document.createElement("td");
    tdHead.className = "num";
    tdHead.textContent = (hw.headroom_gb >= 0 ? "+" : "") + hw.headroom_gb.toFixed(1) + " GB";
    tr.appendChild(tdHead);

    const tdSpeed = document.createElement("td");
    tdSpeed.className = "num";
    tdSpeed.textContent = hw.estimated_tok_per_sec != null ? hw.estimated_tok_per_sec.toFixed(1) : "—";
    tr.appendChild(tdSpeed);

    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  container.appendChild(table);
}

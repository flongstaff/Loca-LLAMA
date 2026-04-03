/**
 * Results tab — loads saved benchmark data and renders leaderboard,
 * heatmaps, speed charts, and settings panels.
 */
import { api } from "./api.js";
import { escapeHtml } from "./utils.js";
import { drawBarChart, drawRadarChart, drawScatterPlot, observeResize } from "./chart.js";
import { getRuntimeIcon } from "./icons.js";

let scorecards = [];
let loaded = false;
let tooltipEl = null;

function ensureTooltip() {
  if (!tooltipEl) {
    tooltipEl = document.createElement("div");
    tooltipEl.className = "heatmap-tooltip";
    document.body.appendChild(tooltipEl);
  }
  return tooltipEl;
}

function showTooltip(e, html) {
  const tip = ensureTooltip();
  tip.innerHTML = html;
  tip.classList.add("visible");
  const rect = e.target.getBoundingClientRect();
  tip.style.left = `${rect.left + rect.width / 2}px`;
  tip.style.top = `${rect.bottom + 8}px`;
  tip.style.transform = "translateX(-50%)";
}

function hideTooltip() {
  if (tooltipEl) tooltipEl.classList.remove("visible");
}

// ── Public API ──────────────────────────────────────────────────────

export function initResults() {
  const refreshBtn = document.getElementById("results-refresh-btn");
  if (refreshBtn) refreshBtn.addEventListener("click", () => { loaded = false; loadResults(); });

  // Type filter pills
  document.querySelectorAll("#results-type-pills .pill").forEach(pill => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("#results-type-pills .pill").forEach(p => p.classList.remove("active"));
      pill.classList.add("active");
      applyFilters();
    });
  });

  const modelFilter = document.getElementById("results-model-filter");
  if (modelFilter) modelFilter.addEventListener("input", applyFilters);

  // Delegate to avoid inline onclick (blocked by CSP)
  document.addEventListener("click", (e) => {
    if (e.target && e.target.id === "results-go-benchmark-btn") {
      const tab = document.querySelector("[data-tab=benchmark]");
      if (tab) tab.click();
    }
  });
}

export async function loadResults() {
  if (loaded) return;
  const container = document.getElementById("results-leaderboard");
  if (!container) return;
  container.innerHTML = `
    <div style="padding: var(--space-4) 0;">
      ${Array.from({length: 8}, () => `
        <div class="skeleton-row">
          <div class="skeleton skeleton-bar" style="width: 30%; height: 16px;"></div>
          <div class="skeleton skeleton-bar" style="width: 10%;"></div>
          <div class="skeleton skeleton-bar" style="width: 12%;"></div>
          <div class="skeleton skeleton-bar" style="width: 12%;"></div>
          <div class="skeleton skeleton-bar" style="width: 10%;"></div>
          <div class="skeleton skeleton-bar" style="width: 10%;"></div>
        </div>`).join("")}
    </div>`;

  try {
    const data = await api.get("/results/scorecards");
    scorecards = data.scorecards || [];
    loaded = true;
    renderAll();
    renderRuntimePills();
  } catch (err) {
    container.innerHTML = `<p class="error-message">Failed to load results: ${escapeHtml(err.message)}</p>`;
  }
}

// ── Runtime Pills ───────────────────────────────────────────────────

function renderRuntimePills() {
  const container = document.getElementById("results-runtime-pills");
  if (!container || scorecards.length === 0) return;
  const runtimes = [...new Set(scorecards.map(sc => sc.runtime).filter(Boolean))];
  if (runtimes.length <= 1) { container.innerHTML = ""; return; }
  container.innerHTML = `<button class="pill active" data-runtime="">All Runtimes</button>` +
    runtimes.map(r => `<button class="pill" data-runtime="${escapeHtml(r)}">${escapeHtml(r)}</button>`).join("");
  container.querySelectorAll(".pill").forEach(pill => {
    pill.addEventListener("click", () => {
      container.querySelectorAll(".pill").forEach(p => p.classList.remove("active"));
      pill.classList.add("active");
      applyFilters();
    });
  });
}

// ── Render Pipeline ─────────────────────────────────────────────────

function renderAll() {
  renderLeaderboard();
  renderSpeedCharts();
  renderSpeedQualityScatter();
  renderQualityHeatmap();
  renderEvalSection();
  renderSqlHeatmap();
  renderModelRadar();
  renderModelDetails();
}

// ── Leaderboard ─────────────────────────────────────────────────────

function renderLeaderboard() {
  const container = document.getElementById("results-leaderboard");
  if (!container || scorecards.length === 0) {
    if (container) container.innerHTML = `
      <div class="empty-state">
        <div class="empty-state-icon">📊</div>
        <h4>No Benchmark Results Yet</h4>
        <p>Run speed, quality, eval, or SQL benchmarks to see your models compared here.</p>
        <button class="btn" id="results-go-benchmark-btn">Go to Benchmarks</button>
      </div>`;
    return;
  }

  // Group by category
  const groups = {};
  for (const sc of scorecards) {
    const cat = sc.category || "Unknown";
    if (!groups[cat]) groups[cat] = [];
    groups[cat].push(sc);
  }

  let rows = "";
  const catOrder = ["Cloud API", "Local (Large)", "Local (Medium)", "Local (Small)", "Local"];
  for (const cat of catOrder) {
    const cards = groups[cat];
    if (!cards) continue;
    rows += `<tr class="category-header"><td colspan="7">${escapeHtml(cat)}</td></tr>\n`;
    let rank = 0;
    for (const sc of cards) {
      rank++;
      const icon = getRuntimeIcon(sc.runtime);
      const spd = sc.speed ? `${sc.speed.tokens_per_second} t/s` : "—";
      const spdCls = sc.speed ? scoreClass(sc.speed.tokens_per_second / Math.max(...scorecards.filter(s => s.speed).map(s => s.speed.tokens_per_second), 1)) : "na";
      const qual = sc.quality ? `${(sc.quality.pass_rate * 100).toFixed(0)}%` : "—";
      const qualCls = sc.quality ? scoreClass(sc.quality.pass_rate) : "na";
      const evalBenches = sc.eval ? Object.values(sc.eval) : [];
      const evalAvg = evalBenches.length ? evalBenches.reduce((a, b) => a + b.score, 0) / evalBenches.length : -1;
      const evalStr = evalAvg >= 0 ? `${(evalAvg * 100).toFixed(0)}%` : "—";
      const evalCls = evalAvg >= 0 ? scoreClass(evalAvg) : "na";
      const sqlStr = sc.sql ? `${sc.sql.total_pass}/${sc.sql.total_questions}` : "—";
      const sqlCls = sc.sql ? scoreClass(sc.sql.pass_rate) : "na";
      const oCls = scoreClass(sc.overall_score / 100);
      const badge = sc === scorecards[0] ? " ★" : "";

      rows += `<tr data-model="${escapeHtml(sc.model)}" data-runtime="${escapeHtml(sc.runtime || "")}" data-category="${escapeHtml(cat)}">
        <td class="model-name"><span class="rank-number">#${rank}</span> ${icon}${escapeHtml(sc.model.slice(0, 45))}${badge}</td>
        <td class="${oCls}"><strong>${sc.overall_score.toFixed(0)}</strong></td>
        <td class="${spdCls}">${spd}</td>
        <td class="${qualCls}">${qual}</td>
        <td class="${evalCls}">${evalStr}</td>
        <td class="${sqlCls}">${sqlStr}</td>
        <td class="text-muted">${escapeHtml(sc.runtime || "")}</td>
      </tr>\n`;
    }
  }

  container.innerHTML = `
    <h3>Model Leaderboard</h3>
    <table id="results-leaderboard-table">
      <thead><tr>
        <th>Model</th><th>Overall</th><th>Speed</th>
        <th>Quality</th><th>Eval</th><th>SQL</th><th>Runtime</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>`;

  // Highlight best values per column
  requestAnimationFrame(() => {
    const table = document.getElementById("results-leaderboard-table");
    if (!table) return;
    for (const colIdx of [1, 2, 3, 4, 5]) {
      let bestVal = -Infinity;
      let bestTd = null;
      table.querySelectorAll("tbody tr:not(.category-header)").forEach(tr => {
        const td = tr.children[colIdx];
        if (!td) return;
        const text = td.textContent.replace(/[^0-9.]/g, "");
        const num = parseFloat(text);
        if (!isNaN(num) && num > bestVal) { bestVal = num; bestTd = td; }
      });
      if (bestTd) bestTd.classList.add("best-in-column");
    }
  });

  // Stagger-animate rows
  container.querySelectorAll("#results-leaderboard-table tbody tr:not(.category-header)").forEach((tr, i) => {
    tr.classList.add("stagger-row");
    tr.style.setProperty("--row-i", i);
  });
}

// ── Speed Charts ────────────────────────────────────────────────────

function renderSpeedCharts() {
  const container = document.getElementById("results-speed-charts");
  if (!container) return;
  const speedCards = scorecards.filter(sc => sc.speed && sc.speed.tokens_per_second > 0);
  if (speedCards.length === 0) { container.innerHTML = ""; return; }

  container.innerHTML = `
    <h3>Speed Dashboard</h3>
    <div class="results-chart-grid">
      <div class="chart-box"><h4>Generation Speed (tok/s)</h4><canvas id="results-speed-bar"></canvas></div>
      <div class="chart-box"><h4>Time to First Token (ms)</h4><canvas id="results-ttft-bar"></canvas></div>
    </div>`;

  // Draw after DOM insert
  requestAnimationFrame(() => {
    const spdData = speedCards.map(sc => ({ label: sc.model.slice(0, 20), value: sc.speed.tokens_per_second }));
    const spdCanvas = document.getElementById("results-speed-bar");
    if (spdCanvas) {
      const drawSpd = () => drawBarChart(spdCanvas, spdData, { title: "", unit: "", height: 220 });
      drawSpd();
      observeResize(spdCanvas, drawSpd);
    }

    const ttftData = speedCards.filter(sc => sc.speed.ttft_ms > 0)
      .map(sc => ({ label: sc.model.slice(0, 20), value: sc.speed.ttft_ms }));
    const ttftCanvas = document.getElementById("results-ttft-bar");
    if (ttftCanvas && ttftData.length) {
      const drawTtft = () => drawBarChart(ttftCanvas, ttftData, { title: "", unit: "ms", height: 220 });
      drawTtft();
      observeResize(ttftCanvas, drawTtft);
    }
  });
}

// ── Speed vs Quality Scatter ─────────────────────────────────────────

function renderSpeedQualityScatter() {
  const container = document.getElementById("results-scatter-chart");
  if (!container) return;
  const both = scorecards.filter(sc => sc.speed && sc.speed.tokens_per_second > 0 && sc.quality && sc.quality.pass_rate > 0);
  if (both.length < 2) { container.innerHTML = ""; return; }

  container.innerHTML = `
    <h3>Speed vs Quality</h3>
    <div class="chart-box"><canvas id="results-scatter-canvas"></canvas></div>`;

  requestAnimationFrame(() => {
    const canvas = document.getElementById("results-scatter-canvas");
    if (canvas) {
      const scatterData = both.map(sc => ({
        label: sc.model.slice(0, 20),
        x: sc.speed.tokens_per_second,
        y: sc.quality.pass_rate,
      }));
      const opts = { title: "", xLabel: "Tokens/sec", yLabel: "Quality Pass Rate", height: 350 };
      const draw = () => drawScatterPlot(canvas, scatterData, opts);
      draw();
      observeResize(canvas, draw);
    }
  });
}

// ── Model Radar Chart ────────────────────────────────────────────────

function renderModelRadar() {
  const container = document.getElementById("results-radar-chart");
  if (!container) return;
  // Pick top 5 models with the most benchmark dimensions
  const multi = scorecards.filter(sc => {
    let dims = 0;
    if (sc.speed && sc.speed.tokens_per_second > 0) dims++;
    if (sc.quality && sc.quality.pass_rate > 0) dims++;
    if (sc.eval && Object.keys(sc.eval).length > 0) dims++;
    if (sc.sql && sc.sql.pass_rate > 0) dims++;
    return dims >= 3;
  }).slice(0, 5);

  if (multi.length < 2) { container.innerHTML = ""; return; }

  container.innerHTML = `
    <h3>Model Comparison</h3>
    <div class="chart-box"><canvas id="results-radar-canvas"></canvas></div>`;

  requestAnimationFrame(() => {
    const canvas = document.getElementById("results-radar-canvas");
    if (!canvas) return;

    const maxSpeed = Math.max(...scorecards.filter(s => s.speed).map(s => s.speed.tokens_per_second), 1);
    const palette = ["#6c8cff", "#22c55e", "#f59e0b", "#e91e63", "#00bcd4"];

    const datasets = multi.map((sc, i) => {
      const evalAvg = sc.eval ? Object.values(sc.eval).reduce((a, b) => a + b.score, 0) / Object.values(sc.eval).length : 0;
      return {
        label: sc.model.slice(0, 20),
        values: [
          sc.speed ? sc.speed.tokens_per_second / maxSpeed : 0,
          sc.quality ? sc.quality.pass_rate : 0,
          evalAvg,
          sc.sql ? sc.sql.pass_rate : 0,
        ],
        color: palette[i % palette.length],
      };
    });

    const radarData = { labels: ["Speed", "Quality", "Eval", "SQL"], datasets };
    const radarOpts = { title: "", height: 380, maxValue: 1 };
    const draw = () => drawRadarChart(canvas, radarData, radarOpts);
    draw();
    observeResize(canvas, draw);
  });
}

// ── Quality Heatmap ─────────────────────────────────────────────────

function renderQualityHeatmap() {
  const container = document.getElementById("results-quality-heatmap");
  if (!container) return;
  const qualCards = scorecards.filter(sc => sc.quality && sc.quality.tasks && sc.quality.tasks.length > 0);
  if (qualCards.length === 0) { container.innerHTML = ""; return; }

  // Collect all task names
  const taskNames = [];
  for (const sc of qualCards) {
    for (const t of sc.quality.tasks) {
      if (t.name && !taskNames.includes(t.name)) taskNames.push(t.name);
    }
  }

  const headerCells = taskNames.map(t => `<th title="${escapeHtml(t)}">${escapeHtml(t.slice(0, 12))}</th>`).join("");

  let rows = "";
  for (const sc of qualCards) {
    const taskMap = {};
    for (const t of sc.quality.tasks) taskMap[t.name] = t;
    let cells = "";
    for (const name of taskNames) {
      const t = taskMap[name];
      if (!t) { cells += '<td class="cell-na"></td>'; continue; }
      const runnable = t.runnable || 0;
      const contains = t.contains || 0;
      let cls, tip;
      if (runnable === 1.0) { cls = "cell-pass"; tip = "pass (runnable)"; }
      else if (contains >= 0.8) { cls = "cell-pass"; tip = `pass (${(contains * 100).toFixed(0)}%)`; }
      else if (contains >= 0.5) { cls = "cell-partial"; tip = `partial (${(contains * 100).toFixed(0)}%)`; }
      else { cls = "cell-fail"; tip = "fail"; }
      if (t.tps > 0) tip += ` | ${t.tps.toFixed(1)} tok/s`;
      cells += `<td class="${cls}" title="${escapeHtml(sc.model + ': ' + name + ' — ' + tip)}"></td>`;
    }
    const pr = sc.quality.pass_rate || 0;
    const prCls = scoreClass(pr);
    rows += `<tr data-model="${escapeHtml(sc.model)}" data-runtime="${escapeHtml(sc.runtime || "")}"><td class="model-name">${escapeHtml(sc.model.slice(0, 30))} <span class="${prCls}">${(pr * 100).toFixed(0)}%</span></td>${cells}</tr>\n`;
  }

  // Footer
  let footerCells = "";
  for (const name of taskNames) {
    let total = 0, passed = 0;
    for (const sc of qualCards) {
      const t = (sc.quality.tasks || []).find(t => t.name === name);
      if (t) { total++; if ((t.runnable || 0) === 1.0 || (t.contains || 0) >= 0.8) passed++; }
    }
    const pct = total ? (passed / total * 100) : 0;
    const cls = pct >= 80 ? "footer-high" : pct >= 50 ? "footer-mid" : "footer-low";
    footerCells += `<td class="${cls}">${pct.toFixed(0)}%</td>`;
  }

  container.innerHTML = `
    <h3>Quality Benchmark</h3>
    <div class="heatmap-wrapper">
      <table class="heatmap-table">
        <thead><tr><th>Model</th>${headerCells}</tr></thead>
        <tbody>${rows}</tbody>
        <tfoot><tr class="pass-rate-footer"><td class="model-name">pass rate</td>${footerCells}</tr></tfoot>
      </table>
    </div>`;

  // Tooltip event delegation
  const wrapper = container.querySelector(".heatmap-wrapper");
  if (wrapper) {
    wrapper.addEventListener("mouseover", (e) => {
      const td = e.target.closest("td:not(.model-name)");
      if (!td || !td.title) return;
      const tipText = td.getAttribute("title");
      td.removeAttribute("title");
      td.dataset.tip = tipText;
      showTooltip(e, `<div class="tip-status">${escapeHtml(tipText)}</div>`);
    });
    wrapper.addEventListener("mouseout", (e) => {
      const td = e.target.closest("td:not(.model-name)");
      if (td && td.dataset.tip) {
        td.setAttribute("title", td.dataset.tip);
        delete td.dataset.tip;
      }
      hideTooltip();
    });
  }
}

// ── Eval Section ────────────────────────────────────────────────────

function renderEvalSection() {
  const container = document.getElementById("results-eval-section");
  if (!container) return;
  const evalCards = scorecards.filter(sc => sc.eval && Object.keys(sc.eval).length > 0);
  if (evalCards.length === 0) { container.innerHTML = ""; return; }

  // Collect all benchmark names
  const benchNames = [];
  for (const sc of evalCards) {
    for (const k of Object.keys(sc.eval)) {
      if (!benchNames.includes(k)) benchNames.push(k);
    }
  }

  const headerCells = benchNames.map(b => `<th>${escapeHtml(b.slice(0, 12))}</th>`).join("");
  let rows = "";
  for (const sc of evalCards) {
    let cells = "";
    for (const b of benchNames) {
      const val = sc.eval[b];
      if (val && typeof val.score === "number") {
        const cls = scoreClass(val.score);
        const detail = val.correct && val.total ? ` (${val.correct}/${val.total})` : "";
        cells += `<td class="${cls}">${(val.score * 100).toFixed(0)}%${detail}</td>`;
      } else {
        cells += '<td class="na">—</td>';
      }
    }
    rows += `<tr data-model="${escapeHtml(sc.model)}"><td class="model-name">${escapeHtml(sc.model.slice(0, 30))}</td>${cells}</tr>\n`;
  }

  container.innerHTML = `
    <h3>Evaluation Benchmarks</h3>
    <table>
      <thead><tr><th>Model</th>${headerCells}</tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ── SQL Heatmap ─────────────────────────────────────────────────────

function renderSqlHeatmap() {
  const container = document.getElementById("results-sql-heatmap");
  if (!container) return;
  const sqlCards = scorecards.filter(sc => sc.sql && sc.sql.questions && sc.sql.questions.length > 0);
  if (sqlCards.length === 0) { container.innerHTML = ""; return; }

  // Collect all questions, sorted by difficulty then ID
  const diffOrder = { trivial: 0, easy: 1, medium: 2, hard: 3 };
  const allQuestions = [];
  const seenIds = new Set();
  for (const sc of sqlCards) {
    for (const q of sc.sql.questions) {
      if (!seenIds.has(q.id)) { seenIds.add(q.id); allQuestions.push(q); }
    }
  }
  allQuestions.sort((a, b) => (diffOrder[a.difficulty] || 99) - (diffOrder[b.difficulty] || 99) || a.id - b.id);

  // Group questions by difficulty for tier header
  const tierGroups = [];
  let currentTier = null;
  let tierCount = 0;
  for (const q of allQuestions) {
    const d = q.difficulty || "unknown";
    if (d !== currentTier) {
      if (currentTier) tierGroups.push({ tier: currentTier, count: tierCount });
      currentTier = d;
      tierCount = 1;
    } else {
      tierCount++;
    }
  }
  if (currentTier) tierGroups.push({ tier: currentTier, count: tierCount });

  const tierHeaderCells = tierGroups.map(g => {
    const cls = `tier-${g.tier}-bg`;
    return `<th class="${cls}" colspan="${g.count}">${escapeHtml(g.tier)}</th>`;
  }).join("");

  const headerCells = allQuestions.map(q => {
    const diff = q.difficulty || "";
    return `<th class="tier-${diff}" title="Q${q.id}: ${diff}">Q${q.id}</th>`;
  }).join("");

  let rows = "";
  for (const sc of sqlCards) {
    const qMap = {};
    for (const q of sc.sql.questions) qMap[q.id] = q;
    let cells = "";
    for (const q of allQuestions) {
      const result = qMap[q.id];
      if (!result) { cells += '<td class="cell-na"></td>'; continue; }
      const status = result.status || "error";
      const retries = result.retries || 0;
      let tip = `Q${q.id}: ${status}`;
      if (retries > 0) tip += ` (${retries} retries)`;
      if (result.tps) tip += ` | ${result.tps.toFixed(1)} tok/s`;
      cells += `<td class="cell-${status}" title="${escapeHtml(sc.model + ' — ' + tip)}"></td>`;
    }
    const pr = sc.sql.pass_rate || 0;
    const prCls = scoreClass(pr);
    rows += `<tr data-model="${escapeHtml(sc.model)}" data-runtime="${escapeHtml(sc.runtime || "")}"><td class="model-name">${escapeHtml(sc.model.slice(0, 30))} <span class="${prCls}">${sc.sql.total_pass}/${sc.sql.total_questions}</span></td>${cells}</tr>\n`;
  }

  // Footer
  let footerCells = "";
  for (const q of allQuestions) {
    let total = 0, passed = 0;
    for (const sc of sqlCards) {
      const r = (sc.sql.questions || []).find(qq => qq.id === q.id);
      if (r) { total++; if (r.status === "pass") passed++; }
    }
    const pct = total ? (passed / total * 100) : 0;
    const cls = pct >= 80 ? "footer-high" : pct >= 50 ? "footer-mid" : "footer-low";
    footerCells += `<td class="${cls}">${pct.toFixed(0)}%</td>`;
  }

  container.innerHTML = `
    <h3>SQL Benchmark</h3>
    <div class="heatmap-wrapper">
      <table class="heatmap-table">
        <thead>
          <tr class="tier-header-row"><th></th>${tierHeaderCells}</tr>
          <tr><th>Model</th>${headerCells}</tr>
        </thead>
        <tbody>${rows}</tbody>
        <tfoot><tr class="pass-rate-footer"><td class="model-name">pass rate</td>${footerCells}</tr></tfoot>
      </table>
    </div>`;

  // Tooltip event delegation
  const wrapper = container.querySelector(".heatmap-wrapper");
  if (wrapper) {
    wrapper.addEventListener("mouseover", (e) => {
      const td = e.target.closest("td:not(.model-name)");
      if (!td || !td.title) return;
      const tipText = td.getAttribute("title");
      td.removeAttribute("title");
      td.dataset.tip = tipText;
      showTooltip(e, `<div class="tip-status">${escapeHtml(tipText)}</div>`);
    });
    wrapper.addEventListener("mouseout", (e) => {
      const td = e.target.closest("td:not(.model-name)");
      if (td && td.dataset.tip) {
        td.setAttribute("title", td.dataset.tip);
        delete td.dataset.tip;
      }
      hideTooltip();
    });
  }
}

// ── Model Details (expandable) ──────────────────────────────────────

function renderModelDetails() {
  const container = document.getElementById("results-model-details");
  if (!container || scorecards.length === 0) { if (container) container.innerHTML = ""; return; }

  let html = "<h3>Model Details</h3>";
  for (const sc of scorecards) {
    const oCls = scoreClass(sc.overall_score / 100);
    let body = `<p><strong>Runtime:</strong> ${escapeHtml(sc.runtime || "unknown")} &middot; <strong>Hardware:</strong> ${escapeHtml(sc.hardware || "unknown")}</p>`;

    if (sc.speed) {
      body += `<p><strong>Speed:</strong> ${sc.speed.tokens_per_second} tok/s, TTFT: ${sc.speed.ttft_ms.toFixed(0)} ms</p>`;
    }
    if (sc.quality) {
      body += `<p><strong>Quality:</strong> ${(sc.quality.pass_rate * 100).toFixed(0)}% pass rate (${sc.quality.tasks?.length || 0} tasks)</p>`;
    }
    if (sc.eval) {
      const benchmarks = Object.entries(sc.eval).map(([k, v]) => `${k}: ${(v.score * 100).toFixed(0)}%`).join(", ");
      body += `<p><strong>Eval:</strong> ${benchmarks}</p>`;
    }
    if (sc.sql) {
      body += `<p><strong>SQL:</strong> ${sc.sql.total_pass}/${sc.sql.total_questions} (${(sc.sql.pass_rate * 100).toFixed(0)}%)</p>`;
    }

    html += `
      <details class="model-card">
        <summary>
          <span class="model-name">${escapeHtml(sc.model)}</span>
          <span class="${oCls}">Score: ${sc.overall_score.toFixed(0)}</span>
          <span class="runtime-label">${escapeHtml(sc.runtime || "")}</span>
        </summary>
        <div class="card-body">${body}</div>
      </details>`;
  }
  container.innerHTML = html;
}

// ── Filter ──────────────────────────────────────────────────────────

function applyFilters() {
  const typeVal = (document.querySelector("#results-type-pills .pill.active") || {}).dataset?.filter || "";
  const runtimeVal = (document.querySelector("#results-runtime-pills .pill.active") || {}).dataset?.runtime || "";
  const textVal = ((document.getElementById("results-model-filter") || {}).value || "").toLowerCase();

  // Filter leaderboard rows
  document.querySelectorAll("#results-leaderboard-table tbody tr:not(.category-header)").forEach(tr => {
    const model = (tr.getAttribute("data-model") || "").toLowerCase();
    const runtime = (tr.getAttribute("data-runtime") || "").toLowerCase();
    if (!model) return;
    const textMatch = !textVal || model.includes(textVal);
    const runtimeMatch = !runtimeVal || runtime === runtimeVal.toLowerCase();
    tr.style.display = textMatch && runtimeMatch ? "" : "none";
  });

  // Show/hide category headers
  document.querySelectorAll("#results-leaderboard-table .category-header").forEach(ch => {
    let next = ch.nextElementSibling;
    let hasVisible = false;
    while (next && !next.classList.contains("category-header")) {
      if (next.style.display !== "none") hasVisible = true;
      next = next.nextElementSibling;
    }
    ch.style.display = hasVisible ? "" : "none";
  });

  // Filter heatmap rows
  document.querySelectorAll(".heatmap-table tbody tr").forEach(tr => {
    const model = (tr.getAttribute("data-model") || "").toLowerCase();
    if (!model) return;
    const runtimeMatch = !runtimeVal || (tr.getAttribute("data-runtime") || "").toLowerCase() === runtimeVal.toLowerCase();
    tr.style.display = (!textVal || model.includes(textVal)) && runtimeMatch ? "" : "none";
  });

  // Show/hide sections based on type filter
  const sections = {
    speed: "results-speed-charts",
    quality: "results-quality-heatmap",
    eval: "results-eval-section",
    sql: "results-sql-heatmap",
  };
  for (const [type, id] of Object.entries(sections)) {
    const el = document.getElementById(id);
    if (el) el.style.display = (!typeVal || typeVal === type) ? "" : "none";
  }
}

// ── Helpers ──────────────────────────────────────────────────────────

function scoreClass(ratio) {
  if (ratio >= 0.8) return "score-high";
  if (ratio >= 0.5) return "score-mid";
  return "score-low";
}

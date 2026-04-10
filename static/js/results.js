/**
 * Results tab — loads saved benchmark data and renders leaderboard,
 * heatmaps, speed charts, and settings panels.
 */
import { api } from "./api.js";
import { escapeHtml, renderScoreBar } from "./utils.js";
import { drawBarChart, drawRadarChart, drawScatterPlot, drawLineChart, drawGroupedBarChart, observeResize, getChartPalette } from "./chart.js";
import { getRuntimeIcon } from "./icons.js";

let scorecards = [];
let isExampleData = false;
let loaded = false;
let tooltipEl = null;
let resultsView = localStorage.getItem("loca-llama-results-view") || "table";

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

  // Type filter pills with aria-pressed
  document.querySelectorAll("#results-type-pills .pill").forEach(pill => {
    pill.setAttribute("aria-pressed", pill.classList.contains("active") ? "true" : "false");
    pill.addEventListener("click", () => {
      document.querySelectorAll("#results-type-pills .pill").forEach(p => {
        p.classList.remove("active");
        p.setAttribute("aria-pressed", "false");
      });
      pill.classList.add("active");
      pill.setAttribute("aria-pressed", "true");
      applyFilters();
    });
  });

  const modelFilter = document.getElementById("results-model-filter");
  if (modelFilter) {
    modelFilter.setAttribute("aria-label", "Filter models by name");
    modelFilter.addEventListener("input", applyFilters);
  }

  // Delegate to avoid inline onclick (blocked by CSP)
  document.addEventListener("click", (e) => {
    if (e.target && e.target.id === "results-go-benchmark-btn") {
      const tab = document.querySelector("[data-tab=benchmark]");
      if (tab) tab.click();
    }
  });

  // Export dropdown with ARIA
  const exportBtn = document.getElementById("results-export-btn");
  const exportMenu = document.getElementById("results-export-menu");
  if (exportBtn && exportMenu) {
    exportBtn.setAttribute("aria-haspopup", "true");
    exportBtn.setAttribute("aria-expanded", "false");
    exportBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = !exportMenu.classList.toggle("hidden");
      exportBtn.setAttribute("aria-expanded", String(isOpen));
    });
    document.addEventListener("click", () => {
      exportMenu.classList.add("hidden");
      exportBtn.setAttribute("aria-expanded", "false");
    });
    exportMenu.querySelectorAll(".export-option").forEach(opt => {
      opt.addEventListener("click", (e) => {
        e.stopPropagation();
        exportMenu.classList.add("hidden");
        handleExport(opt.dataset.format);
      });
    });
  }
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
    isExampleData = !!data.is_example;
    loaded = true;
    renderAll();
    renderRuntimePills();
    renderStatsStrip();
  } catch (err) {
    container.innerHTML = `<p class="error-message">Failed to load results: ${escapeHtml(err.message)}</p>`;
  }
}

// ── Stats Strip ────────────────────────────────────────────────────

async function renderStatsStrip() {
  const strip = document.getElementById("results-stats-strip");
  if (!strip) return;
  try {
    const summary = await api.get("/results/summary");
    strip.textContent = "";
    const stats = [
      { value: summary.model_count, label: "Models" },
      { value: summary.total_results, label: "Results" },
      { value: `${summary.best_overall.score}%`, label: "Top Composite" },
      { value: `${summary.fastest.tokens_per_second} tok/s`, label: "Fastest" },
    ];
    for (const s of stats) {
      const div = document.createElement("div");
      div.className = "stat";
      const val = document.createElement("span");
      val.className = "stat-value";
      val.textContent = String(s.value);
      const lbl = document.createElement("span");
      lbl.className = "stat-label";
      lbl.textContent = s.label;
      div.appendChild(val);
      div.appendChild(lbl);
      strip.appendChild(div);
    }
  } catch {
    strip.textContent = "";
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

function renderSummary() {
  let el = document.getElementById("results-summary");
  if (!el) {
    el = document.createElement("div");
    el.id = "results-summary";
    el.className = "results-summary";
    const toolbar = document.getElementById("results-controls");
    if (toolbar) toolbar.parentNode.insertBefore(el, toolbar);
  }

  if (scorecards.length === 0) {
    el.textContent = "";
    return;
  }

  const count = scorecards.length;
  const best = scorecards.reduce((a, b) => (a.overall_score >= b.overall_score ? a : b));
  const speedStr = best.speed ? ` at ${best.speed.tokens_per_second} tok/s` : "";

  el.textContent = "";
  const text = document.createElement("span");
  text.textContent = `${count} model${count !== 1 ? "s" : ""} benchmarked. Best overall: `;
  const strong = document.createElement("strong");
  strong.textContent = best.model;
  const score = document.createElement("span");
  score.className = "text-muted";
  score.textContent = ` (${best.overall_score.toFixed(0)} / 100${speedStr})`;
  el.appendChild(text);
  el.appendChild(strong);
  el.appendChild(score);
}

function renderAll() {
  renderSummary();
  renderLeaderboard();
  renderSectionNav();

  // Lazy-render remaining sections via IntersectionObserver
  const lazyTargets = [
    { id: "results-speed-charts", render: renderSpeedCharts, h: "260px" },
    { id: "results-scatter-chart", render: renderSpeedQualityScatter, h: "380px" },
    { id: "results-quality-heatmap", render: renderQualityHeatmap, h: "400px" },
    { id: "results-eval-section", render: renderEvalSection, h: "300px" },
    { id: "results-sql-heatmap", render: renderSqlHeatmap, h: "400px" },
    { id: "results-radar-chart", render: renderModelRadar, h: "380px" },
    { id: "results-fingerprints", render: renderCategoryFingerprints, h: "300px" },
    { id: "results-model-details", render: renderModelDetails, h: "500px" },
  ];

  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        const target = lazyTargets.find(t => t.id === entry.target.id);
        if (target) {
          target.render();
          observer.unobserve(entry.target);
        }
      }
    }
  }, { rootMargin: "200px" });

  for (const t of lazyTargets) {
    const el = document.getElementById(t.id);
    if (el) {
      if (!el.children.length) {
        const skel = document.createElement("div");
        skel.className = "skeleton";
        skel.style.height = t.h;
        skel.style.margin = "var(--space-3) 0";
        el.appendChild(skel);
      }
      observer.observe(el);
    }
  }
}

// ── Section Navigation ──────────────────────────────────────────────

function renderSectionNav() {
  let nav = document.getElementById("results-section-nav");
  if (!nav) {
    nav = document.createElement("div");
    nav.id = "results-section-nav";
    nav.className = "results-sections-nav";
    const toolbar = document.getElementById("results-controls");
    if (toolbar) toolbar.parentNode.insertBefore(nav, toolbar.nextSibling);
  }

  const sections = [
    { id: "results-leaderboard", label: "Leaderboard" },
    { id: "results-speed-charts", label: "Speed" },
    { id: "results-scatter-chart", label: "Speed vs Quality" },
    { id: "results-quality-heatmap", label: "Quality" },
    { id: "results-eval-section", label: "Eval" },
    { id: "results-sql-heatmap", label: "SQL" },
    { id: "results-radar-chart", label: "Comparison Radar" },
    { id: "results-model-details", label: "Model Cards" },
  ];

  nav.textContent = "";
  for (const s of sections) {
    const a = document.createElement("a");
    a.className = "section-link";
    a.href = `#${s.id}`;
    a.dataset.section = s.id;
    a.textContent = s.label;
    nav.appendChild(a);
  }

  nav.addEventListener("click", (e) => {
    const link = e.target.closest(".section-link");
    if (!link) return;
    e.preventDefault();
    const target = document.getElementById(link.dataset.section);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // IntersectionObserver to highlight active section
  const sectionObserver = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        nav.querySelectorAll(".section-link").forEach(l => l.classList.remove("active"));
        const activeLink = nav.querySelector(`[data-section="${entry.target.id}"]`);
        if (activeLink) activeLink.classList.add("active");
      }
    }
  }, { rootMargin: "-20% 0px -70% 0px" });

  for (const s of sections) {
    const el = document.getElementById(s.id);
    if (el) sectionObserver.observe(el);
  }
}

// ── Model Size Badge Helper ─────────────────────────────────────────

function extractModelSize(name) {
  const match = name.match(/(\d+(?:\.\d+)?)[Bb](?:-[A-Za-z0-9]+)?/);
  return match ? match[0] : null;
}

// ── Dashboard charts (used by leaderboard dashboard view) ───────────

function _renderDashCharts() {
  // Scatter
  const scatterCanvas = document.getElementById("dash-scatter-canvas");
  if (scatterCanvas) {
    const both = scorecards.filter(sc => {
      if (!sc.speed || sc.speed.tokens_per_second <= 0) return false;
      const evalBenches = sc.eval ? Object.values(sc.eval) : [];
      const evalAvg = evalBenches.length ? evalBenches.reduce((a, b) => a + b.score, 0) / evalBenches.length : -1;
      return (sc.quality && sc.quality.pass_rate > 0) || evalAvg > 0 || (sc.realworld && sc.realworld.pass_rate > 0);
    });
    if (both.length >= 2) {
      const style = getComputedStyle(document.documentElement);
      const tierColors = {
        full_gpu: style.getPropertyValue("--tier-full-gpu").trim() || "#5ca85c",
        comfortable: style.getPropertyValue("--tier-comfortable").trim() || "#5ca85c",
        tight_fit: style.getPropertyValue("--tier-tight-fit").trim() || "#d0a040",
        partial: style.getPropertyValue("--tier-partial").trim() || "#e07040",
        wont_fit: style.getPropertyValue("--tier-wont-fit").trim() || "#c44848",
      };
      const scatterData = both.map(sc => {
        const evalBenches = sc.eval ? Object.values(sc.eval) : [];
        const evalAvg = evalBenches.length ? evalBenches.reduce((a, b) => a + b.score, 0) / evalBenches.length : -1;
        const qualVal = sc.quality && sc.quality.pass_rate > 0
          ? sc.quality.pass_rate
          : evalAvg > 0 ? evalAvg : (sc.realworld ? sc.realworld.pass_rate : 0);
        return { label: sc.model.slice(0, 20), x: sc.speed.tokens_per_second, y: qualVal, size: 7, color: tierColors[sc.tier] || tierColors.wont_fit };
      });
      const drawS = () => drawScatterPlot(scatterCanvas, scatterData, { xLabel: "Tokens/sec", yLabel: "Pass Rate", height: 300 });
      drawS();
      observeResize(scatterCanvas, drawS);
    }
  }

  // Radar
  const radarCanvas = document.getElementById("dash-radar-canvas");
  if (radarCanvas) {
    const eligible = scorecards.filter(sc => {
      let dims = 0;
      if (sc.speed && sc.speed.tokens_per_second > 0) dims++;
      if (sc.quality && sc.quality.pass_rate > 0) dims++;
      if (sc.eval && Object.keys(sc.eval).length > 0) dims++;
      if (sc.sql && sc.sql.pass_rate > 0) dims++;
      if (sc.realworld && sc.realworld.pass_rate > 0) dims++;
      return dims >= 3;
    });
    if (eligible.length >= 2) {
      const palette = getChartPalette(4);
      const sel = eligible.slice(0, 4);
      const maxSpeed = Math.max(...scorecards.filter(s => s.speed).map(s => s.speed.tokens_per_second), 1);
      const datasets = sel.map((sc, i) => {
        const evalAvg = sc.eval ? Object.values(sc.eval).reduce((a, b) => a + b.score, 0) / Object.values(sc.eval).length : 0;
        return {
          label: sc.model.slice(0, 20),
          values: [
            sc.speed ? sc.speed.tokens_per_second / maxSpeed : 0,
            sc.quality ? sc.quality.pass_rate : 0,
            evalAvg,
            sc.sql ? sc.sql.pass_rate : 0,
            sc.realworld ? sc.realworld.pass_rate : 0,
          ],
          color: palette[i % palette.length],
        };
      });
      const radarData = { labels: ["Speed", "Quality", "Eval", "SQL", "Real-World"], datasets };
      const drawR = () => drawRadarChart(radarCanvas, radarData, { title: "", height: 300, maxValue: 1 });
      drawR();
      observeResize(radarCanvas, drawR);
    }
  }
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

  // Precompute max values for relative scoring
  const maxSpeed = Math.max(...scorecards.filter(s => s.speed).map(s => s.speed.tokens_per_second), 1);
  const maxTp = Math.max(...scorecards.filter(s => s.throughput).map(s => s.throughput.throughput_tps || s.throughput.tokens_per_second || 1), 1);

  // Delta baseline: 3rd-place overall score (or median if <3 models)
  const allScores = scorecards.map(s => s.overall_score).sort((a, b) => b - a);
  const deltaBaseline = allScores.length >= 3 ? allScores[2] : allScores[Math.floor(allScores.length / 2)] || 0;

  let rows = "";
  const catOrder = ["Cloud API", "Local (Large)", "Local (Medium)", "Local (Small)", "Local"];
  for (const cat of catOrder) {
    const cards = groups[cat];
    if (!cards) continue;
    rows += `<tr class="category-header"><td colspan="12">${escapeHtml(cat)}<span class="cat-count">${cards.length} model${cards.length !== 1 ? "s" : ""}</span></td></tr>\n`;
    const maxScore = Math.max(...cards.map(c => c.overall_score), 1);
    let rank = 0;
    for (const sc of cards) {
      rank++;
      const icon = getRuntimeIcon(sc.runtime);

      // Build metric pills with score classes
      const metric = (val, cls) => `<span class="lb-metric ${cls}">${val}</span>`;
      const spd = sc.speed ? metric(`${sc.speed.tokens_per_second} tok/s`, scoreClass(sc.speed.tokens_per_second / maxSpeed)) : metric("—", "na");
      const qual = sc.quality ? metric(`${(sc.quality.pass_rate * 100).toFixed(0)}%`, scoreClass(sc.quality.pass_rate)) : metric("—", "na");
      const evalBenches = sc.eval ? Object.values(sc.eval) : [];
      const evalAvg = evalBenches.length ? evalBenches.reduce((a, b) => a + b.score, 0) / evalBenches.length : -1;
      const evalPill = evalAvg >= 0 ? metric(`${(evalAvg * 100).toFixed(0)}%`, scoreClass(evalAvg)) : metric("—", "na");
      const sqlPill = sc.sql ? metric(`${sc.sql.total_pass}/${sc.sql.total_questions}`, scoreClass(sc.sql.pass_rate)) : metric("—", "na");
      const rwPill = sc.realworld ? metric(`${(sc.realworld.pass_rate * 100).toFixed(0)}%`, scoreClass(sc.realworld.pass_rate)) : metric("—", "na");
      const tpVal = sc.throughput ? (sc.throughput.throughput_tps || sc.throughput.tokens_per_second || 0) : 0;
      const tpPill = sc.throughput ? metric(`${tpVal.toFixed(0)} tok/s`, scoreClass(tpVal / maxTp)) : metric("—", "na");

      // Delta from 3rd-place baseline
      const delta = sc.overall_score - deltaBaseline;
      const deltaAbs = Math.abs(delta).toFixed(0);
      const deltaCls = delta > 0.5 ? "delta-pos" : delta < -0.5 ? "delta-neg" : "delta-zero";
      const deltaLabel = delta > 0.5 ? ("+" + deltaAbs) : delta < -0.5 ? ("\u2212" + deltaAbs) : "\u2014";

      // Rank & row styling
      const rankCls = rank === 1 ? "lb-rank-1" : rank === 2 ? "lb-rank-2" : rank === 3 ? "lb-rank-3" : "lb-rank-n";
      const rowCls = rank === 1 ? "lb-winner" : rank === 2 ? "lb-row-2" : rank === 3 ? "lb-row-3" : "lb-row-rest";
      const barPct = (sc.overall_score / maxScore * 100).toFixed(1);
      const barColor = sc.overall_score >= 70 ? "bar-high" : sc.overall_score >= 40 ? "bar-mid" : "bar-low";
      const barHtml = renderScoreBar(sc.realworld || null, barPct, barColor);

      const mutedCls = sc.muted ? " lb-muted" : "";
      const tagBadges = (sc.tags || []).map(t => `<span class="badge badge-tag">${escapeHtml(t)}</span>`).join("");

      rows += `<tr class="${rowCls}${mutedCls}" style="--row-i:${rank - 1}" data-model="${escapeHtml(sc.model)}" data-runtime="${escapeHtml(sc.runtime || "")}" data-category="${escapeHtml(cat)}" data-muted="${sc.muted ? "1" : "0"}">
        <td class="model-name"><span class="lb-rank ${rankCls}">#${rank}</span> ${icon}${escapeHtml(sc.model)}${(() => { const sz = extractModelSize(sc.model); return sz ? ` <span class="badge badge-sm">${escapeHtml(sz)}</span>` : ""; })()}${sc.is_example ? ' <span class="badge badge-example">Example</span>' : ""}${tagBadges}</td>
        <td><span class="lb-overall">${sc.overall_score.toFixed(0)}</span></td>
        <td class="lb-bar-cell">${barHtml}</td>
        <td class="${deltaCls}"><span class="lb-delta">${escapeHtml(deltaLabel)}</span></td>
        <td>${spd}</td>
        <td>${qual}</td>
        <td>${evalPill}</td>
        <td>${sqlPill}</td>
        <td>${rwPill}</td>
        <td>${tpPill}</td>
        <td class="text-muted">${escapeHtml(sc.runtime || "")}</td>
        <td class="lb-actions"><button class="btn-mute" data-model="${escapeHtml(sc.model)}" title="${sc.muted ? "Unmute" : "Mute"}" aria-label="${sc.muted ? "Unmute" : "Mute"} ${escapeHtml(sc.model)}">${sc.muted ? "\u25C9" : "\u25CE"}</button></td>
      </tr>\n`;
    }
  }

  container.innerHTML = `
    <div class="lb-toolbar">
      <h3>Model Leaderboard</h3>
      <div class="results-view-toggle" role="group" aria-label="Results view">
        <button class="rvt-btn${resultsView === "table" ? " rvt-active" : ""}" data-view="table" aria-pressed="${resultsView === "table"}">Table</button>
        <button class="rvt-btn${resultsView === "dashboard" ? " rvt-active" : ""}" data-view="dashboard" aria-pressed="${resultsView === "dashboard"}">Dashboard</button>
      </div>
    </div>
    <table id="results-leaderboard-table" class="${resultsView === "dashboard" ? "rvt-hidden" : ""}">
      <thead><tr>
        <th>Model</th><th class="sortable" data-col="1">Composite</th><th></th><th class="sortable" data-col="3">\u0394</th><th class="sortable" data-col="4">Speed</th>
        <th class="sortable" data-col="5">Quality</th><th class="sortable" data-col="6">Standard Evals</th><th class="sortable" data-col="7">SQL</th><th class="sortable" data-col="8">Real-World</th><th class="sortable" data-col="9">Throughput</th><th>Runtime</th><th></th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div id="results-dash-grid" class="results-dash-grid${resultsView === "table" ? " rvt-hidden" : ""}">
      <div class="dash-chart-box"><canvas id="dash-scatter-canvas"></canvas></div>
      <div class="dash-chart-box"><canvas id="dash-radar-canvas"></canvas></div>
      <div class="dash-export-row"><button id="dash-export-btn" class="btn-secondary">Export PNG</button></div>
    </div>`;

  // Highlight best values per column
  requestAnimationFrame(() => {
    const table = document.getElementById("results-leaderboard-table");
    if (!table) return;
    for (const colIdx of [1, 4, 5, 6, 7, 8, 9]) {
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

  // Sortable column headers (click + keyboard)
  const table = document.getElementById("results-leaderboard-table");
  if (table) {
    table.querySelectorAll("th.sortable").forEach(th => {
      th.setAttribute("tabindex", "0");
      th.setAttribute("aria-sort", "none");

      const doSort = () => {
        const col = parseInt(th.dataset.col, 10);
        const isAsc = th.classList.contains("sort-asc");
        table.querySelectorAll("th.sortable").forEach(h => {
          h.classList.remove("sort-asc", "sort-desc");
          h.setAttribute("aria-sort", "none");
        });
        th.classList.add(isAsc ? "sort-desc" : "sort-asc");
        th.setAttribute("aria-sort", isAsc ? "descending" : "ascending");
        const tbody = table.querySelector("tbody");
        const dataRows = [...tbody.querySelectorAll("tr:not(.category-header)")];
        dataRows.sort((a, b) => {
          const aText = (a.children[col]?.textContent || "").replace(/[^0-9.]/g, "");
          const bText = (b.children[col]?.textContent || "").replace(/[^0-9.]/g, "");
          const aVal = parseFloat(aText) || 0;
          const bVal = parseFloat(bText) || 0;
          return isAsc ? aVal - bVal : bVal - aVal;
        });
        tbody.querySelectorAll(".category-header").forEach(ch => ch.remove());
        for (const row of dataRows) tbody.appendChild(row);
      };

      th.addEventListener("click", doSort);
      th.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          doSort();
        }
      });
    });
  }

  // Mute button handler (delegated)
  container.addEventListener("click", async (e) => {
    const btn = e.target.closest(".btn-mute");
    if (!btn) return;
    const model = btn.dataset.model;
    if (!model) return;
    try {
      const result = await api.post(`/results/${encodeURIComponent(model)}/mute`, {});
      const sc = scorecards.find(s => s.model === model);
      if (sc) sc.muted = result.muted;
      const row = btn.closest("tr");
      if (row) {
        row.classList.toggle("lb-muted", result.muted);
        row.dataset.muted = result.muted ? "1" : "0";
      }
      btn.textContent = result.muted ? "\u25C9" : "\u25CE";
      btn.title = result.muted ? "Unmute" : "Mute";
      _updateMuteCount();
    } catch { /* silent */ }
  });

  // View toggle (Table / Dashboard)
  container.querySelectorAll(".rvt-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      resultsView = btn.dataset.view;
      localStorage.setItem("loca-llama-results-view", resultsView);
      container.querySelectorAll(".rvt-btn").forEach(b => {
        b.classList.toggle("rvt-active", b.dataset.view === resultsView);
        b.setAttribute("aria-pressed", b.dataset.view === resultsView);
      });
      const lbTable = document.getElementById("results-leaderboard-table");
      const dashGrid = document.getElementById("results-dash-grid");
      if (lbTable) lbTable.classList.toggle("rvt-hidden", resultsView === "dashboard");
      if (dashGrid) dashGrid.classList.toggle("rvt-hidden", resultsView === "table");
      if (resultsView === "dashboard") _renderDashCharts();
    });
  });

  // Wire export button
  const exportBtn = document.getElementById("dash-export-btn");
  if (exportBtn) {
    exportBtn.addEventListener("click", () => {
      const c = document.getElementById("dash-scatter-canvas");
      if (!c) return;
      const link = document.createElement("a");
      link.download = "loca-llama-dashboard.png";
      link.href = c.toDataURL("image/png");
      link.click();
    });
  }

  // Render dashboard charts if already in dashboard view
  if (resultsView === "dashboard") _renderDashCharts();

  // Expandable row click handler (delegated — ignore mute button clicks)
  container.addEventListener("click", (e) => {
    if (e.target.closest(".btn-mute")) return;
    const row = e.target.closest("tr[data-model]");
    if (!row) return;
    const model = row.dataset.model;
    const existing = row.nextElementSibling;
    if (existing && existing.classList.contains("lb-detail-row")) {
      existing.remove();
      row.classList.remove("lb-expanded");
      return;
    }
    // Collapse any other open detail row
    container.querySelectorAll(".lb-detail-row").forEach(r => {
      r.previousElementSibling?.classList.remove("lb-expanded");
      r.remove();
    });
    const sc = scorecards.find(s => s.model === model);
    if (!sc) return;
    row.classList.add("lb-expanded");
    const detailRow = document.createElement("tr");
    detailRow.className = "lb-detail-row";
    const td = document.createElement("td");
    td.colSpan = 12;
    td.appendChild(_buildDetailPanel(sc));
    detailRow.appendChild(td);
    row.after(detailRow);
  });

  // Mute visibility toggle
  _renderMuteToggle();
  _applyMuteFilter();
}

function _buildDetailPanel(sc) {
  const panel = document.createElement("div");
  panel.className = "lb-detail-panel";

  function addSection(title, items) {
    if (!items || items.length === 0) return;
    const section = document.createElement("div");
    section.className = "lb-detail-section";
    const h = document.createElement("div");
    h.className = "lb-detail-title";
    h.textContent = title;
    section.appendChild(h);
    const grid = document.createElement("div");
    grid.className = "lb-detail-grid";
    for (const [label, value, cls] of items) {
      const item = document.createElement("div");
      item.className = "lb-detail-item";
      const lbl = document.createElement("span");
      lbl.className = "lb-detail-label";
      lbl.textContent = label;
      const val = document.createElement("span");
      val.className = "lb-detail-value" + (cls ? " " + cls : "");
      val.textContent = value;
      item.appendChild(lbl);
      item.appendChild(val);
      grid.appendChild(item);
    }
    section.appendChild(grid);
    panel.appendChild(section);
  }

  // Speed details
  if (sc.speed) {
    const items = [
      ["tok/s", sc.speed.tokens_per_second.toFixed(1), ""],
      ["TTFT", sc.speed.ttft_ms > 0 ? sc.speed.ttft_ms.toFixed(0) + " ms" : "—", ""],
    ];
    const p = sc.speed.percentiles || {};
    if (p.p95) items.push(["P95", p.p95.toFixed(1) + " tok/s", ""]);
    if (p.p99) items.push(["P99", p.p99.toFixed(1) + " tok/s", ""]);
    addSection("Speed", items);
  }

  // Eval breakdown
  if (sc.eval && Object.keys(sc.eval).length > 0) {
    const items = Object.entries(sc.eval).map(([k, v]) => [
      k, (v.score * 100).toFixed(0) + "%" + (v.correct ? ` (${v.correct}/${v.total})` : ""),
      scoreClass(v.score),
    ]);
    addSection("Evaluations", items);
  }

  // SQL by difficulty
  if (sc.sql && sc.sql.by_difficulty && Object.keys(sc.sql.by_difficulty).length > 0) {
    const items = Object.entries(sc.sql.by_difficulty).map(([diff, data]) => {
      const rate = data.total ? data.pass / data.total : 0;
      return [diff, `${data.pass}/${data.total}`, scoreClass(rate)];
    });
    items.unshift(["Total", `${sc.sql.total_pass}/${sc.sql.total_questions}`, scoreClass(sc.sql.pass_rate)]);
    addSection("SQL", items);
  }

  // Quality / Realworld / Throughput summary
  const extras = [];
  if (sc.quality) extras.push(["Quality", (sc.quality.pass_rate * 100).toFixed(0) + "%", scoreClass(sc.quality.pass_rate)]);
  if (sc.realworld) extras.push(["Real-World", (sc.realworld.pass_rate * 100).toFixed(0) + "%", scoreClass(sc.realworld.pass_rate)]);
  if (sc.throughput) {
    const tp = sc.throughput.throughput_tps || sc.throughput.tokens_per_second || 0;
    extras.push(["Throughput", tp.toFixed(0) + " tok/s", ""]);
  }
  if (extras.length) addSection("Summary", extras);

  // Per-category real-world radar (model fingerprint)
  if (sc.realworld && sc.realworld.by_category && Object.keys(sc.realworld.by_category).length >= 3) {
    const catSection = document.createElement("div");
    catSection.className = "lb-detail-section";
    const catTitle = document.createElement("div");
    catTitle.className = "lb-detail-title";
    catTitle.textContent = "Real-World by Category";
    catSection.appendChild(catTitle);

    const chartWrap = document.createElement("div");
    chartWrap.className = "lb-detail-radar-wrap";
    const canvas = document.createElement("canvas");
    canvas.className = "lb-detail-radar-canvas";
    chartWrap.appendChild(canvas);
    catSection.appendChild(chartWrap);
    panel.appendChild(catSection);

    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    requestAnimationFrame(() => {
      const cats = Object.entries(sc.realworld.by_category)
        .filter(([k]) => k !== "contamination")
        .sort((a, b) => b[1] - a[1]);
      const labels = cats.map(([k]) => k.replace("_", " "));
      const values = cats.map(([, v]) => v);
      const palette = getChartPalette(1);
      drawRadarChart(canvas, {
        labels,
        datasets: [{ label: sc.model.slice(0, 20), values, color: palette[0] }],
      }, { height: 220, maxValue: 1, animate: !prefersReduced });
    });
  }

  return panel;
}

let _showMuted = false;

function _renderMuteToggle() {
  const pills = document.getElementById("results-runtime-pills");
  if (!pills) return;
  let existing = document.getElementById("mute-toggle-pill");
  if (existing) existing.remove();
  const mutedCount = scorecards.filter(s => s.muted).length;
  if (mutedCount === 0) return;
  const pill = document.createElement("button");
  pill.id = "mute-toggle-pill";
  pill.className = "pill" + (_showMuted ? " active" : "");
  pill.textContent = `Show muted (${mutedCount})`;
  pill.addEventListener("click", () => {
    _showMuted = !_showMuted;
    pill.classList.toggle("active", _showMuted);
    _applyMuteFilter();
  });
  pills.appendChild(pill);
}

function _updateMuteCount() {
  const pill = document.getElementById("mute-toggle-pill");
  const mutedCount = scorecards.filter(s => s.muted).length;
  if (mutedCount === 0 && pill) { pill.remove(); return; }
  if (mutedCount > 0 && !pill) { _renderMuteToggle(); return; }
  if (pill) pill.textContent = `Show muted (${mutedCount})`;
}

function _applyMuteFilter() {
  document.querySelectorAll("#results-leaderboard-table tbody tr[data-muted]").forEach(tr => {
    if (tr.dataset.muted === "1" && !_showMuted) {
      tr.style.display = "none";
    } else {
      tr.style.display = "";
    }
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
    const spdData = speedCards
      .sort((a, b) => b.speed.tokens_per_second - a.speed.tokens_per_second)
      .map(sc => ({ label: sc.model.slice(0, 20), value: sc.speed.tokens_per_second }));
    const spdCanvas = document.getElementById("results-speed-bar");
    if (spdCanvas) {
      const drawSpd = () => drawBarChart(spdCanvas, spdData, { title: "", unit: "", height: 220 });
      drawSpd();
      observeResize(spdCanvas, drawSpd);
    }

    const ttftData = speedCards.filter(sc => sc.speed.ttft_ms > 0)
      .sort((a, b) => a.speed.ttft_ms - b.speed.ttft_ms)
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
  const both = scorecards.filter(sc => {
    if (!sc.speed || sc.speed.tokens_per_second <= 0) return false;
    const evalBenches = sc.eval ? Object.values(sc.eval) : [];
    const evalAvg = evalBenches.length ? evalBenches.reduce((a, b) => a + b.score, 0) / evalBenches.length : -1;
    return (sc.quality && sc.quality.pass_rate > 0) || evalAvg > 0 || (sc.realworld && sc.realworld.pass_rate > 0);
  });
  if (both.length < 2) { container.innerHTML = ""; return; }

  container.innerHTML = `
    <h3>Speed vs Quality</h3>
    <div class="chart-box"><canvas id="results-scatter-canvas"></canvas></div>`;

  requestAnimationFrame(() => {
    const canvas = document.getElementById("results-scatter-canvas");
    if (canvas) {
      const style = getComputedStyle(document.documentElement);
      const tierColors = {
        full_gpu: style.getPropertyValue("--tier-full-gpu").trim() || "#5ca85c",
        comfortable: style.getPropertyValue("--tier-comfortable").trim() || "#5ca85c",
        tight_fit: style.getPropertyValue("--tier-tight-fit").trim() || "#d0a040",
        partial: style.getPropertyValue("--tier-partial").trim() || "#e07040",
        wont_fit: style.getPropertyValue("--tier-wont-fit").trim() || "#c44848",
      };
      const scatterData = both.map(sc => {
        const evalBenches = sc.eval ? Object.values(sc.eval) : [];
        const evalAvg = evalBenches.length ? evalBenches.reduce((a, b) => a + b.score, 0) / evalBenches.length : -1;
        const qualVal = sc.quality && sc.quality.pass_rate > 0
          ? sc.quality.pass_rate
          : evalAvg > 0
            ? evalAvg
            : (sc.realworld ? sc.realworld.pass_rate : 0);
        return {
          label: sc.model.slice(0, 20),
          x: sc.speed.tokens_per_second,
          y: qualVal,
          size: 8,
          color: tierColors[sc.tier] || tierColors.wont_fit,
        };
      });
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
  // All models with >=3 benchmark dimensions are eligible
  const eligible = scorecards.filter(sc => {
    let dims = 0;
    if (sc.speed && sc.speed.tokens_per_second > 0) dims++;
    if (sc.quality && sc.quality.pass_rate > 0) dims++;
    if (sc.eval && Object.keys(sc.eval).length > 0) dims++;
    if (sc.sql && sc.sql.pass_rate > 0) dims++;
    if (sc.realworld && sc.realworld.pass_rate > 0) dims++;
    return dims >= 3;
  });

  if (eligible.length < 2) { container.textContent = ""; return; }

  // Restore selection from sessionStorage or default to top 4
  const stored = sessionStorage.getItem("radar-selected");
  let selected = stored ? JSON.parse(stored) : eligible.slice(0, 4).map(s => s.model);
  // Ensure selected models still exist
  selected = selected.filter(m => eligible.some(s => s.model === m));
  if (selected.length === 0) selected = eligible.slice(0, 4).map(s => s.model);

  container.textContent = "";

  const heading = document.createElement("h3");
  heading.textContent = "Model Comparison";
  container.appendChild(heading);

  const desc = document.createElement("p");
  desc.className = "text-muted text-sm mb-2";
  desc.textContent = "Select up to 4 models to compare (click to toggle):";
  container.appendChild(desc);

  // Model selector pills
  const palette = getChartPalette(8);
  const pillRow = document.createElement("div");
  pillRow.className = "filter-pills mb-3 radar-pills";

  for (let i = 0; i < eligible.length; i++) {
    const sc = eligible[i];
    const pill = document.createElement("button");
    pill.className = "pill radar-model-pill";
    pill.textContent = sc.model.slice(0, 22);
    pill.dataset.model = sc.model;
    const isActive = selected.includes(sc.model);
    if (isActive) {
      const colorIdx = selected.indexOf(sc.model);
      pill.classList.add("active");
      pill.style.borderColor = palette[colorIdx % palette.length];
      pill.style.color = palette[colorIdx % palette.length];
    }
    pill.addEventListener("click", () => {
      const idx = selected.indexOf(sc.model);
      if (idx >= 0) {
        selected.splice(idx, 1);
      } else if (selected.length < 4) {
        selected.push(sc.model);
      }
      sessionStorage.setItem("radar-selected", JSON.stringify(selected));
      // Re-style pills
      pillRow.querySelectorAll(".radar-model-pill").forEach(p => {
        const si = selected.indexOf(p.dataset.model);
        p.classList.toggle("active", si >= 0);
        p.style.borderColor = si >= 0 ? palette[si % palette.length] : "";
        p.style.color = si >= 0 ? palette[si % palette.length] : "";
      });
      drawRadar();
    });
    pillRow.appendChild(pill);
  }
  container.appendChild(pillRow);

  const chartBox = document.createElement("div");
  chartBox.className = "chart-box";
  const canvas = document.createElement("canvas");
  canvas.id = "results-radar-canvas";
  chartBox.appendChild(canvas);
  container.appendChild(chartBox);

  const maxSpeed = Math.max(...scorecards.filter(s => s.speed).map(s => s.speed.tokens_per_second), 1);

  function drawRadar() {
    const sel = eligible.filter(sc => selected.includes(sc.model));
    if (sel.length < 1) return;
    const datasets = sel.map((sc, i) => {
      const evalAvg = sc.eval ? Object.values(sc.eval).reduce((a, b) => a + b.score, 0) / Object.values(sc.eval).length : 0;
      return {
        label: sc.model.slice(0, 20),
        values: [
          sc.speed ? sc.speed.tokens_per_second / maxSpeed : 0,
          sc.quality ? sc.quality.pass_rate : 0,
          evalAvg,
          sc.sql ? sc.sql.pass_rate : 0,
          sc.realworld ? sc.realworld.pass_rate : 0,
        ],
        color: palette[selected.indexOf(sc.model) % palette.length],
      };
    });
    const radarData = { labels: ["Speed", "Quality", "Eval", "SQL", "Real-World"], datasets };
    drawRadarChart(canvas, radarData, { title: "", height: 380, maxValue: 1 });
  }

  requestAnimationFrame(() => {
    drawRadar();
    observeResize(canvas, drawRadar);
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
      let label;
      if (runnable === 1.0) { cls = "cell-pass"; tip = "pass (runnable)"; label = "\u2713"; }
      else if (contains >= 0.8) { cls = "cell-pass"; tip = `pass (${(contains * 100).toFixed(0)}%)`; label = "\u2713"; }
      else if (contains >= 0.5) { cls = "cell-partial"; tip = `partial (${(contains * 100).toFixed(0)}%)`; label = "\u00b7"; }
      else { cls = "cell-fail"; tip = "fail"; label = "\u2717"; }
      if (t.tps > 0) tip += ` | ${t.tps.toFixed(1)} tok/s`;
      cells += `<td class="${cls}" title="${escapeHtml(sc.model + ': ' + name + ' — ' + tip)}">${label}</td>`;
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
      const statusLabel = status === "pass" ? "\u2713" : status === "fail" ? "\u2717" : "!";
      cells += `<td class="cell-${status}" title="${escapeHtml(sc.model + ' — ' + tip)}">${statusLabel}</td>`;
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

  container.textContent = "";

  const heading = document.createElement("h3");
  heading.textContent = "Model Details";
  container.appendChild(heading);

  const grid = document.createElement("div");
  grid.className = "md-grid";
  container.appendChild(grid);

  for (const sc of scorecards) {
    const card = document.createElement("div");
    card.className = "md-card";
    card.dataset.model = sc.model;
    card.dataset.runtime = sc.runtime || "";

    // Header
    const header = document.createElement("div");
    header.className = "md-header";

    const badge = document.createElement("div");
    badge.className = `md-score-badge ${scoreClass(sc.overall_score / 100)}`;
    badge.textContent = sc.overall_score.toFixed(0);
    header.appendChild(badge);

    const info = document.createElement("div");
    info.className = "md-info";
    const nameEl = document.createElement("div");
    nameEl.className = "md-name";
    nameEl.textContent = sc.model;
    const metaEl = document.createElement("div");
    metaEl.className = "md-meta text-muted text-sm";
    const parts = [];
    if (sc.runtime) parts.push(sc.runtime);
    if (sc.hardware) parts.push(sc.hardware);
    metaEl.textContent = parts.join(" · ");
    info.appendChild(nameEl);
    info.appendChild(metaEl);
    header.appendChild(info);
    card.appendChild(header);

    // Tiles
    const tiles = document.createElement("div");
    tiles.className = "md-tiles";

    function makeTile(label, value, ratio) {
      const tile = document.createElement("div");
      tile.className = "md-tile";
      const lbl = document.createElement("div");
      lbl.className = "md-tile-label text-muted text-sm";
      lbl.textContent = label;
      const val = document.createElement("div");
      val.className = "md-tile-value";
      val.textContent = value;
      tile.appendChild(lbl);
      tile.appendChild(val);
      if (ratio !== undefined && ratio >= 0) {
        const track = document.createElement("div");
        track.className = "md-tile-bar-track";
        const fill = document.createElement("div");
        fill.className = `md-tile-bar-fill ${scoreClass(ratio)}`;
        fill.style.width = `${Math.min(ratio * 100, 100).toFixed(1)}%`;
        track.appendChild(fill);
        tile.appendChild(track);
      }
      return tile;
    }

    if (sc.speed) {
      tiles.appendChild(makeTile("Speed", `${sc.speed.tokens_per_second} t/s`, sc.speed.tokens_per_second / Math.max(...scorecards.filter(s => s.speed).map(s => s.speed.tokens_per_second), 1)));
      if (sc.speed.ttft_ms > 0) tiles.appendChild(makeTile("TTFT", `${sc.speed.ttft_ms.toFixed(0)} ms`, undefined));
    }
    if (sc.quality) {
      tiles.appendChild(makeTile("Quality", `${(sc.quality.pass_rate * 100).toFixed(0)}%`, sc.quality.pass_rate));
    }
    if (sc.sql) {
      tiles.appendChild(makeTile("SQL", `${sc.sql.total_pass}/${sc.sql.total_questions}`, sc.sql.pass_rate));
    }
    if (sc.realworld) {
      tiles.appendChild(makeTile("Realworld", `${(sc.realworld.pass_rate * 100).toFixed(0)}%`, sc.realworld.pass_rate));
    }
    if (sc.throughput) {
      const tpVal = sc.throughput.throughput_tps || sc.throughput.tokens_per_second || 0;
      tiles.appendChild(makeTile("Throughput", `${tpVal.toFixed(0)} t/s`, undefined));
    }

    card.appendChild(tiles);

    // Optional eval breakdown
    if (sc.eval && Object.keys(sc.eval).length > 0) {
      const details = document.createElement("details");
      details.className = "md-eval-details";
      const summary = document.createElement("summary");
      summary.className = "text-sm text-muted";
      summary.textContent = "Eval breakdown";
      details.appendChild(summary);
      const evalList = document.createElement("div");
      evalList.className = "md-eval-list text-sm";
      for (const [k, v] of Object.entries(sc.eval)) {
        const row = document.createElement("div");
        row.className = "md-eval-row";
        const kEl = document.createElement("span");
        kEl.textContent = k;
        const vEl = document.createElement("span");
        vEl.className = scoreClass(v.score);
        vEl.textContent = `${(v.score * 100).toFixed(0)}%`;
        row.appendChild(kEl);
        row.appendChild(vEl);
        evalList.appendChild(row);
      }
      details.appendChild(evalList);
      card.appendChild(details);
    }

    grid.appendChild(card);
  }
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

// ── Category Fingerprints ───────────────────────────────────────────

async function renderCategoryFingerprints() {
  const container = document.getElementById("results-fingerprints");
  if (!container) return;
  try {
    const data = await api.get("/results/analytics/fingerprints");
    const fps = data.fingerprints || [];
    if (fps.length < 2) { container.textContent = ""; return; }
    const top = fps.slice(0, 6);
    const categories = ["speed", "quality", "eval", "sql", "realworld"];
    const palette = getChartPalette(6);
    container.textContent = "";
    const heading = document.createElement("h3");
    heading.textContent = "Category Fingerprints";
    container.appendChild(heading);
    const chartBox = document.createElement("div");
    chartBox.className = "chart-box";
    const canvas = document.createElement("canvas");
    chartBox.appendChild(canvas);
    container.appendChild(chartBox);
    requestAnimationFrame(() => {
      const datasets = top.map((fp, i) => ({
        label: fp.model.slice(0, 18),
        values: categories.map(c => Math.min(fp.fingerprint[c] || 0, 1.0)),
        color: palette[i % palette.length],
      }));
      const chartData = { labels: categories.map(c => c.charAt(0).toUpperCase() + c.slice(1)), datasets };
      const draw = () => drawGroupedBarChart(canvas, chartData, { title: "", unit: "", height: 240, maxValue: 1.05 });
      draw();
      observeResize(canvas, draw);
    });
    // History section
    const histContainer = document.getElementById("results-history");
    if (histContainer) {
      histContainer.textContent = "";
      const hHeading = document.createElement("h3");
      hHeading.textContent = "Model History";
      histContainer.appendChild(hHeading);
      const hDesc = document.createElement("p");
      hDesc.className = "text-muted text-sm";
      hDesc.textContent = "Click a model to view its benchmark history over time.";
      histContainer.appendChild(hDesc);
      const pillRow = document.createElement("div");
      pillRow.className = "filter-pills mt-2";
      for (const fp of top) {
        const pill = document.createElement("button");
        pill.className = "pill";
        pill.textContent = fp.model.slice(0, 20);
        pill.addEventListener("click", () => loadModelHistory(fp.model, histContainer));
        pillRow.appendChild(pill);
      }
      histContainer.appendChild(pillRow);
    }
  } catch { container.textContent = ""; }
}

async function loadModelHistory(modelName, container) {
  const existing = container.querySelector(".history-chart-box");
  if (existing) existing.remove();
  try {
    const data = await api.get(`/results/analytics/history/${encodeURIComponent(modelName)}`);
    const history = data.history || {};
    const types = Object.keys(history);
    if (types.length === 0) return;
    const box = document.createElement("div");
    box.className = "history-chart-box mt-3";
    const title = document.createElement("h4");
    title.textContent = modelName;
    box.appendChild(title);
    for (const type of types) {
      const entries = history[type];
      if (!entries || entries.length < 2) continue;
      const chartWrap = document.createElement("div");
      chartWrap.className = "chart-box mt-2";
      const canvas = document.createElement("canvas");
      chartWrap.appendChild(canvas);
      box.appendChild(chartWrap);
      const chartData = entries.map(e => ({ label: e.date, value: e.value }));
      const unit = entries[0]?.label || "";
      requestAnimationFrame(() => {
        const draw = () => drawLineChart(canvas, chartData, {
          title: `${type} (${unit})`, unit: "", height: 160,
          color: type === "speed" ? getChartPalette(3)[0] : type === "quality" ? getChartPalette(3)[1] : getChartPalette(3)[2],
        });
        draw();
        observeResize(canvas, draw);
      });
    }
    container.appendChild(box);
  } catch { /* silent */ }
}

// ── Export ──────────────────────────────────────────────────────────

async function handleExport(format) {
  try {
    if (format === "html") {
      const resp = await api.post("/export/html", {});
      if (resp.html) {
        const blob = new Blob([resp.html], { type: "text/html" });
        const url = URL.createObjectURL(blob);
        window.open(url, "_blank");
        setTimeout(() => URL.revokeObjectURL(url), 30000);
      }
    } else if (format === "json") {
      const resp = await api.post("/export/json", {});
      const blob = new Blob([JSON.stringify(resp, null, 2)], { type: "application/json" });
      downloadBlob(blob, "loca-llama-results.json");
    } else if (format === "csv") {
      const resp = await api.post("/export/csv", {});
      if (resp.csv) {
        const blob = new Blob([resp.csv], { type: "text/csv" });
        downloadBlob(blob, "loca-llama-results.csv");
      }
    } else if (format === "realworld") {
      const resp = await api.post("/export/realworld", {});
      if (resp.html) {
        const blob = new Blob([resp.html], { type: "text/html" });
        const url = URL.createObjectURL(blob);
        window.open(url, "_blank");
        setTimeout(() => URL.revokeObjectURL(url), 30000);
      }
    }
  } catch (err) { console.error("Export failed:", err); }
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ── Helpers ──────────────────────────────────────────────────────────

function scoreClass(ratio) {
  if (ratio >= 0.8) return "score-high";
  if (ratio >= 0.5) return "score-mid";
  return "score-low";
}

function heatCellClass(ratio) {
  if (ratio >= 0.9) return "cell-pass";
  if (ratio >= 0.7) return "cell-good";
  if (ratio >= 0.5) return "cell-partial";
  return "cell-fail";
}

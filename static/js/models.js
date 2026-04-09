import { api } from "./api.js";
import { escapeHtml } from "./utils.js";

let allFamilies = [];
let benchmarkedLoaded = false;

async function loadModels(family) {
  const container = document.getElementById("models-table");
  container.innerHTML = '<p class="loading">Loading models…</p>';

  try {
    const query = family ? `?family=${encodeURIComponent(family)}` : "";
    const data = await api.get(`/models${query}`);

    const familySelect = document.getElementById("family-select");
    if (allFamilies.length === 0 && data.families.length > 0) {
      allFamilies = data.families;
      familySelect.innerHTML = '<option value="">All Families</option>';
      allFamilies.forEach((f) => {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        familySelect.appendChild(opt);
      });
    }

    if (data.count === 0) {
      container.innerHTML = '<p class="placeholder">No models found.</p>';
      return;
    }

    const rows = data.models
      .map(
        (m) => `<tr class="clickable-row" data-model="${escapeHtml(m.name)}" role="button" tabindex="0" aria-expanded="false">
        <td>${escapeHtml(m.name)}</td>
        <td>${escapeHtml(m.family)}</td>
        <td class="num">${m.params_billion}B</td>
        <td class="num">${(m.default_context_length / 1024).toFixed(0)}K</td>
        <td class="num">${(m.max_context_length / 1024).toFixed(0)}K</td>
        <td class="num">${m.num_layers}</td>
        <td>${escapeHtml(m.license)}</td>
      </tr>`
      )
      .join("");

    container.innerHTML = `
      <p class="text-muted text-sm mb-2">
        ${data.count} models${family ? ` in ${escapeHtml(family)}` : ""} — click a row for details
      </p>
      <table>
        <thead><tr>
          <th>Model</th><th>Family</th><th>Params</th>
          <th>Default Ctx</th><th>Max Ctx</th><th>Layers</th><th>License</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;

    container.querySelectorAll("tr.clickable-row").forEach((tr) => {
      const handler = () => showModelDetail(tr.dataset.model);
      tr.addEventListener("click", handler);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); handler(); }
      });
    });
  } catch (err) {
    container.innerHTML = `<p class="error-message">Failed to load models: ${escapeHtml(err.message)}</p>`;
  }
}

async function showModelDetail(modelName) {
  const detail = document.getElementById("model-detail");
  detail.classList.remove("hidden");
  detail.innerHTML = '<p class="loading">Loading details…</p>';

  document.querySelectorAll("#models-table tr.clickable-row").forEach((tr) => {
    tr.classList.toggle("active-row", tr.dataset.model === modelName);
    tr.setAttribute("aria-expanded", tr.dataset.model === modelName ? "true" : "false");
  });
  try {
    const m = await api.get(`/models/${encodeURIComponent(modelName)}`);
    detail.innerHTML = `
      <h3>${escapeHtml(m.name)}</h3>
      <div class="detail-grid">
        <div class="detail-item"><span class="label">Family</span><span class="value">${escapeHtml(m.family)}</span></div>
        <div class="detail-item"><span class="label">Parameters</span><span class="value">${m.params_billion}B</span></div>
        <div class="detail-item"><span class="label">Default Context</span><span class="value">${(m.default_context_length / 1024).toFixed(0)}K</span></div>
        <div class="detail-item"><span class="label">Max Context</span><span class="value">${(m.max_context_length / 1024).toFixed(0)}K</span></div>
        <div class="detail-item"><span class="label">Layers</span><span class="value">${m.num_layers}</span></div>
        <div class="detail-item"><span class="label">KV Heads</span><span class="value">${m.num_kv_heads}</span></div>
        <div class="detail-item"><span class="label">Head Dim</span><span class="value">${m.head_dim}</span></div>
        <div class="detail-item"><span class="label">License</span><span class="value">${escapeHtml(m.license)}</span></div>
      </div>`;
  } catch (err) {
    detail.innerHTML = `<p class="error-message">Failed to load model details: ${escapeHtml(err.message)}</p>`;
  }
}

// ── Benchmarked & Tested inner tab ──────────────────────────────────────

async function loadBenchmarkedModels() {
  const container = document.getElementById("benchmarked-table");
  container.innerHTML = '<p class="loading">Loading benchmarked models…</p>';

  try {
    const data = await api.get("/results/models");

    if (!data.models || data.models.length === 0) {
      container.innerHTML = '<p class="placeholder">No benchmarked models found. Run benchmarks first.</p>';
      return;
    }

    const TYPE_LABELS = {
      speed: "Speed",
      quality: "Quality",
      eval: "Eval",
      sql: "SQL",
      throughput: "Throughput",
      realworld: "Realworld",
      "omlx-perf": "oMLX Perf",
      "omlx-eval": "oMLX Eval",
    };

    const rows = data.models
      .map((m) => {
        const typeBadges = m.types
          .map((t) => `<span class="badge badge-sm">${escapeHtml(TYPE_LABELS[t] || t)}</span>`)
          .join(" ");
        return `<tr class="clickable-row" data-bmodel="${escapeHtml(m.model)}" role="button" tabindex="0">
          <td>${escapeHtml(m.model)}</td>
          <td>${escapeHtml(m.runtime)}</td>
          <td>${escapeHtml(m.category)}</td>
          <td class="num">${m.run_count}</td>
          <td>${typeBadges}</td>
          <td class="text-muted">${escapeHtml(m.latest_date)}</td>
        </tr>`;
      })
      .join("");

    container.innerHTML = `
      <p class="text-muted text-sm mb-2">
        ${data.models.length} benchmarked models — click a row for scorecard
      </p>
      <table>
        <thead><tr>
          <th>Model</th><th>Runtime</th><th>Category</th>
          <th>Runs</th><th>Benchmark Types</th><th>Last Tested</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table>`;

    container.querySelectorAll("tr.clickable-row").forEach((tr) => {
      const handler = () => showBenchmarkedDetail(tr.dataset.bmodel);
      tr.addEventListener("click", handler);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); handler(); }
      });
    });

    benchmarkedLoaded = true;
  } catch (err) {
    container.innerHTML = `<p class="error-message">Failed to load benchmarked models: ${escapeHtml(err.message)}</p>`;
  }
}

async function showBenchmarkedDetail(modelName) {
  const detail = document.getElementById("benchmarked-detail");
  detail.classList.remove("hidden");
  detail.innerHTML = '<p class="loading">Loading scorecard…</p>';

  document.querySelectorAll("#benchmarked-table tr.clickable-row").forEach((tr) => {
    tr.classList.toggle("active-row", tr.dataset.bmodel === modelName);
  });

  try {
    const data = await api.get(`/results/scorecards?model=${encodeURIComponent(modelName)}`);
    const sc = data.scorecards?.[0];

    if (!sc) {
      detail.innerHTML = '<p class="placeholder">No scorecard data found.</p>';
      return;
    }

    let html = `<h3>${escapeHtml(sc.model)}</h3>
      <div class="detail-grid">
        <div class="detail-item"><span class="label">Runtime</span><span class="value">${escapeHtml(sc.runtime)}</span></div>
        <div class="detail-item"><span class="label">Hardware</span><span class="value">${escapeHtml(sc.hardware)}</span></div>
        <div class="detail-item"><span class="label">Overall Score</span><span class="value">${sc.overall_score}</span></div>
        <div class="detail-item"><span class="label">Category</span><span class="value">${escapeHtml(sc.category)}</span></div>`;

    if (sc.speed) {
      html += `
        <div class="detail-item"><span class="label">Speed</span><span class="value">${sc.speed.tokens_per_second} tok/s</span></div>
        <div class="detail-item"><span class="label">TTFT</span><span class="value">${sc.speed.ttft_ms} ms</span></div>`;
    }
    if (sc.quality) {
      html += `<div class="detail-item"><span class="label">Quality Pass Rate</span><span class="value">${(sc.quality.pass_rate * 100).toFixed(1)}%</span></div>`;
    }
    if (sc.sql) {
      html += `<div class="detail-item"><span class="label">SQL Pass Rate</span><span class="value">${(sc.sql.pass_rate * 100).toFixed(1)}%</span></div>`;
    }
    if (sc.realworld) {
      html += `<div class="detail-item"><span class="label">Realworld Pass Rate</span><span class="value">${(sc.realworld.pass_rate * 100).toFixed(1)}%</span></div>`;
    }
    if (sc.eval) {
      const evalEntries = Object.entries(sc.eval);
      for (const [name, ev] of evalEntries) {
        html += `<div class="detail-item"><span class="label">${escapeHtml(name)}</span><span class="value">${(ev.score * 100).toFixed(1)}%</span></div>`;
      }
    }

    html += `</div>`;
    detail.innerHTML = html;
  } catch (err) {
    detail.innerHTML = `<p class="error-message">Failed to load scorecard: ${escapeHtml(err.message)}</p>`;
  }
}

// ── Inner tab switching ─────────────────────────────────────────────────

function switchModelsView(view) {
  const allView = document.getElementById("models-view-all");
  const benchView = document.getElementById("models-view-benchmarked");

  if (view === "benchmarked") {
    allView.classList.add("hidden");
    benchView.classList.remove("hidden");
    if (!benchmarkedLoaded) loadBenchmarkedModels();
  } else {
    allView.classList.remove("hidden");
    benchView.classList.add("hidden");
  }
}

export function initModels() {
  loadModels();

  document.getElementById("family-select").addEventListener("change", (e) => {
    loadModels(e.target.value || undefined);
  });

  // Inner tab pills
  document.querySelectorAll("#models-inner-tabs .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("#models-inner-tabs .pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      switchModelsView(pill.dataset.modelsView);
    });
  });

  // Refresh from HuggingFace
  const refreshBtn = document.getElementById("refresh-hf-btn");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", refreshFromHuggingFace);
  }
}

async function refreshFromHuggingFace() {
  const btn = document.getElementById("refresh-hf-btn");
  const feedback = document.getElementById("refresh-hf-feedback");
  if (!btn) return;

  btn.disabled = true;
  btn.textContent = "Refreshing...";
  if (feedback) feedback.textContent = "";

  try {
    const data = await api.post("/models/refresh");
    const count = data.added || 0;
    if (feedback) {
      feedback.textContent = count > 0
        ? `Added ${count} new model${count !== 1 ? "s" : ""}`
        : "Already up to date";
      feedback.className = "detect-feedback success";
    }
    if (count > 0) loadModels("");
  } catch (err) {
    if (feedback) {
      feedback.textContent = err.message;
      feedback.className = "detect-feedback error";
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Refresh from HuggingFace";
  }
}

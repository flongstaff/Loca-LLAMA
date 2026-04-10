export function escapeHtml(str) {
  const el = document.createElement("span");
  el.textContent = str;
  return el.innerHTML;
}

export function tierToCssClass(tier) {
  const map = {
    full_gpu: "full-gpu",
    comfortable: "comfortable",
    tight_fit: "tight-fit",
    partial: "partial-offload",
    wont_fit: "wont-fit",
  };
  return map[tier] || "wont-fit";
}

export function formatSizeGb(gb) {
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${(gb * 1024).toFixed(0)} MB`;
}

/**
 * Call GET /api/hardware/detect and auto-select the matching dropdown option.
 * @param {HTMLSelectElement} hwSelect - the hardware dropdown
 * @param {HTMLButtonElement} btn - the "Detect My Mac" button
 * @param {HTMLElement} feedbackEl - inline span for status messages
 */
export async function detectHardware(hwSelect, btn, feedbackEl) {
  btn.disabled = true;
  btn.textContent = "Detecting…";
  btn.setAttribute("aria-busy", "true");
  feedbackEl.textContent = "";

  try {
    const resp = await fetch("/api/hardware/detect");
    const data = await resp.json();

    if (data.detected && data.name) {
      // Find and select the matching option
      const options = Array.from(hwSelect.options);
      const match = options.find((o) => o.value === data.name);
      if (match) {
        hwSelect.value = data.name;
        hwSelect.dispatchEvent(new Event("change"));
      }
      feedbackEl.textContent = `Detected: ${data.name}`;
      feedbackEl.className = "detect-feedback detect-success";
      setTimeout(() => { feedbackEl.textContent = ""; }, 3000);
    } else {
      feedbackEl.textContent = "Detection unavailable — select manually";
      feedbackEl.className = "detect-feedback detect-muted";
      setTimeout(() => { feedbackEl.textContent = ""; }, 5000);
    }
  } catch {
    feedbackEl.textContent = "Detection unavailable — select manually";
    feedbackEl.className = "detect-feedback detect-muted";
    setTimeout(() => { feedbackEl.textContent = ""; }, 5000);
  }

  btn.disabled = false;
  btn.textContent = "Detect My Mac";
  btn.removeAttribute("aria-busy");
}

/**
 * Render a cupel-style score distribution tick bar.
 * Falls back to a flat percentage bar when rw data is absent.
 *
 * @param {object|null} rw - sc.realworld (pass_rate, score_dist) or null
 * @param {number} pct - fallback bar percentage (0-100)
 * @param {string} barColorClass - fallback bar color class
 * @returns {string} HTML string
 */
export function renderScoreBar(rw, pct, barColorClass) {
  if (rw && rw.score_dist && rw.total_tasks > 0) {
    const { s3 = 0, s2 = 0, s1 = 0, s0 = 0 } = rw.score_dist;
    const ticks =
      "".padStart(0) +
      Array(s3).fill('<span class="sdb-tick sdb-s3"></span>').join("") +
      Array(s2).fill('<span class="sdb-tick sdb-s2"></span>').join("") +
      Array(s1).fill('<span class="sdb-tick sdb-s1"></span>').join("") +
      Array(s0).fill('<span class="sdb-tick sdb-s0"></span>').join("");
    return `<div class="score-dist-bar" title="s3:${s3} s2:${s2} s1:${s1} s0:${s0}">${ticks}</div>`;
  }
  return `<div class="lb-bar-track"><div class="lb-bar-fill ${barColorClass}" style="width:${pct}%"></div></div>`;
}

export function formatDownloads(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

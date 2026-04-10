import { initTheme } from "./theme.js";
import { initTabs } from "./tabs.js";
import { initMyMac, loadMyMac } from "./mymac.js";
import { initWhatCanRun } from "./whatcanrun.js";
import { initModels } from "./models.js";
import { initLocal } from "./local.js";
import { initHub } from "./hub.js";
import { initBenchmark } from "./benchmark.js";
import { initResults } from "./results.js";
import { initProviders } from "./providers.js";
import { initSettings } from "./settings.js";
import { initWelcome } from "./welcome.js";
import { initAuthor } from "./author.js";
import { initMultiTurn } from "./multiturn.js";

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  initProviders();
  initMyMac();
  initWhatCanRun();
  initModels();
  initLocal();
  initHub();
  initBenchmark();
  initResults();
  initSettings();
  initAuthor();
  initMultiTurn();

  // My Mac is the default tab — load it immediately
  loadMyMac();

  // Show welcome overlay on first run
  initWelcome();

  // Populate footer hardware info (3s timeout)
  const hw = AbortSignal.timeout ? AbortSignal.timeout(3000) : undefined;
  fetch("/api/hardware/detect", { signal: hw })
    .then(r => r.ok ? r.json() : Promise.reject())
    .then(data => {
      const el = document.getElementById("footer-hardware");
      if (!el) return;
      if (data.chip) el.textContent = `${data.chip} · ${data.memory_gb || "?"}GB`;
      else el.textContent = "localhost";
    })
    .catch(() => {
      const el = document.getElementById("footer-hardware");
      if (el) el.textContent = "localhost";
    });

  // Footer tagline rotation
  initFooterTaglines();
});

function initFooterTaglines() {
  const taglines = [
    "Built for Apple Silicon",
    "No cloud required",
    "Your Mac, your models",
    "Locally grown inference",
    "Keep your tokens local",
  ];
  const el = document.querySelector(".footer-tagline");
  if (!el) return;
  const textEl = el.querySelector(".tagline-text");
  if (!textEl) return;

  let idx = 0;
  let cycling = false;

  el.addEventListener("click", () => {
    if (cycling) return;
    cycling = true;
    idx = (idx + 1) % taglines.length;

    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      textEl.textContent = taglines[idx];
      cycling = false;
      return;
    }

    el.classList.add("cycling");
    setTimeout(() => {
      textEl.textContent = taglines[idx];
      el.classList.remove("cycling");
      el.classList.add("entering");
      setTimeout(() => {
        el.classList.remove("entering");
        cycling = false;
      }, 200);
    }, 200);
  });
}

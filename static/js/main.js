import { initTheme } from "./theme.js";
import { initTabs } from "./tabs.js";
import { initMyMac, loadMyMac } from "./mymac.js";
import { initCompat } from "./compat.js";
import { initModels } from "./models.js";
import { initLocal } from "./local.js";
import { initHub } from "./hub.js";
import { initBenchmark } from "./benchmark.js";
import { initMemory } from "./memory.js";
import { initCalculator } from "./calculator.js";
import { initRecommend } from "./recommend.js";
import { initResults } from "./results.js";
import { initProviders } from "./providers.js";
import { initSettings } from "./settings.js";
import { initWelcome } from "./welcome.js";
import { initAuthor } from "./author.js";
import { initMultiTurn } from "./multiturn.js";

document.addEventListener("DOMContentLoaded", () => {
  console.log("Loca-LLAMA webapp loaded");

  initTheme();
  initTabs();
  initProviders();
  initMyMac();
  initCompat();
  initModels();
  initLocal();
  initHub();
  initBenchmark();
  initResults();
  initMemory();
  initCalculator();
  initRecommend();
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
});

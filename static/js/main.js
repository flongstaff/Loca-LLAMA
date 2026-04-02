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

document.addEventListener("DOMContentLoaded", () => {
  console.log("Loca-LLAMA webapp loaded");

  initTheme();
  initTabs();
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

  // My Mac is the default tab — load it immediately
  loadMyMac();

  // Populate footer hardware info
  fetch("/api/hardware/detect")
    .then(r => r.ok ? r.json() : Promise.reject())
    .then(data => {
      const el = document.getElementById("footer-hardware");
      if (el && data.chip) el.textContent = `${data.chip} · ${data.memory_gb || "?"}GB`;
    })
    .catch(() => {
      const el = document.getElementById("footer-hardware");
      if (el) el.textContent = "localhost";
    });
});

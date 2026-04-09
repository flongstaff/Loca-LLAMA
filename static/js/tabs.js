import { stopMemoryPolling, loadMemory } from "./memory.js";
import { stopMemoryPoll as stopMyMacPoll, loadMyMac } from "./mymac.js";
import { loadResults } from "./results.js";
import { loadSettings } from "./settings.js";
import { loadBenchmark } from "./benchmark.js";

function switchTab(tabName) {
  stopMemoryPolling();
  stopMyMacPoll();

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    const isActive = btn.dataset.tab === tabName;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });

  document.querySelectorAll(".tab-content").forEach((section) => {
    const isTarget = section.id === `tab-${tabName}`;
    if (isTarget) {
      section.classList.remove("active");
      void section.offsetHeight; // force reflow
      section.classList.add("active");
    } else {
      section.classList.remove("active");
    }
  });

  // Update topbar breadcrumb
  const crumb = document.getElementById("current-page");
  if (crumb) {
    const activeBtn = document.querySelector(`[data-tab="${tabName}"]`);
    crumb.textContent = activeBtn?.getAttribute("title") || tabName;
  }

  if (tabName === "memory") loadMemory();
  if (tabName === "mymac") loadMyMac();
  if (tabName === "results") loadResults();
  if (tabName === "settings") loadSettings();
  if (tabName === "benchmark") loadBenchmark();
}

export function initTabs() {
  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

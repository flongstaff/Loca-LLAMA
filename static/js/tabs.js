import { stopMemoryPolling, loadMemory } from "./memory.js";
import { stopMemoryPoll as stopMyMacPoll, loadMyMac } from "./mymac.js";
import { loadResults } from "./results.js";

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
      // Remove and re-add active class to re-trigger animation
      section.classList.remove("active");
      void section.offsetHeight; // force reflow
      section.classList.add("active");
    } else {
      section.classList.remove("active");
    }
  });

  if (tabName === "memory") loadMemory();
  if (tabName === "mymac") loadMyMac();
  if (tabName === "results") loadResults();
}

export function initTabs() {
  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

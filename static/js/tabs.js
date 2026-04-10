import { stopMemoryPoll as stopMyMacPoll, loadMyMac } from "./mymac.js";
import { loadResults } from "./results.js";
import { loadSettings } from "./settings.js";
import { loadBenchmark } from "./benchmark.js";

function switchTab(tabName) {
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

  if (tabName === "mymac") loadMyMac();
  if (tabName === "results") loadResults();
  if (tabName === "settings") loadSettings();
  if (tabName === "benchmark") loadBenchmark();
}

export function initTabs() {
  const tabs = [...document.querySelectorAll("[data-tab][role=tab]")];

  for (const btn of tabs) {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  }

  // Arrow key navigation within tablist (WAI-ARIA pattern)
  const tablist = document.querySelector("[role=tablist]");
  if (tablist) {
    tablist.addEventListener("keydown", (e) => {
      if (!["ArrowUp", "ArrowDown", "Home", "End"].includes(e.key)) return;
      e.preventDefault();
      const idx = tabs.indexOf(document.activeElement);
      if (idx < 0) return;
      let next;
      if (e.key === "ArrowDown") next = tabs[(idx + 1) % tabs.length];
      else if (e.key === "ArrowUp") next = tabs[(idx - 1 + tabs.length) % tabs.length];
      else if (e.key === "Home") next = tabs[0];
      else if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) {
        next.focus();
        next.click();
      }
    });
  }
}

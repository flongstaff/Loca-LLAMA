// Theme initialization — runs before main.js to prevent FOUC.
// Must be loaded as a regular (non-module) script to execute synchronously.
try {
  document.documentElement.dataset.theme =
    localStorage.getItem("loca-llama-theme") ||
    (matchMedia("(prefers-color-scheme:light)").matches ? "light" : "dark");
} catch(e) {
  // Fallback: dark theme (set in HTML attribute)
}

// Runtime icons for leaderboard display (16x16 inline SVGs)

export const RUNTIME_ICONS = {
  "ollama": `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><circle cx="8" cy="5" r="3.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M3 14c0-2.8 2.2-5 5-5s5 2.2 5 5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>`,
  "llama.cpp": `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><rect x="2" y="3" width="12" height="10" rx="2" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M5 7h6M5 10h4" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>`,
  "mlx": `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><path d="M2 14L8 2l6 12" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/><circle cx="8" cy="10" r="1.5" fill="currentColor"/></svg>`,
  "lm-studio": `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor"><rect x="1" y="4" width="14" height="8" rx="2" fill="none" stroke="currentColor" stroke-width="1.4"/><circle cx="5" cy="8" r="1.5" fill="currentColor"/><line x1="9" y1="6" x2="13" y2="6" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/><line x1="9" y1="8" x2="12" y2="8" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/><line x1="9" y1="10" x2="11" y2="10" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>`,
};

export function getRuntimeIcon(runtime) {
  if (!runtime) return "";
  const key = runtime.toLowerCase();
  for (const [name, svg] of Object.entries(RUNTIME_ICONS)) {
    if (key.includes(name)) return `<span class="runtime-icon" title="${name}">${svg}</span> `;
  }
  return "";
}

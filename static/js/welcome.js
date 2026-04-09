/**
 * Welcome/onboarding overlay for first-run experience.
 * Shows detected hardware, available runtimes, and quick-start guide.
 * All DOM built with createElement/textContent (CSP-safe).
 */
import { api } from "./api.js";

export async function initWelcome() {
  // Skip if already dismissed
  if (localStorage.getItem("loca-llama-onboarding-dismissed")) return;

  try {
    const data = await api.get("/hardware/onboarding");
    if (!data.first_run) return;
    renderOverlay(data);
  } catch {
    // Silent — welcome is optional
  }
}

function renderOverlay(data) {
  let currentStep = 0;
  const steps = buildSteps(data);

  const overlay = document.createElement("div");
  overlay.className = "welcome-overlay";

  const card = document.createElement("div");
  card.className = "welcome-card";

  const content = document.createElement("div");
  content.className = "welcome-content";

  const nav = document.createElement("div");
  nav.className = "welcome-nav";

  // Progress dots
  const dots = document.createElement("div");
  dots.className = "welcome-dots";
  for (let i = 0; i < steps.length; i++) {
    const dot = document.createElement("span");
    dot.className = "welcome-dot" + (i === 0 ? " active" : "");
    dots.appendChild(dot);
  }

  // Buttons
  const skipBtn = document.createElement("button");
  skipBtn.className = "btn btn-ghost";
  skipBtn.textContent = "Skip";
  skipBtn.addEventListener("click", dismiss);

  const backBtn = document.createElement("button");
  backBtn.className = "btn btn-ghost";
  backBtn.textContent = "Back";
  backBtn.style.display = "none";
  backBtn.addEventListener("click", () => go(-1));

  const nextBtn = document.createElement("button");
  nextBtn.className = "btn";
  nextBtn.textContent = "Next";
  nextBtn.addEventListener("click", () => {
    if (currentStep === steps.length - 1) dismiss();
    else go(1);
  });

  nav.append(skipBtn, dots, backBtn, nextBtn);
  card.append(content, nav);
  overlay.appendChild(card);
  document.body.appendChild(overlay);

  showStep(0);

  function showStep(i) {
    currentStep = i;
    content.textContent = "";
    content.appendChild(steps[i]);
    // Update dots
    dots.querySelectorAll(".welcome-dot").forEach((d, idx) => {
      d.classList.toggle("active", idx === i);
    });
    backBtn.style.display = i > 0 ? "" : "none";
    nextBtn.textContent = i === steps.length - 1 ? "Get Started" : "Next";
  }

  function go(dir) {
    const next = currentStep + dir;
    if (next >= 0 && next < steps.length) showStep(next);
  }

  function dismiss() {
    overlay.remove();
    localStorage.setItem("loca-llama-onboarding-dismissed", "1");
    api.post("/hardware/onboarding/dismiss", {}).catch(() => {});
  }
}

function buildSteps(data) {
  return [buildStep1(data), buildStep2(data), buildStep3()];
}

function buildStep1(data) {
  const el = document.createElement("div");
  el.className = "welcome-step";

  const llama = document.createElement("pre");
  llama.className = "hero-llama";
  llama.style.textAlign = "center";
  llama.style.marginBottom = "var(--space-3)";
  llama.textContent = "  ^__^\n  (oo)\\_______\n  (__)\\       )\\/\\\n      ||----w |\n      ||     ||";
  el.appendChild(llama);

  const title = document.createElement("h3");
  title.textContent = "Welcome to loca-llama";
  el.appendChild(title);

  const desc = document.createElement("p");
  desc.className = "text-muted";
  desc.textContent = "Your Mac. Your models. No cloud required.";
  el.appendChild(desc);

  const hw = data.hardware;
  if (hw && hw.chip) {
    const strip = document.createElement("div");
    strip.className = "stats-strip mt-3";
    const cells = [
      ["Chip", hw.chip],
      ["Memory", hw.memory_gb + " GB"],
      ["CPU", hw.cpu_cores + " cores"],
      ["GPU", hw.gpu_cores + " cores"],
    ];
    for (const [label, value] of cells) {
      const cell = document.createElement("div");
      cell.className = "stat-cell";
      const lbl = document.createElement("div");
      lbl.className = "stat-label";
      lbl.textContent = label;
      const val = document.createElement("div");
      val.className = "stat-val";
      val.textContent = value;
      cell.append(lbl, val);
      strip.appendChild(cell);
    }
    el.appendChild(strip);
  }

  return el;
}

function buildStep2(data) {
  const el = document.createElement("div");
  el.className = "welcome-step";

  const title = document.createElement("h3");
  title.textContent = "Available Runtimes";
  el.appendChild(title);

  const desc = document.createElement("p");
  desc.className = "text-muted";
  desc.textContent = "loca-llama detected these inference servers on your machine:";
  el.appendChild(desc);

  const providers = data.providers || [];
  if (providers.length === 0) {
    const none = document.createElement("p");
    none.className = "placeholder mt-3";
    none.textContent = "No runtimes detected. Start oMLX, Ollama, or LM Studio to begin benchmarking.";
    el.appendChild(none);
    return el;
  }

  const list = document.createElement("div");
  list.className = "detail-grid mt-3";
  for (const p of providers) {
    const item = document.createElement("div");
    item.className = "detail-item";
    const label = document.createElement("span");
    label.className = "label";
    label.textContent = p.label;
    const value = document.createElement("span");
    value.className = "value";
    const dot = document.createElement("span");
    dot.className = "status-dot " + (p.status === "online" ? "online" : "offline");
    value.appendChild(dot);
    const txt = document.createTextNode(
      " " + p.status + (p.model_count > 0 ? ` (${p.model_count} models)` : "")
    );
    value.appendChild(txt);
    item.append(label, value);
    list.appendChild(item);
  }
  el.appendChild(list);

  return el;
}

function buildStep3() {
  const el = document.createElement("div");
  el.className = "welcome-step";

  const title = document.createElement("h3");
  title.textContent = "Quick Start";
  el.appendChild(title);

  const steps = [
    ["1", "My Mac", "See your hardware specs and top model recommendations"],
    ["2", "What Can I Run?", "Find which models fit in your VRAM"],
    ["3", "Benchmark", "Run speed, quality, and SQL benchmarks"],
    ["4", "Results", "Compare models with charts and heatmaps"],
  ];

  const list = document.createElement("div");
  list.className = "mt-3";
  for (const [num, name, desc] of steps) {
    const row = document.createElement("div");
    row.className = "welcome-quickstart-row";
    const numEl = document.createElement("span");
    numEl.className = "welcome-step-num";
    numEl.textContent = num;
    const body = document.createElement("div");
    const nameEl = document.createElement("strong");
    nameEl.textContent = name;
    const descEl = document.createElement("span");
    descEl.className = "text-muted";
    descEl.textContent = " — " + desc;
    body.append(nameEl, descEl);
    row.append(numEl, body);
    list.appendChild(row);
  }
  el.appendChild(list);

  return el;
}

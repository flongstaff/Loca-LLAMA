/**
 * Prompt authoring — LLM-assisted benchmark task generation.
 * Renders a collapsible panel inside the Benchmark tab.
 * All DOM built with createElement/textContent (CSP-safe).
 */
import { api } from "./api.js";

export function initAuthor() {
  const container = document.getElementById("benchmark-author");
  if (!container) return;
  renderAuthorPanel(container);
}

function renderAuthorPanel(container) {
  // Toggle header
  const toggle = document.createElement("div");
  toggle.className = "sweep-toggle";
  const label = document.createElement("label");
  label.className = "checkbox-label";
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.id = "author-toggle";
  const labelText = document.createTextNode(" Author Mode — generate benchmark prompts with LLM");
  label.append(checkbox, labelText);
  toggle.appendChild(label);
  container.appendChild(toggle);

  const panel = document.createElement("div");
  panel.id = "author-panel";
  panel.className = "hidden mt-3";
  container.appendChild(panel);

  checkbox.addEventListener("change", () => {
    panel.classList.toggle("hidden", !checkbox.checked);
    if (checkbox.checked && !panel.hasChildNodes()) buildPanel(panel);
  });
}

async function buildPanel(panel) {
  // Objective
  const objGroup = createField("Objective — describe what you want to test");
  const textarea = document.createElement("textarea");
  textarea.rows = 3;
  textarea.className = "w-full resize-v";
  textarea.placeholder = "e.g., Test the model's ability to write a recursive Fibonacci function with memoization…";
  objGroup.appendChild(textarea);
  panel.appendChild(objGroup);

  // Provider selector
  const provGroup = createField("Generation Model");
  const provSelect = document.createElement("select");
  const modelInput = document.createElement("input");
  modelInput.type = "text";
  modelInput.placeholder = "Model name…";

  // Load providers
  try {
    const pdata = await api.get("/providers");
    const online = (pdata.providers || []).filter(p => p.status === "online" && p.model_count > 0);
    const defaultOpt = document.createElement("option");
    defaultOpt.value = "";
    defaultOpt.textContent = "Select provider…";
    provSelect.appendChild(defaultOpt);
    for (const p of online) {
      const opt = document.createElement("option");
      opt.value = p.url;
      opt.textContent = `${p.label} (${p.model_count} models)`;
      provSelect.appendChild(opt);
    }
  } catch {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No providers available";
    provSelect.appendChild(opt);
  }

  provSelect.addEventListener("change", async () => {
    if (!provSelect.value) return;
    try {
      const data = await api.post("/providers/fetch-models", { api_url: provSelect.value });
      if (data.models && data.models.length > 0 && !modelInput.value) {
        modelInput.value = data.models[0].id;
      }
    } catch { /* silent */ }
  });

  provGroup.append(provSelect, modelInput);
  panel.appendChild(provGroup);

  // Generate button
  const genBtn = document.createElement("button");
  genBtn.className = "btn mt-3";
  genBtn.textContent = "Generate Task";
  panel.appendChild(genBtn);

  // Preview area
  const preview = document.createElement("div");
  preview.id = "author-preview";
  preview.className = "mt-3";
  panel.appendChild(preview);

  // Saved tasks list
  const taskListHeading = document.createElement("h4");
  taskListHeading.className = "mt-4";
  taskListHeading.textContent = "Saved Custom Tasks";
  panel.appendChild(taskListHeading);

  const taskList = document.createElement("div");
  taskList.id = "author-task-list";
  panel.appendChild(taskList);

  genBtn.addEventListener("click", () => generateTask(textarea, provSelect, modelInput, preview));
  loadTaskList(taskList);
}

async function generateTask(textarea, provSelect, modelInput, preview) {
  const objective = textarea.value.trim();
  if (!objective) return;
  if (!provSelect.value || !modelInput.value) return;

  preview.textContent = "";
  const loading = document.createElement("p");
  loading.className = "loading";
  loading.textContent = "Generating task…";
  preview.appendChild(loading);

  try {
    const result = await api.post("/author/generate", {
      objective,
      provider_url: provSelect.value,
      model: modelInput.value,
    });

    const task = result.task;
    preview.textContent = "";

    const card = document.createElement("div");
    card.className = "card";

    // Name
    const nameField = createEditField("Name", task.name || "");
    card.appendChild(nameField.group);

    // Category
    const catField = createEditField("Category", task.category || "custom");
    card.appendChild(catField.group);

    // Prompt
    const promptField = createEditField("Prompt", task.prompt || "", true);
    card.appendChild(promptField.group);

    // Rubric (display as text)
    if (task.rubric) {
      const rubricLabel = document.createElement("div");
      rubricLabel.className = "label mt-2";
      rubricLabel.textContent = "RUBRIC";
      card.appendChild(rubricLabel);
      for (const [dim, desc] of Object.entries(task.rubric)) {
        const row = document.createElement("div");
        row.className = "text-muted text-sm";
        row.textContent = `${dim}: ${desc}`;
        card.appendChild(row);
      }
    }

    // Save button
    const saveBtn = document.createElement("button");
    saveBtn.className = "btn mt-3";
    saveBtn.textContent = "Save to Eval Set";
    saveBtn.addEventListener("click", async () => {
      task.name = nameField.input.value;
      task.category = catField.input.value;
      task.prompt = promptField.input.value;
      saveBtn.disabled = true;
      saveBtn.textContent = "Saving…";
      try {
        await api.post("/author/save", { task });
        saveBtn.textContent = "Saved";
        saveBtn.style.background = "var(--success)";
        const taskList = document.getElementById("author-task-list");
        if (taskList) loadTaskList(taskList);
      } catch {
        saveBtn.textContent = "Error";
        saveBtn.style.background = "var(--danger)";
      }
    });
    card.appendChild(saveBtn);
    preview.appendChild(card);

  } catch (err) {
    preview.textContent = "";
    const errEl = document.createElement("p");
    errEl.className = "error-message";
    errEl.textContent = err.message || "Generation failed";
    preview.appendChild(errEl);
  }
}

async function loadTaskList(container) {
  container.textContent = "";
  try {
    const data = await api.get("/author/list");
    const tasks = data.tasks || [];
    if (tasks.length === 0) {
      const msg = document.createElement("p");
      msg.className = "placeholder";
      msg.textContent = "No custom tasks saved yet.";
      container.appendChild(msg);
      return;
    }
    for (const task of tasks) {
      const row = document.createElement("div");
      row.className = "model-card";
      const summary = document.createElement("summary");
      summary.textContent = `${task.name} — ${task.category || "custom"}`;
      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-ghost text-sm";
      delBtn.textContent = "Delete";
      delBtn.style.marginLeft = "auto";
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await api.delete(`/author/${task._filename}`);
        loadTaskList(container);
      });
      const details = document.createElement("details");
      details.appendChild(summary);
      const body = document.createElement("div");
      body.className = "card-body";
      const promptText = document.createElement("p");
      promptText.textContent = task.prompt || "";
      body.appendChild(promptText);
      details.appendChild(body);
      row.appendChild(details);
      row.appendChild(delBtn);
      container.appendChild(row);
    }
  } catch {
    // Silent
  }
}

function createField(labelText) {
  const group = document.createElement("label");
  group.className = "mt-2";
  group.textContent = labelText;
  return group;
}

function createEditField(labelText, value, isTextarea = false) {
  const group = document.createElement("label");
  group.className = "mt-2";
  group.textContent = labelText;
  const input = isTextarea ? document.createElement("textarea") : document.createElement("input");
  if (isTextarea) { input.rows = 4; input.className = "w-full resize-v"; }
  else { input.type = "text"; }
  input.value = value;
  group.appendChild(input);
  return { group, input };
}

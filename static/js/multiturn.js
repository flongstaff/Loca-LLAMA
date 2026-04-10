/**
 * Multi-turn benchmark task editor.
 * Renders a collapsible panel inside the Benchmark tab.
 * All DOM built with createElement/textContent (CSP-safe).
 */
import { api } from "./api.js";

export function initMultiTurn() {
  const container = document.getElementById("benchmark-multiturn");
  if (!container) return;
  renderPanel(container);
}

function renderPanel(container) {
  const toggle = document.createElement("div");
  toggle.className = "sweep-toggle";
  const label = document.createElement("label");
  label.className = "checkbox-label";
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.id = "multiturn-toggle";
  const labelText = document.createTextNode(" Multi-Turn Editor — create conversational benchmark tasks");
  label.append(checkbox, labelText);
  toggle.appendChild(label);
  container.appendChild(toggle);

  const panel = document.createElement("div");
  panel.id = "multiturn-panel";
  panel.className = "hidden mt-3";
  container.appendChild(panel);

  checkbox.addEventListener("change", () => {
    panel.classList.toggle("hidden", !checkbox.checked);
    if (checkbox.checked && !panel.hasChildNodes()) buildEditor(panel);
  });
}

function buildEditor(panel) {
  // Task name
  const nameGroup = createField("Task Name");
  const nameInput = document.createElement("input");
  nameInput.type = "text";
  nameInput.placeholder = "e.g., Tool-Calling Workflow";
  nameGroup.appendChild(nameInput);
  panel.appendChild(nameGroup);

  // Category
  const catGroup = createField("Category");
  const catSelect = document.createElement("select");
  for (const cat of ["coding", "reasoning", "systems", "general", "creative"]) {
    const opt = document.createElement("option");
    opt.value = cat;
    opt.textContent = cat;
    catSelect.appendChild(opt);
  }
  catGroup.appendChild(catSelect);
  panel.appendChild(catGroup);

  // Turns editor
  const turnsLabel = document.createElement("h4");
  turnsLabel.className = "mt-4";
  turnsLabel.textContent = "Conversation Turns";
  panel.appendChild(turnsLabel);

  const turnsContainer = document.createElement("div");
  turnsContainer.id = "multiturn-turns";
  turnsContainer.className = "mt-2";
  panel.appendChild(turnsContainer);

  // Add initial user turn
  addTurn(turnsContainer, "user", "");

  const addBtnRow = document.createElement("div");
  addBtnRow.className = "controls mt-2";

  const addUserBtn = document.createElement("button");
  addUserBtn.className = "btn btn-secondary";
  addUserBtn.textContent = "+ User Turn";
  addUserBtn.addEventListener("click", () => addTurn(turnsContainer, "user", ""));

  const addAssistantBtn = document.createElement("button");
  addAssistantBtn.className = "btn btn-secondary";
  addAssistantBtn.textContent = "+ Assistant (model responds)";
  addAssistantBtn.addEventListener("click", () => addTurn(turnsContainer, "assistant", null));

  const addToolBtn = document.createElement("button");
  addToolBtn.className = "btn btn-ghost";
  addToolBtn.textContent = "+ Tool Injection";
  addToolBtn.addEventListener("click", () => addTurn(turnsContainer, "tool", ""));

  addBtnRow.append(addUserBtn, addAssistantBtn, addToolBtn);
  panel.appendChild(addBtnRow);

  // Validation section
  const valLabel = document.createElement("h4");
  valLabel.className = "mt-4";
  valLabel.textContent = "Turn Checks (optional)";
  panel.appendChild(valLabel);

  const valDesc = document.createElement("p");
  valDesc.className = "text-muted text-sm";
  valDesc.textContent = "Keywords the model should mention in specific turns. Comma-separated.";
  panel.appendChild(valDesc);

  const valContainer = document.createElement("div");
  valContainer.id = "multiturn-checks";
  valContainer.className = "mt-2";
  panel.appendChild(valContainer);

  const addCheckBtn = document.createElement("button");
  addCheckBtn.className = "btn btn-ghost mt-2";
  addCheckBtn.textContent = "+ Add Turn Check";
  addCheckBtn.addEventListener("click", () => addTurnCheck(valContainer));
  panel.appendChild(addCheckBtn);

  // Save button
  const saveBtn = document.createElement("button");
  saveBtn.className = "btn mt-4";
  saveBtn.textContent = "Save Multi-Turn Task";
  saveBtn.addEventListener("click", () => saveTask(nameInput, catSelect, turnsContainer, valContainer, saveBtn));
  panel.appendChild(saveBtn);

  // Status
  const status = document.createElement("div");
  status.id = "multiturn-status";
  status.className = "mt-2";
  panel.appendChild(status);
}

let turnCounter = 0;

function addTurn(container, role, content) {
  const idx = turnCounter++;
  const row = document.createElement("div");
  row.className = "turn-row";
  row.dataset.role = role;
  row.dataset.idx = String(idx);

  const header = document.createElement("div");
  header.className = "turn-header";

  const roleTag = document.createElement("span");
  roleTag.className = "turn-role";
  roleTag.textContent = role;
  if (role === "assistant") roleTag.style.color = "var(--accent)";
  if (role === "tool") roleTag.style.color = "var(--warning)";

  const removeBtn = document.createElement("button");
  removeBtn.className = "btn btn-ghost text-sm";
  removeBtn.textContent = "Remove";
  removeBtn.addEventListener("click", () => row.remove());

  header.append(roleTag, removeBtn);
  row.appendChild(header);

  if (content !== null) {
    const textarea = document.createElement("textarea");
    textarea.className = "w-full resize-v turn-content";
    textarea.rows = 2;
    textarea.placeholder = role === "tool" ? "Simulated tool output…" : `${role} message…`;
    textarea.value = content || "";
    row.appendChild(textarea);
  } else {
    const note = document.createElement("p");
    note.className = "text-muted text-sm";
    note.textContent = "(Model will generate a response here)";
    row.appendChild(note);
  }

  container.appendChild(row);
}

function addTurnCheck(container) {
  const row = document.createElement("div");
  row.className = "controls";

  const turnGroup = createField("Turn #");
  const turnInput = document.createElement("input");
  turnInput.type = "number";
  turnInput.className = "input-narrow";
  turnInput.value = "1";
  turnInput.min = "1";
  turnGroup.appendChild(turnInput);

  const kwGroup = createField("Must contain (comma-sep)");
  const kwInput = document.createElement("input");
  kwInput.type = "text";
  kwInput.placeholder = "keyword1, keyword2";
  kwGroup.appendChild(kwInput);

  const removeBtn = document.createElement("button");
  removeBtn.className = "btn btn-ghost text-sm";
  removeBtn.textContent = "Remove";
  removeBtn.style.alignSelf = "flex-end";
  removeBtn.addEventListener("click", () => row.remove());

  row.append(turnGroup, kwGroup, removeBtn);
  container.appendChild(row);
}

async function saveTask(nameInput, catSelect, turnsContainer, valContainer, saveBtn) {
  const name = nameInput.value.trim();
  if (!name) return;

  // Collect turns
  const turns = [];
  turnsContainer.querySelectorAll(".turn-row").forEach((row) => {
    const role = row.dataset.role;
    const textarea = row.querySelector(".turn-content");
    turns.push({ role, content: textarea ? textarea.value : null });
  });

  if (turns.length < 2) return;

  // Collect turn checks
  const turnChecks = [];
  valContainer.querySelectorAll(".controls").forEach((row) => {
    const inputs = row.querySelectorAll("input");
    if (inputs.length >= 2) {
      const turnNum = parseInt(inputs[0].value, 10);
      const keywords = inputs[1].value.split(",").map((k) => k.trim()).filter(Boolean);
      if (keywords.length > 0) {
        turnChecks.push({ turn: turnNum, must_contain_any: [keywords] });
      }
    }
  });

  const task = {
    name,
    category: catSelect.value,
    turns,
    validation: turnChecks.length > 0 ? { turn_checks: turnChecks } : undefined,
  };

  saveBtn.disabled = true;
  saveBtn.textContent = "Saving…";

  try {
    await api.post("/author/save", { task });
    saveBtn.textContent = "Saved";
    saveBtn.style.background = "var(--success)";
    setTimeout(() => {
      saveBtn.textContent = "Save Multi-Turn Task";
      saveBtn.style.background = "";
      saveBtn.disabled = false;
    }, 2000);
  } catch (err) {
    saveBtn.textContent = "Error";
    saveBtn.style.background = "var(--danger)";
    setTimeout(() => {
      saveBtn.textContent = "Save Multi-Turn Task";
      saveBtn.style.background = "";
      saveBtn.disabled = false;
    }, 2000);
  }
}

function createField(labelText) {
  const group = document.createElement("label");
  group.textContent = labelText;
  return group;
}

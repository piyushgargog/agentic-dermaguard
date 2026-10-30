/**
 * DermaGuard -- frontend logic (structure and helpers follow DocuLens).
 *
 * Talks to the FastAPI backend (web/server.py) at /api/analyze, /api/info and
 * /api/health. All dynamic content (filenames, reasons, labels) is inserted with
 * textContent / text nodes, never innerHTML, so nothing from a file name or the
 * server can inject markup into the page.
 */

const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;
const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];

const uploadView = document.getElementById("upload-view");
const indexingView = document.getElementById("indexing-view");
const chatView = document.getElementById("chat-view");

const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const uploadError = document.getElementById("upload-error");

const docList = document.getElementById("doc-list");
const addFileInput = document.getElementById("add-file-input");
const addBtn = document.getElementById("add-btn");
const addStatus = document.getElementById("add-status");
const removeBtn = document.getElementById("remove-btn");
const exportBtn = document.getElementById("export-btn");
const attachBtn = document.getElementById("attach-btn");
const askBtn = document.getElementById("ask-btn");
const scopeLabel = document.getElementById("scope-label");

const messagesEl = document.getElementById("messages");
const jumpBtn = document.getElementById("jump-btn");
const readingName = document.getElementById("reading-name");
const readingFact = document.getElementById("reading-fact");

const docItemTemplate = document.getElementById("doc-item-template");
const sourceItemTemplate = document.getElementById("source-item-template");

/** Cases analyzed in this tab: {id, file, url, result}. Nothing is stored server-side. */
const cases = [];
let currentId = null;
let busy = false;

function showView(view) {
  const changed = document.body.dataset.view !== view;
  document.body.dataset.view = view;
  const views = { upload: uploadView, indexing: indexingView, chat: chatView };
  for (const [name, el] of Object.entries(views)) {
    el.hidden = name !== view;
    // Fade the newly shown view in; restart the animation on every switch.
    el.classList.remove("view-enter");
    if (changed && name === view) {
      void el.offsetWidth;
      el.classList.add("view-enter");
    }
  }
  if (changed) view === "indexing" ? startReadingFacts() : stopReadingFacts();
}

// While an image is being analyzed, rotate a quiet fact so the wait feels alive.
const LESION_FACTS = [
  "HAM10000 holds 10,015 dermoscopic images of pigmented lesions across seven diagnostic classes.",
  "Dermoscopy uses magnification and polarized or immersion light to see structures below the skin surface.",
  "About two thirds of HAM10000 images are melanocytic nevi, which is why balanced accuracy matters.",
  "The ABCD rule looks at Asymmetry, Border, Colour and Differential structures.",
  "Glare from the dermoscope and dense hair are the most common reasons a photo has to be retaken.",
  "Grad-CAM highlights the regions that most increased the score of the predicted class.",
];
let factTimer = null;

function startReadingFacts() {
  let i = Math.floor(Math.random() * LESION_FACTS.length);
  readingFact.textContent = LESION_FACTS[i];
  factTimer = setInterval(() => {
    i = (i + 1) % LESION_FACTS.length;
    readingFact.textContent = LESION_FACTS[i];
  }, 4000);
}

function stopReadingFacts() {
  clearInterval(factTimer);
  factTimer = null;
}

// ---------- conversation-style results ----------

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

messagesEl.addEventListener("scroll", () => {
  const nearBottom = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 80;
  jumpBtn.hidden = nearBottom;
});
jumpBtn.addEventListener("click", () => messagesEl.scrollTo({ top: messagesEl.scrollHeight, behavior: "smooth" }));

function append(el) {
  messagesEl.appendChild(el);
  return el;
}

function addError(text) {
  const el = document.createElement("p");
  el.className = "msg msg-error";
  el.setAttribute("role", "alert");
  el.textContent = text;
  return append(el);
}

function para(text, className) {
  const p = document.createElement("p");
  if (className) p.className = className;
  p.textContent = text;
  return p;
}

function chip(text, tone) {
  const c = document.createElement("span");
  c.className = `cite cite-static dg-chip${tone ? " dg-" + tone : ""}`;
  c.textContent = text;
  return c;
}

/** One agent's report, laid out like a DocuLens answer (heading + text + margin slips). */
function agentMessage(heading, bodyNodes, slips, caption) {
  const el = document.createElement("div");
  el.className = "msg msg-assistant answer msg-enter";
  const main = document.createElement("div");
  main.className = "answer-main";
  main.appendChild(para(heading, "msg-heading"));
  const body = document.createElement("div");
  body.className = "msg-text";
  body.append(...bodyNodes);
  main.appendChild(body);
  el.appendChild(main);
  if (slips && slips.length) {
    el.classList.add("has-notes");
    const panel = document.createElement("aside");
    panel.className = "notes";
    panel.setAttribute("aria-label", `${heading} details`);
    if (caption) panel.dataset.caption = caption;
    const list = document.createElement("ol");
    list.className = "slips";
    for (const [i, s] of slips.entries()) {
      const node = sourceItemTemplate.content.cloneNode(true);
      const slip = node.querySelector(".slip");
      slip.style.setProperty("--i", i);
      if (s.tone) slip.classList.add(`dg-slip-${s.tone}`);
      node.querySelector(".slip-page").textContent = s.title;
      node.querySelector(".slip-score").textContent = s.score || "";
      node.querySelector(".slip-text").textContent = s.text;
      list.appendChild(node);
    }
    panel.appendChild(list);
    el.appendChild(panel);
  }
  return append(el);
}

const FLAG_TONE = { ok: "ok", warn: "warn", fail: "fail" };
const STATUS_TONE = { PASS: "ok", WARN: "warn", FAIL: "fail", ERROR: "fail" };
const DECISION_TONE = { "AUTO TRIAGE": "ok", REFER: "warn", "RE-IMAGE": "fail" };
const CHECK_LABEL = {
  blur: "Focus (blur)",
  exposure_dark: "Exposure — dark",
  exposure_bright: "Exposure — clipped",
  glare: "Glare",
  hair: "Hair / obstruction",
  fov: "Field of view",
};

function fmt(v) {
  if (typeof v !== "number") return String(v);
  return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);
}

function renderCase(c) {
  messagesEl.replaceChildren();
  const r = c.result;

  // The uploaded image, as the "question".
  const user = document.createElement("div");
  user.className = "msg msg-user dg-user";
  const img = document.createElement("img");
  img.className = "dg-thumb";
  img.src = c.url;
  img.alt = `Uploaded image ${r.filename}`;
  user.append(img, para(`${r.filename} · analyzed in ${(r.elapsed_ms / 1000).toFixed(1)} s`, "dg-caption"));
  append(user);

  // 1. Image Quality Agent.
  const q = r.quality;
  const qText = [];
  const qLine = para("", "");
  qLine.append(chip(q.status, STATUS_TONE[q.status]),
    ` Quality score ${q.quality_score === null ? "n/a" : q.quality_score.toFixed(2)}.`);
  qText.push(qLine);
  const qList = document.createElement("ul");
  for (const reason of q.reasons) qList.appendChild(Object.assign(document.createElement("li"), { textContent: reason }));
  qText.push(qList);
  const qSlips = Object.entries(q.checks || {}).map(([name, chk]) => ({
    title: CHECK_LABEL[name] || name,
    score: chk.flag.toUpperCase(),
    tone: FLAG_TONE[chk.flag],
    text: `Value ${fmt(chk.value)} · warn ${chk.higher_is_worse ? "≥" : "≤"} ${fmt(chk.warn)} · fail ${chk.higher_is_worse ? "≥" : "≤"} ${fmt(chk.fail)}`,
  }));
  agentMessage("Image Quality Agent", qText, qSlips, "Checks");

  // 2. Diagnosis Agent (ensemble).
  const d = r.diagnosis;
  const dText = [];
  const top = d.ranked[0];
  const dLine = para("", "");
  dLine.append("Most likely ", Object.assign(document.createElement("strong"), { textContent: top.name }),
    ` (${top.code}) with probability ${top.probability.toFixed(2)}.`);
  if (top.high_risk) dLine.append(" ", chip("high-risk class", "warn"));
  dText.push(dLine);
  const table = document.createElement("table");
  table.className = "md-table dg-probs";
  const head = table.createTHead().insertRow();
  for (const h of ["Class", "Prob.", ""]) head.appendChild(Object.assign(document.createElement("th"), { textContent: h }));
  const tbody = table.createTBody();
  for (const row of d.ranked) {
    const tr = tbody.insertRow();
    tr.insertCell().textContent = `${row.name} (${row.code})`;
    tr.insertCell().textContent = row.probability.toFixed(3);
    const barCell = tr.insertCell();
    const bar = document.createElement("span");
    bar.className = `dg-bar${row.high_risk ? " dg-bar-risk" : ""}`;
    bar.style.width = `${Math.max(1, Math.round(row.probability * 100))}%`;
    barCell.appendChild(bar);
  }
  dText.push(table);
  const dSlips = d.members.map((m) => ({
    title: m.model,
    score: `${m.predicted_class} ${m.confidence.toFixed(2)}`,
    text: `Checkpoint ${m.checkpoint_sha256.slice(0, 12)}…`,
  }));
  const agree = new Set(d.members.map((m) => m.predicted_class)).size === 1;
  const nModels = d.members.length;
  dText.push(para(agree ? (nModels === 2 ? "Both models agree on the top class." : `All ${nModels} models agree on the top class.`)
    : "The models disagree on the top class; the ensemble averages them.", "dg-caption"));
  agentMessage("Diagnosis Agent", dText, dSlips, "Models");

  // 3. Orchestrator: triage decision.
  const t = r.triage;
  const tText = [];
  const big = para("", "dg-decision");
  big.append(chip(t.decision, DECISION_TONE[t.decision]));
  tText.push(big);
  const tList = document.createElement("ul");
  for (const reason of t.reasons) tList.appendChild(Object.assign(document.createElement("li"), { textContent: reason }));
  tText.push(tList);
  const n = t.numbers || {};
  const tSlips = [];
  if (typeof n.p_high_risk === "number") {
    tSlips.push({ title: "P(malignant or pre-malignant)", score: n.p_high_risk.toFixed(3),
      text: `Referral threshold ${n.threshold.toFixed(3)} (lowered when quality is WARN). Melanoma, BCC and AKIEC count as high-risk.` });
    tSlips.push({ title: "Calibration", score: `T = ${Number(n.temperature).toFixed(2)}`,
      text: "Probabilities are temperature-scaled before the threshold is applied." });
  }
  tSlips.push({ title: "Quality status", score: q.status, tone: STATUS_TONE[q.status],
    text: "FAIL or ERROR always leads to RE-IMAGE." });
  agentMessage("Triage decision", tText, tSlips, "Inputs");

  // 4. Grad-CAM.
  if (r.gradcam) {
    const fig = document.createElement("figure");
    fig.className = "dg-figure";
    const cam = document.createElement("img");
    cam.src = r.gradcam;
    cam.alt = "Grad-CAM heatmap over the image the model saw";
    fig.append(cam, Object.assign(document.createElement("figcaption"), {
      textContent: `Grad-CAM (${r.gradcam_model}): warmer regions raised the score of “${top.name}” the most.`,
    }));
    agentMessage("Where the model looked", [fig], null);
  }

  append(para(r.disclaimer, "msg msg-assistant msg-note dg-disclaimer"));
  scopeLabel.textContent = `Case: ${r.filename}`;
  messagesEl.scrollTop = 0;
}

// ---------- cases sidebar ----------

function renderCases() {
  docList.replaceChildren();
  for (const c of cases) {
    const node = docItemTemplate.content.cloneNode(true);
    const li = node.querySelector(".doc-item");
    const radio = node.querySelector(".doc-include");
    radio.checked = c.id === currentId;
    radio.setAttribute("aria-label", `Show ${c.result.filename}`);
    radio.addEventListener("change", () => openCase(c.id));
    node.querySelector(".doc-name").textContent = c.result.filename;
    node.querySelector(".doc-meta").textContent =
      `${c.result.triage.decision} · ${c.result.diagnosis.ranked[0].code} ${c.result.diagnosis.ranked[0].probability.toFixed(2)}`;
    node.querySelector(".doc-info").addEventListener("click", () => openCase(c.id));
    const rm = node.querySelector(".doc-remove");
    rm.setAttribute("aria-label", `Remove ${c.result.filename}`);
    rm.title = "Remove";
    rm.addEventListener("click", () => removeCase(c.id));
    li.classList.toggle("doc-enter", c.fresh === true);
    c.fresh = false;
    docList.appendChild(node);
  }
  exportBtn.disabled = cases.length === 0;
}

function openCase(id) {
  const c = cases.find((x) => x.id === id);
  if (!c) return;
  currentId = id;
  renderCases();
  showView("chat");
  renderCase(c);
}

function removeCase(id) {
  const i = cases.findIndex((x) => x.id === id);
  if (i < 0) return;
  URL.revokeObjectURL(cases[i].url);
  cases.splice(i, 1);
  if (currentId === id) currentId = cases.length ? cases[cases.length - 1].id : null;
  renderCases();
  if (currentId) openCase(currentId);
  else showView("upload");
  showToast("Case removed");
}

removeBtn.addEventListener("click", () => {
  for (const c of cases) URL.revokeObjectURL(c.url);
  cases.length = 0;
  currentId = null;
  renderCases();
  showView("upload");
  showToast("All cases removed");
});

exportBtn.addEventListener("click", () => {
  const c = cases.find((x) => x.id === currentId);
  if (!c) return;
  const report = { ...c.result };
  delete report.gradcam; // keep the export small and text-only
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${c.result.image_id}_dermaguard.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  showToast("Report exported");
});

// ---------- upload + analyze ----------

function validate(file) {
  if (!ACCEPTED.includes(file.type)) return "Please choose a JPEG or PNG dermoscopy image.";
  if (file.size > MAX_UPLOAD_BYTES) return "That image is larger than 15MB.";
  if (file.size === 0) return "That file is empty.";
  return null;
}

async function analyze(file, { first }) {
  if (busy) {
    showToast("Still analyzing the previous image…");
    return;
  }
  const problem = validate(file);
  if (problem) {
    if (first) {
      uploadError.textContent = problem;
      uploadError.hidden = false;
    } else showToast(problem);
    return;
  }
  uploadError.hidden = true;
  busy = true;
  addStatus.hidden = false;
  if (first || document.body.dataset.view !== "chat") {
    readingName.textContent = `Analyzing ${file.name}…`;
    showView("indexing");
  }
  try {
    const body = new FormData();
    body.append("file", file);
    const res = await fetch("/api/analyze", { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `The server could not analyze this image (HTTP ${res.status}).`);
    const c = { id: crypto.randomUUID(), file, url: URL.createObjectURL(file), result: data, fresh: true };
    cases.push(c);
    openCase(c.id);
    showToast(`${data.triage.decision} · ${data.diagnosis.class_name}`);
  } catch (err) {
    const msg = err instanceof TypeError ? "Could not reach the server. Check your connection and try again." : err.message;
    if (cases.length) {
      showView("chat");
      if (currentId) openCase(currentId);
      addError(msg);
    } else {
      showView("upload");
      uploadError.textContent = msg;
      uploadError.hidden = false;
    }
  } finally {
    busy = false;
    addStatus.hidden = true;
    fileInput.value = "";
    addFileInput.value = "";
  }
}

fileInput.addEventListener("change", () => fileInput.files[0] && analyze(fileInput.files[0], { first: true }));
addFileInput.addEventListener("change", () => addFileInput.files[0] && analyze(addFileInput.files[0], { first: false }));

// Labels styled as buttons open the picker on Enter/Space, like a real button.
function openPickerOnKey(el, input) {
  el.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
}
openPickerOnKey(addBtn, addFileInput);
openPickerOnKey(attachBtn, addFileInput);
openPickerOnKey(askBtn, addFileInput);
openPickerOnKey(dropzone, fileInput);

// Drag-and-drop on the dropzone, with a visual hover state.
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragging");
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragging");
  const file = e.dataTransfer.files[0];
  if (file) analyze(file, { first: true });
});

// Drop anywhere on the page while results are showing.
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (e) => {
  if (!hasFiles(e)) return;
  dragDepth += 1;
  if (document.body.dataset.view === "chat") document.body.classList.add("drop-target");
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) document.body.classList.remove("drop-target");
});
window.addEventListener("dragover", (e) => {
  if (hasFiles(e)) e.preventDefault();
});
window.addEventListener("drop", (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  document.body.classList.remove("drop-target");
  if (e.target.closest && e.target.closest("#dropzone")) return; // handled by the dropzone itself
  const file = e.dataTransfer.files[0];
  if (file) analyze(file, { first: document.body.dataset.view === "upload" });
});

// "/" opens the file picker (like DocuLens's "/" to type), unless typing somewhere.
document.addEventListener("keydown", (e) => {
  if (e.key !== "/" || e.target.closest("input, textarea, [contenteditable]")) return;
  e.preventDefault();
  (document.body.dataset.view === "upload" ? fileInput : addFileInput).click();
});

// ---------- agents status (topbar dot + footer list) ----------

async function refreshStatus() {
  const statusLink = document.getElementById("topbar-status");
  try {
    const health = await (await fetch("/api/health")).json();
    statusLink.hidden = false;
    if (!health.agents_loaded) statusLink.dataset.state = "down";
    else delete statusLink.dataset.state;
    statusLink.title = health.agents_loaded ? "All agents loaded" : "Agents not loaded";
    if (!health.agents_loaded) return;
    const info = await (await fetch("/api/info")).json();
    const list = document.getElementById("provider-list");
    list.replaceChildren();
    const names = ["Image Quality", ...info.models.map((m) => m.model), "Triage policy"];
    for (const name of names) {
      const li = document.createElement("li");
      li.className = "provider";
      const d = document.createElement("span");
      d.className = "provider-dot";
      d.setAttribute("aria-hidden", "true");
      li.append(d, name);
      list.appendChild(li);
    }
    document.getElementById("footer-providers").hidden = false;
  } catch (err) {
    statusLink.hidden = false;
    statusLink.dataset.state = "down";
    statusLink.title = "Server unreachable";
  }
}
refreshStatus();

// Footer "Privacy" opens a short explanation of what happens to an image.
const privacyDialog = document.getElementById("privacy-dialog");
document.getElementById("privacy-btn").addEventListener("click", () => privacyDialog.showModal());
// A click on the backdrop (outside the dialog box) closes it too.
privacyDialog.addEventListener("click", (e) => {
  if (e.target === privacyDialog) privacyDialog.close();
});

/** Light / dark / follow the system, remembered in this browser. */
const themeBtn = document.getElementById("theme-btn");
const THEME_LABELS = { system: "match system", light: "light", dark: "dark" };

function applyTheme(choice) {
  if (choice === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = choice;
  themeBtn.dataset.choice = choice;
  const label = `Theme: ${THEME_LABELS[choice]}`;
  themeBtn.setAttribute("aria-label", label);
  themeBtn.title = label;
}

applyTheme(document.documentElement.dataset.theme || "system");
themeBtn.addEventListener("click", () => {
  const order = ["system", "light", "dark"];
  const next = order[(order.indexOf(themeBtn.dataset.choice) + 1) % order.length];
  applyTheme(next);
  try {
    if (next === "system") localStorage.removeItem("theme");
    else localStorage.setItem("theme", next);
  } catch (err) {
    /* not remembered, still applied */
  }
  showToast(`Theme: ${THEME_LABELS[next]}`);
});

/** Short confirmations that don't belong in the conversation. */
const toasts = document.getElementById("toasts");

function showToast(text) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = text;
  toasts.appendChild(toast);
  while (toasts.children.length > 3) toasts.firstElementChild.remove();
  setTimeout(() => {
    toast.classList.add("leaving");
    setTimeout(() => toast.remove(), 250);
  }, 2600);
}

showView("upload");

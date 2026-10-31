/**
 * DermaGuard screening dashboard (web/DESIGN.md, "Clinical Report").
 *
 * Talks to web/server.py: POST /api/analyze (image + optional case_id, age, sex, localization),
 * POST /api/run-summary (submission CSV + optional labels CSV), GET /api/health, GET /api/info. Every dynamic value is inserted with textContent, never
 * innerHTML, so nothing from a file name or the server can inject markup.
 */

const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;
const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const CODE = { "AUTO TRIAGE": "AUTO_TRIAGE", REFER: "REFER", "RE-IMAGE": "RE_IMAGE" };
const TONE = { "AUTO TRIAGE": "ok", REFER: "warn", "RE-IMAGE": "bad",
  PASS: "ok", WARN: "warn", FAIL: "bad", ERROR: "bad", OK: "ok", CAUTION: "warn", VETO: "bad",
  LOW: "ok", MODERATE: "warn", ELEVATED: "warn", HIGH: "bad", UNKNOWN: "none", ok: "ok", warn: "warn", fail: "bad" };
const PRIORITY = { "RE-IMAGE": 0, REFER: 1, "AUTO TRIAGE": 2 };
const DECIDED_BY = { R1: "A1", R2: "A5", R3: "A2", R4: "A6" };
const TRIGGER_LABEL = {
  model_disagreement: "models disagree",
  conformal_high_risk_not_excluded: "cancer not ruled out (95% set)",
  unstable_prediction: "unstable under small image changes",
  lesion_suspicion_vs_benign: "lesion suspicious, prediction benign",
  context_risk_vs_benign: "high-risk context, prediction benign",
  low_confidence: "low confidence",
  epistemic_uncertainty: "models uncertain",
  evidence_conflict: "agents' evidence conflicts",
  degraded_image_borderline: "degraded image, borderline risk",
  unreliable_lesion_evidence: "lesion analysis unreliable",
};
const CAUTION_ONLY = new Set(["degraded_image_borderline", "unreliable_lesion_evidence"]);
const triggerText = (t) => TRIGGER_LABEL[t] || t.replace(/_/g, " ");
const withLabels = (s) => s.replace(/\b[a-z]+(?:_[a-z]+)+\b/g, (m) => TRIGGER_LABEL[m] || m);
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const CHECK_LABEL = { blur: "Focus (blur)", exposure_dark: "Exposure, dark", exposure_bright: "Exposure, clipped",
  glare: "Glare", hair: "Hair / obstruction", fov: "Field of view" };

const $ = (id) => document.getElementById(id);
const cases = [];
let current = null;
let file = null;
let busy = false;

// ---------- small DOM helpers ----------
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c !== null && c !== undefined) node.append(c);
  return node;
}
const tag = (text, tone) => el("span", { class: `tag tag-${tone || TONE[text] || "none"}`, text });
const num = (v, d = 3) => (typeof v === "number" ? v.toFixed(d)
  : Array.isArray(v) ? v.join(", ").replace(/_/g, " ") : String(v ?? "—"));
const COUNT_FEATURES = new Set(["n_colors", "diameter_px"]);

function showToast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => (t.hidden = true), 2400);
}

// ---------- intake ----------
function setFile(f) {
  const problem = !f ? null : !ACCEPTED.includes(f.type) ? "Choose a JPEG or PNG dermoscopy image."
    : f.size > MAX_UPLOAD_BYTES ? "That image is larger than 15 MB." : f.size === 0 ? "That file is empty." : null;
  $("error").hidden = !problem;
  $("error").textContent = problem || "";
  file = problem ? null : f;
  $("drop-file").textContent = file ? file.name : "";
  $("run-btn").disabled = !file || busy;
  if (file && !$("case-id").value) $("case-id").placeholder = file.name.replace(/\.[^.]+$/, "");
}

$("file-input").addEventListener("change", (e) => setFile(e.target.files[0]));
$("drop").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file-input").click(); }
});
for (const ev of ["dragover", "dragenter"]) $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.add("dragging"); });
for (const ev of ["dragleave", "drop"]) $("drop").addEventListener(ev, () => $("drop").classList.remove("dragging"));
$("drop").addEventListener("drop", (e) => { e.preventDefault(); setFile(e.dataTransfer.files[0]); });

$("intake").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!file || busy) return;
  busy = true;
  $("run-btn").disabled = true;
  $("progress").hidden = false;
  $("error").hidden = true;
  const body = new FormData();
  body.append("file", file);
  body.append("case_id", $("case-id").value.trim());
  body.append("age", $("age").value.trim());
  body.append("sex", $("sex").value);
  body.append("localization", $("site").value);
  try {
    const res = await fetch("/api/analyze", { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `The server could not analyse this image (HTTP ${res.status}).`);
    const c = { id: crypto.randomUUID(), ts: Date.now(), url: URL.createObjectURL(file), result: data,
      intake: { age: $("age").value, sex: $("sex").value, site: $("site").value } };
    cases.push(c);
    renderWorklist();
    openCase(c.id);
    showToast(`${data.image_id}: ${CODE[data.triage.decision]}`);
    refreshAudit();
    $("intake").reset();
    $("case-id").placeholder = "optional";
    setFile(null);
  } catch (err) {
    $("error").textContent = err instanceof TypeError ? "Could not reach the server." : err.message;
    $("error").hidden = false;
  } finally {
    busy = false;
    $("progress").hidden = true;
    $("run-btn").disabled = !file;
  }
});

// ---------- worklist ----------
function renderWorklist() {
  const list = $("cases");
  list.replaceChildren();
  const sorted = [...cases].sort((a, b) =>
    PRIORITY[a.result.triage.decision] - PRIORITY[b.result.triage.decision] || b.ts - a.ts);
  for (const c of sorted) {
    const r = c.result;
    const li = el("li", { class: "case", tabindex: "0", "aria-current": String(c.id === current) },
      el("span", { class: "case-id", text: r.image_id }),
      tag(CODE[r.triage.decision], TONE[r.triage.decision]),
      el("span", { class: "case-sub", text: `${r.diagnosis.predicted_class} ${num(r.diagnosis.confidence, 2)} · ${r.quality.status}` }));
    li.addEventListener("click", () => openCase(c.id));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter") openCase(c.id); });
    list.append(li);
  }
  const n = (d) => cases.filter((c) => c.result.triage.decision === d).length;
  $("counts").textContent = cases.length
    ? `${plural(cases.length, "case", "cases")} · ${n("AUTO TRIAGE")} auto · ${n("REFER")} refer · ${n("RE-IMAGE")} re\u2011image` : "0 cases";
  $("cases-empty").hidden = cases.length > 0;
  syncWorklistActions();
}

function openCase(id) {
  const c = cases.find((x) => x.id === id);
  if (!c) return;
  current = id;
  renderWorklist();
  renderReport(c);
}

// ---------- report ----------
function chainCell(id, name, verdict, note, tone, decided) {
  return el("div", { class: `link${decided ? ` decided s-${tone}` : ""}` },
    el("div", { class: "link-id", text: id }),
    el("div", { class: "link-name", text: name }),
    el("div", { class: "link-verdict", text: verdict }),
    el("div", { class: "link-note", text: note }));
}

function agentSection(id, title, statusText, ...body) {
  return el("div", { class: "agent" },
    el("div", { class: "agent-head" }, el("span", { class: "agent-id", text: id }), el("h3", { text: title }),
      statusText ? tag(statusText) : null),
    ...body);
}

function table(head, rows, numericCols = []) {
  const t = el("table", { class: "table" });
  const tr = el("tr");
  head.forEach((h, i) => tr.append(el("th", { class: numericCols.includes(i) ? "num" : "", text: h })));
  t.append(el("thead", {}, tr));
  const tb = el("tbody");
  for (const row of rows) {
    const r = el("tr");
    row.forEach((cell, i) => {
      const td = el("td", { class: numericCols.includes(i) ? "num" : "" });
      td.append(cell instanceof Node ? cell : String(cell));
      r.append(td);
    });
    tb.append(r);
  }
  t.append(tb);
  return t;
}

function list(items, ordered = false) {
  const l = el(ordered ? "ol" : "ul");
  for (const it of items) l.append(el("li", { text: it }));
  return l;
}

function kv(pairs) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of pairs) dl.append(el("dt", { text: k }), el("dd", { text: v }));
  return dl;
}

function renderReport(c) {
  const r = c.result;
  const a = r.agents || {};
  const q = r.quality, d = r.diagnosis, fin = a.A6_final || {}, safety = a.A5_safety, lesion = a.A3_lesion, ctx = a.A4_context;
  const decision = r.triage.decision;
  const rule = (fin.trace || r.triage.numbers || {}).rule;
  $("intro").hidden = true;
  $("summary").hidden = true;
  $("report").hidden = false;

  $("r-id").textContent = r.image_id;
  $("r-meta").textContent = `${r.filename} · ${(r.elapsed_ms / 1000).toFixed(1)} s · ${d.model}`;
  const dec = $("r-decision");
  dec.className = `verdict-decision ${TONE[decision]}`;
  dec.textContent = CODE[decision];
  $("r-pred").replaceChildren("Prediction ", el("span", { class: "mono", text: d.predicted_class }),
    ` · ${d.class_name} · ensemble p = `, el("span", { class: "mono", text: num(d.confidence) }));
  const fired = (fin.rationale || r.triage.reasons || []).find((s) => /^R[1-4]:/.test(s)) || "";
  $("r-why").textContent = fired;

  // Agent chain: only the deciding agent is inked.
  const decidedBy = DECIDED_BY[rule];
  const agree = new Set((d.members || []).map((m) => m.predicted_class)).size === 1;
  const chain = $("r-chain");
  chain.replaceChildren(
    chainCell("A1", "Quality", q.status, (q.reasons || [])[0] || "", TONE[q.status], decidedBy === "A1"),
    chainCell("A2", "Diagnosis", `${d.predicted_class} ${num(d.confidence, 2)}`,
      d.members && d.members.length ? `${d.members.length} models ${agree ? "agree" : "disagree"}` : "",
      TONE[decision], decidedBy === "A2"),
    chainCell("A3", "Lesion", lesion ? lesion.suspicion_level : "n/a",
      lesion ? `suspicion ${lesion.suspicion_score === null ? "—" : num(lesion.suspicion_score, 2)}` : "agent not loaded", "warn", false),
    chainCell("A4", "Context", ctx ? ctx.risk_indicator : "n/a",
      ctx ? (ctx.missing_fields.length ? `missing: ${ctx.missing_fields.join(", ")}` : "all fields present") : "agent not loaded", "warn", false),
    chainCell("A5", "Safety", safety ? safety.level : "n/a",
      safety ? (safety.triggers.length ? safety.triggers.map(triggerText).join(", ") : "no conflict") : "", TONE[decision], decidedBy === "A5"),
    chainCell("A6", "Coordinator", CODE[decision], rule ? `rule ${rule}` : "", TONE[decision], decidedBy === "A6"));

  $("r-img").src = c.url;
  outlineContour = lesion && lesion.features ? lesion.features.contour : null;
  drawOutline();
  $("r-img-cap").textContent = `Submitted image · age ${c.intake.age || "—"} · ${c.intake.sex || "sex —"} · ${c.intake.site || "site —"}`
      + (lesion ? (outlineContour ? " · A3 segmentation outline in blue" : " · A3 outline unavailable (no reliable segmentation)") : "");
  $("r-cam").hidden = !r.gradcam;
  if (r.gradcam) $("r-cam").src = r.gradcam;
  $("r-cam-cap").textContent = r.gradcam
    ? `Grad-CAM (${r.gradcam_model}) on the crop the model saw: warmer regions raised the score of ${d.predicted_class} most.`
    : "No heatmap available.";

  const sections = $("r-agents");
  sections.replaceChildren();

  // A1
  sections.append(agentSection("A1", "Image quality", q.status,
    list(q.reasons || []),
    table(["Check", "Value", "Warn", "Fail", "Flag"],
      Object.entries(q.checks || {}).map(([k, ch]) => [CHECK_LABEL[k] || k, num(ch.value),
        `${ch.higher_is_worse ? "≥" : "≤"} ${num(ch.warn)}`, `${ch.higher_is_worse ? "≥" : "≤"} ${num(ch.fail)}`,
        tag(ch.flag.toUpperCase(), TONE[ch.flag])]), [1, 2, 3])));

  // A2
  const probRows = d.ranked.map((row) => {
    const bar = el("div", { class: `pbar${row.high_risk ? " risk" : ""}` });
    bar.style.width = `${Math.max(1, Math.round(row.probability * 100))}%`;
    return [`${row.name}`, el("span", { class: "mono", text: row.code }), num(row.probability), bar];
  });
  const probTable = table(["Class", "Code", "p", ""], probRows, [2]);
  probTable.querySelectorAll("tbody tr td:last-child").forEach((td) => td.classList.add("bar-cell"));
  const conf = a.A2_conformal, stab = a.A2_stability, unc = a.A2_uncertainty, ev = a.evidence_fusion;
  sections.append(agentSection("A2", "Diagnosis", null,
    kv([["Prediction", `${d.predicted_class} · ${d.class_name}`], ["Probability", num(d.confidence)],
      ["Top-2 margin", num(d.margin)], ["Ensemble", d.model],
      ...(conf ? [[`${Math.round(conf.coverage_target * 100)}% conformal set`, `{${conf.set.join(", ")}}`]] : []),
      ...(stab ? [["Stability", stab.stable ? "stable under all perturbations" : `switches under ${stab.switched_under.join(", ")}`]] : []),
      ...(unc ? [["Uncertainty (nats)", `total ${num(unc.total)} = aleatoric ${num(unc.aleatoric)} + epistemic ${num(unc.epistemic)}`]] : [])]),
    probTable,
    table(["Model", "Top class", "p"], (d.members || []).map((m) => [m.model, el("span", { class: "mono", text: m.predicted_class }), num(m.confidence)]), [2])));

  // A3
  sections.append(agentSection("A3", "Lesion analysis", lesion ? lesion.suspicion_level : null,
    ...(lesion
      ? [kv(Object.entries(lesion.features || {}).filter(([k]) => k !== "contour")
          .map(([k, v]) => [k.replace(/_/g, " "), COUNT_FEATURES.has(k) && typeof v === "number" ? String(Math.round(v)) : num(v)])),
        lesion.reliability_flags.length ? el("div", { class: "flag-list" }, ...lesion.reliability_flags.map((f) => tag(f, "warn"))) : null,
        list((lesion.reasons || []).map((t) => t.replace(/_/g, " ")))]
      : [el("p", { class: "unavailable", text: "Lesion analysis agent not loaded in this build." })])));

  // A4
  sections.append(agentSection("A4", "Context", ctx ? ctx.risk_indicator : null,
    ...(ctx
      ? [kv([["Age", ctx.age ?? "missing"], ["Sex", ctx.sex ?? "missing"], ["Site", ctx.localization ?? "missing"],
          ["Context risk", ctx.risk_score === null ? "—" : num(ctx.risk_score)]]),
        ctx.missing_fields.length ? el("div", { class: "flag-list" }, ...ctx.missing_fields.map((f) => tag(`missing ${f}`, "warn"))) : null,
        list(ctx.evidence || [])]
      : [el("p", { class: "unavailable", text: "Context agent not loaded in this build." })])));

  // A5
  const agreement = ev
    ? [el("p", { text: "Evidence concordance (Dempster–Shafer fusion of A2, A3, A4; reliability = 2·AUC − 1 on eval):" }),
      kv([["Concordance", num(ev.concordance)], ["Belief high-risk", num(ev.belief_high_risk)],
        ["Plausibility high-risk", num(ev.plausibility_high_risk)], ["Ignorance", num(ev.ignorance)]]),
      table(["Agents", "Conflict K"], Object.entries(ev.pairwise_conflict || {}).map(([k, v]) => [k, num(v)]), [1])]
    : [];
  sections.append(agentSection("A5", "Safety review", safety ? safety.level : null,
    ...(safety
      ? [safety.triggers.length ? el("div", { class: "flag-list" }, ...safety.triggers.map((t) => {
          const node = tag(triggerText(t), safety.veto && !CAUTION_ONLY.has(t) ? "bad" : "warn");
          node.title = t;
          return node;
        })) : null,
        list((safety.justification || []).map(withLabels))]
      : []),
    ...agreement));

  // A6
  const rejected = (fin.trace && fin.trace.rejected) || {};
  sections.append(agentSection("A6", "Coordinator decision", CODE[decision],
    list((fin.rationale || r.triage.reasons || []).filter((s) => !s.startsWith("Not chosen")).map(withLabels), true),
    Object.keys(rejected).length
      ? table(["Not chosen", "Why"], Object.entries(rejected).map(([k, v]) => [tag(CODE[k], TONE[k]), v]))
      : null,
    el("p", { class: "hint", text: `Submission row: ${r.csv_row ? `${r.csv_row.image_id}, ${r.csv_row.prediction}, ${r.csv_row.decision}` : "—"}` }),
    r.audit ? el("p", { class: "hint mono audit-line", text: `Audit entry #${r.audit.seq} · hash ${r.audit.hash.slice(0, 16)}… · prev ${r.audit.prev.slice(0, 16)}… · system ${(r.audit.system_sha256 || "").slice(0, 12)}…` }) : null));

  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ---------- A3 outline overlay (#75) ----------
// The contour arrives normalized to the original image; the figure displays
// it with object-fit: cover in a 4:3 box, so the points are mapped into the
// cover-cropped space from the natural aspect ratio. Until the image loads
// (natural size unknown) the raw points are drawn and the load event redraws
// them exactly. SVG attributes are set with setAttribute (CSP: no inline
// style attributes anywhere).
let outlineContour = null;
function drawOutline() {
  const svg = $("r-outline"), line = $("r-outline-line"), img = $("r-img");
  const show = !!(outlineContour && outlineContour.length >= 3 && $("outline-toggle").checked);
  svg.hidden = !show;
  if (!show) return;
  let pts = outlineContour;
  const nw = img.naturalWidth, nh = img.naturalHeight, box = 4 / 3;
  if (nw && nh) {
    const ar = nw / nh;
    if (ar > box) { const f = box / ar, off = (1 - f) / 2; pts = pts.map(([x, y]) => [(x - off) / f, y]); }
    else if (ar < box) { const f = ar / box, off = (1 - f) / 2; pts = pts.map(([x, y]) => [x, (y - off) / f]); }
  }
  line.setAttribute("points", pts.map(([x, y]) => `${x},${y}`).join(" "));
}
$("outline-toggle").addEventListener("change", drawOutline);
$("r-img").addEventListener("load", drawOutline);

// ---------- batch intake (issue #83) ----------
// Many images, one at a time through the same /api/analyze as a single
// case. The case_id is the file stem; age/sex/site come from the optional
// metadata CSV row with that image_id. Results land in the same worklist.
let batchRunning = false;
let batchCancel = false;

function parseCsv(text) {
  // Small CSV reader (quotes, escaped quotes, CRLF) for the metadata file.
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else quoted = false;
      } else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else field += ch;
  }
  row.push(field);
  if (row.length > 1 || row[0] !== "") rows.push(row);
  return rows;
}

function metadataById(text) {
  const rows = parseCsv(text);
  const head = (rows[0] || []).map((h) => h.trim().toLowerCase());
  const col = (name, aliases) => {
    const idx = head.findIndex((h) => aliases.includes(h));
    return idx === -1 ? null : idx;
  };
  const idC = col("image_id", ["image_id", "image", "id"]);
  const ageC = col("age", ["age", "age_approx", "patient_age"]);
  const sexC = col("sex", ["sex", "gender"]);
  const siteC = col("localization", ["localization", "site", "location", "anatom_site_general", "anatom_site", "body_site"]);
  const map = new Map();
  if (idC === null) return map;
  for (const r of rows.slice(1)) {
    const id = (r[idC] || "").trim();
    if (id) map.set(id, {
      age: ageC === null ? "" : (r[ageC] || "").trim(),
      sex: sexC === null ? "" : (r[sexC] || "").trim(),
      localization: siteC === null ? "" : (r[siteC] || "").trim(),
    });
  }
  return map;
}

function syncBatchBtn() { $("batch-btn").disabled = batchRunning || !$("batch-files").files.length; }
$("batch-files").addEventListener("change", syncBatchBtn);

$("batch-cancel").addEventListener("click", () => { batchCancel = true; });

$("batch-btn").addEventListener("click", async () => {
  if (batchRunning) return;
  const picked = [...$("batch-files").files];
  if (!picked.length) return;
  let meta = new Map();
  const metaFile = $("batch-meta").files[0];
  if (metaFile) {
    try { meta = metadataById(await metaFile.text()); }
    catch { meta = new Map(); }
  }
  // One entry per file stem: later duplicates of the same case are skipped
  // loudly, never silently overwritten.
  const seen = new Set();
  const queue = [];
  const skipped = [];
  for (const f of picked) {
    const stem = f.name.replace(/\.[^.]+$/, "");
    if (seen.has(stem)) { skipped.push(`${f.name} (duplicate case ${stem})`); continue; }
    seen.add(stem);
    if (!ACCEPTED.includes(f.type)) { skipped.push(`${f.name} (unsupported type)`); continue; }
    if (f.size > MAX_UPLOAD_BYTES) { skipped.push(`${f.name} (larger than 15 MB)`); continue; }
    if (f.size === 0) { skipped.push(`${f.name} (empty file)`); continue; }
    queue.push({ f, stem });
  }
  batchRunning = true;
  batchCancel = false;
  syncBatchBtn();
  $("batch-cancel").disabled = false;
  $("batch-error").hidden = true;
  const progress = $("batch-progress");
  progress.hidden = false;
  const t0 = performance.now();
  let done = 0, failed = 0;
  for (const { f, stem } of queue) {
    if (batchCancel) break;
    const m = meta.get(stem) || { age: "", sex: "", localization: "" };
    const body = new FormData();
    body.append("file", f);
    body.append("case_id", stem);
    body.append("age", m.age);
    body.append("sex", m.sex);
    body.append("localization", m.localization);
    try {
      const res = await fetch("/api/analyze", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      cases.push({ id: crypto.randomUUID(), ts: Date.now(), url: URL.createObjectURL(f), result: data,
        intake: { age: m.age, sex: m.sex, site: m.localization } });
      renderWorklist();
      refreshAudit();
    } catch {
      failed++;
      skipped.push(`${f.name} (analysis failed)`);
    }
    done++;
    const secs = (performance.now() - t0) / 1000;
    const per = secs / done;
    const eta = Math.max(0, Math.round(per * (queue.length - done) / 60));
    progress.textContent = `${done} / ${queue.length} · ${per.toFixed(1)} s/image · ETA ${eta} min`;
  }
  const parts = [`Batch finished: ${done - failed} of ${queue.length} analysed.`];
  if (batchCancel) parts.push("Cancelled — remaining images were not run.");
  if (skipped.length) parts.push(`Skipped: ${skipped.join("; ")}`);
  progress.textContent = parts.join(" ");
  if (skipped.length) {
    $("batch-error").textContent = skipped.join("; ");
    $("batch-error").hidden = false;
  }
  batchRunning = false;
  $("batch-cancel").disabled = true;
  syncBatchBtn();
  syncWorklistActions();
});

// ---------- worklist export + summary (issue #83) ----------
function worklistCsv() {
  // The organizers' upload format: predicted_label, and AUTO-TRIAGE / RE-IMAGE spelled with a hyphen.
  const rows = ["image_id,predicted_label,decision"];
  const official = { AUTO_TRIAGE: "AUTO-TRIAGE", REFER: "REFER", RE_IMAGE: "RE-IMAGE" };
  for (const c of cases) {
    const r = c.result.csv_row;
    if (r) rows.push(`${r.image_id},${r.prediction},${official[r.decision] || r.decision}`);
  }
  return rows.join("\n") + "\n";
}

function syncWorklistActions() {
  const has = cases.some((c) => c.result.csv_row);
  $("export-csv-btn").disabled = !has;
  $("worklist-summary-btn").disabled = !has;
}

$("export-csv-btn").addEventListener("click", () => {
  const a = el("a", { href: URL.createObjectURL(new Blob([worklistCsv()], { type: "text/csv" })),
    download: "submission.csv" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

$("worklist-summary-btn").addEventListener("click", async () => {
  const body = new FormData();
  body.append("submission", new Blob([worklistCsv()], { type: "text/csv" }), "submission.csv");
  try {
    const res = await fetch("/api/run-summary", { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `The server could not summarize this worklist (HTTP ${res.status}).`);
    renderSummary(data, "worklist submission.csv", null);
  } catch (err) {
    showToast(err instanceof TypeError ? "Could not reach the server." : err.message);
  }
});

$("export-btn").addEventListener("click", () => {
  const c = cases.find((x) => x.id === current);
  if (!c) return;
  const report = { ...c.result, intake: c.intake };
  delete report.gradcam;
  const a = el("a", { href: URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" })),
    download: `${c.result.image_id}_dermaguard.json` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// ---------- run summary (the Day 2 demo numbers for a whole submission) ----------
const CSV_TONE = { AUTO_TRIAGE: "ok", REFER: "warn", RE_IMAGE: "bad" };

function syncSummaryBtn() { $("summary-btn").disabled = !$("sub-file").files.length; }
for (const ev of ["change", "input"]) $("sub-file").addEventListener(ev, syncSummaryBtn);

$("summary-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const sub = $("sub-file").files[0], lab = $("lab-file").files[0];
  if (!sub) return;
  const body = new FormData();
  body.append("submission", sub);
  if (lab) body.append("labels", lab);
  $("summary-btn").disabled = true;
  $("summary-error").hidden = true;
  try {
    const res = await fetch("/api/run-summary", { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `The server could not read this file (HTTP ${res.status}).`);
    renderSummary(data, sub.name, lab ? lab.name : null);
  } catch (err) {
    $("summary-error").textContent = err instanceof TypeError ? "Could not reach the server." : err.message;
    $("summary-error").hidden = false;
  } finally {
    syncSummaryBtn();
  }
});

function stat(label, value, note, tone) {
  return el("div", { class: `stat${tone ? ` s-${tone}` : ""}` },
    el("div", { class: "stat-label", text: label }),
    el("div", { class: "stat-value", text: value }),
    el("div", { class: "stat-note", text: note || "" }));
}

function renderSummary(s, subName, labName) {
  current = null;
  renderWorklist();
  $("intro").hidden = true;
  $("report").hidden = true;
  $("summary").hidden = false;
  const dec = s.decisions;
  $("s-meta").textContent = `${subName}${labName ? ` · labels ${labName}` : " · no labels"} · ${s.n} cases`;

  const stats = [
    stat("Cases", String(s.n), s.valid ? "format valid" : `${s.n_problems} format problems`, s.valid ? null : "bad"),
    stat("AUTO_TRIAGE", String(dec.AUTO_TRIAGE),
      s.labelled ? `correct ${s.auto_triage.correct} · incorrect ${s.auto_triage.incorrect}` : "no labels: correctness unknown", "ok"),
    stat("REFER", String(dec.REFER), "sent to a clinician", "warn"),
    stat("RE_IMAGE", String(dec.RE_IMAGE), "image quality FAIL", "bad"),
  ];
  if (s.labelled) {
    stats.push(stat("Accuracy", num(s.accuracy, 4), "on prediction, every case"),
      stat("Macro F1", num(s.macro_f1, 4), "7 classes, unweighted"),
      stat("High-risk auto-triaged", `${s.high_risk_auto_triaged} / ${s.n_high_risk}`, "true mel, bcc, akiec",
        s.high_risk_auto_triaged ? "bad" : "ok"));
  } else {
    stats.push(stat("High-risk predicted, auto", String(s.high_risk_predicted_auto), "prediction mel, bcc or akiec",
      s.high_risk_predicted_auto ? "bad" : "ok"));
  }
  $("s-stats").replaceChildren(...stats);

  const body = $("s-body");
  body.replaceChildren();
  body.append(agentSection("1", "Format check", s.valid ? "PASS" : "FAIL",
    s.valid ? el("p", { text: "Header is exactly image_id,predicted_label,decision; ids are unique; every label is one of the 7 class codes and every decision is AUTO-TRIAGE, REFER or RE-IMAGE." })
      : list(s.problems)));

  if (s.labelled) {
    const cm = table(["True ↓  Pred →", ...s.classes, "n"],
      s.confusion_matrix.map((row, i) => [el("span", { class: "mono", text: s.classes[i] }), ...row, row.reduce((a, b) => a + b, 0)]),
      s.classes.map((_, j) => j + 1).concat(s.classes.length + 1));
    cm.classList.add("matrix");
    cm.querySelectorAll("tbody tr").forEach((tr, i) => tr.querySelectorAll("td").forEach((td, j) => {
      if (j === i + 1) td.classList.add("diag");
      else if (j > 0 && j <= s.classes.length && td.textContent === "0") td.classList.add("zero");
    }));
    body.append(agentSection("2", "Confusion matrix", null,
      el("p", { text: "Rows are the true class, columns the prediction. The diagonal is correct." }), cm));
    body.append(agentSection("3", "Class-wise errors", null,
      table(["Class", "Support", "Errors", "Recall", "Most confused with"],
        s.classes.map((c) => {
          const e = s.per_class_errors[c];
          return [el("span", { class: "mono", text: c }), e.support, e.errors, e.recall === null ? "—" : num(e.recall, 4), e.top_confusion || "—"];
        }), [1, 2, 3])));
  }

  body.append(agentSection(s.labelled ? "4" : "2", "Predictions by decision", null,
    table(["Prediction", "AUTO_TRIAGE", "REFER", "RE_IMAGE"],
      s.classes.map((c) => [el("span", { class: "mono", text: c }),
        ...["AUTO_TRIAGE", "REFER", "RE_IMAGE"].map((d) => s.predictions_by_decision[d][c] || 0)]), [1, 2, 3]),
    el("p", { class: "hint", text: "Scoring follows the Day 2 brief: accuracy and macro F1 are computed on the prediction for every case; REFER and RE_IMAGE are counted and inspected, not scored as correct." })));
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ---------- status, theme, privacy ----------
async function refreshStatus() {
  const s = $("status");
  try {
    const h = await (await fetch("/api/health")).json();
    s.hidden = false;
    if (!h.agents_loaded) { s.dataset.state = "down"; s.textContent = "agents loading"; return; }
    const info = await (await fetch("/api/info")).json();
    const n = Object.values(info.agents_available || {}).filter(Boolean).length || 6;
    delete s.dataset.state;
    s.textContent = `${n}/6 agents · ${info.models.length} models`;
    refreshAudit();
  } catch {
    s.hidden = false;
    s.dataset.state = "down";
    s.textContent = "server unreachable";
  }
}
refreshStatus();

// The audit chain is re-verified by the server (every hash and link) after each case.
async function refreshAudit() {
  try {
    const a = await (await fetch("/api/audit")).json();
    const node = $("audit-status");
    node.hidden = !a.enabled;
    if (!a.enabled) return;
    node.dataset.state = a.ok ? "" : "down";
    node.textContent = a.ok ? `audit chain intact · ${plural(a.n, "entry", "entries")}` : `audit chain BROKEN at entry ${a.first_bad}`;
    node.title = `head ${a.head}
Merkle root ${a.merkle_root}`;
  } catch { /* the status bar already shows an unreachable server */ }
}

const themeBtn = $("theme-btn");
const THEMES = ["system", "light", "dark"];
function applyTheme(t) {
  if (t === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
  themeBtn.textContent = `Theme: ${t}`;
  themeBtn.dataset.choice = t;
}
applyTheme(document.documentElement.dataset.theme || "system");
themeBtn.addEventListener("click", () => {
  const next = THEMES[(THEMES.indexOf(themeBtn.dataset.choice) + 1) % THEMES.length];
  applyTheme(next);
  try { next === "system" ? localStorage.removeItem("theme") : localStorage.setItem("theme", next); } catch { /* not remembered */ }
});

const privacy = $("privacy-dialog");
$("privacy-btn").addEventListener("click", () => privacy.showModal());
privacy.addEventListener("click", (e) => { if (e.target === privacy) privacy.close(); });

// ---------- capacity planner (GET /api/operating-curve) ----------
// Planning only: the readouts come from the eval risk-coverage curve and never change the deployed
// policy. The SVG is built with createElementNS + setAttribute (no inline style, no chart library).
const SVGNS = "http://www.w3.org/2000/svg";
let curve = null;

function svgEl(name, attrs = {}, text) {
  const node = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== undefined) node.textContent = text;
  return node;
}
const referRate = (p) => (typeof p.refer_rate === "number" ? p.refer_rate : 1 - p.coverage);
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const perThousand = (v) => (typeof v === "number" ? String(Math.round(v * 1000)) : "—");

// The safest point that fits the capacity: the most referrals that stay within it.
function pickPoint(cap) {
  const pts = curve.points;
  const fits = pts.filter((p) => referRate(p) <= cap + 1e-9);
  if (!fits.length) return { p: pts.reduce((a, b) => (referRate(b) < referRate(a) ? b : a)), fits: false };
  const best = fits.reduce((a, b) => (referRate(b) > referRate(a) ||
    (referRate(b) === referRate(a) && (b.selective_risk ?? 1) < (a.selective_risk ?? 1)) ? b : a));
  return { p: best, fits: true };
}

function drawCurve(chosen) {
  const svg = $("planner-svg");
  svg.replaceChildren(svgEl("title", { id: "planner-svg-title" }, "Risk-coverage curve"));
  const W = 360, H = 200, L = 44, R = 12, T = 12, B = 32;
  const pts = curve.points.filter((p) => typeof p.selective_risk === "number").sort((a, b) => a.coverage - b.coverage);
  if (!pts.length) return;
  const target = 1 - (curve.deployed.target_auto_accuracy ?? 0.97);
  const xs = pts.map((p) => p.coverage);
  const x0 = Math.max(0, Math.min(...xs) - 0.02), x1 = Math.min(1, Math.max(...xs) + 0.02);
  const y1 = Math.max(target, ...pts.map((p) => p.selective_risk)) * 1.15 || 0.05;
  const sx = (v) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (v) => H - B - (v / y1) * (H - T - B);
  svg.append(svgEl("line", { class: "pc-axis", x1: L, y1: H - B, x2: W - R, y2: H - B }),
    svgEl("line", { class: "pc-axis", x1: L, y1: T, x2: L, y2: H - B }),
    svgEl("line", { class: "pc-target", x1: L, y1: sy(target), x2: W - R, y2: sy(target) }),
    svgEl("polyline", { class: "pc-line", points: pts.map((p) => `${sx(p.coverage)},${sy(p.selective_risk)}`).join(" ") }));
  for (const p of pts) svg.append(svgEl("circle", { class: "pc-pt", cx: sx(p.coverage), cy: sy(p.selective_risk), r: 1.8 }));
  const dep = curve.deployed.point;
  if (typeof dep.selective_risk === "number")
    svg.append(svgEl("circle", { class: "pc-deployed", cx: sx(dep.coverage), cy: sy(dep.selective_risk), r: 6 }));
  if (typeof chosen.selective_risk === "number")
    svg.append(svgEl("circle", { class: "pc-chosen", cx: sx(chosen.coverage), cy: sy(chosen.selective_risk), r: 4 }));
  svg.append(svgEl("text", { class: "pc-label", x: L, y: H - 8 }, `AUTO_TRIAGE share ${pct(x0)}`),
    svgEl("text", { class: "pc-label", x: W - R, y: H - 8, "text-anchor": "end" }, pct(x1)),
    svgEl("text", { class: "pc-label", x: 4, y: T + 8 }, `err ${pct(y1)}`),
    svgEl("text", { class: "pc-label", x: 4, y: H - B }, "0%"));
}

function renderPlanner() {
  const cap = Number($("cap-range").value) / 100;
  $("cap-out").textContent = `${Math.round(cap * 100)}%`;
  const { p, fits } = pickPoint(cap);
  const risk = typeof p.selective_risk === "number" ? p.selective_risk : null;
  const target = curve.deployed.target_auto_accuracy;
  const hr = typeof p.auto_high_risk === "number" && p.n ? p.auto_high_risk / p.n : null;
  $("planner-warn").hidden = fits;
  $("planner-warn").textContent = fits ? "" :
    `Even with the low-confidence veto off, ${pct(referRate(p))} of cases leave AUTO_TRIAGE; showing that point.`;
  $("planner-stats").replaceChildren(
    stat("AUTO_TRIAGE", pct(p.coverage), `not auto: ${pct(referRate(p))}`),
    stat("AUTO ACCURACY", risk === null ? "—" : (1 - risk).toFixed(3), `declared target ≥ ${target ?? "—"}`,
      risk === null || target == null ? null : 1 - risk >= target ? "ok" : "warn"),
    stat("WRONG AUTO / 1,000", risk === null ? "—" : perThousand(p.coverage * risk), "per 1,000 patients screened"),
    stat("HIGH-RISK IN AUTO / 1,000", perThousand(hr), hr === null ? "column not in this curve file" : "mel, bcc or akiec auto-triaged"));
  drawCurve(p);
}

async function loadPlanner() {
  try {
    const res = await fetch("/api/operating-curve");
    if (!res.ok) return;  // no curve on this server: the dashboard works without the planner
    curve = await res.json();
    if (!curve.points || !curve.points.length) return;
    $("planner-note").textContent = curve.note;
    $("cap-range").value = String(Math.round(referRate(curve.deployed.point) * 100));
    $("planner").hidden = false;
    renderPlanner();
  } catch { /* planner is optional */ }
}
$("cap-range").addEventListener("input", () => curve && renderPlanner());
loadPlanner();

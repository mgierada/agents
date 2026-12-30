// ---- Regression (cleanup regress) -----------------------------------------------------
// A suite's entries (model variants run by highfive-models), pickup + judged metrics and its
// images. An image opens in the detection-eval view as run rg.<suite>.<stem>.
const REG = {
  suite: null, config: null, info: null, report: null, order: [], shown: 0, statusFilter: null,
  timer: null, poll: null, ready: null, wasRunning: false, reportAt: 0,
  thr: {},  // thr: score threshold per model kind the user set (URL ?t=); others: server default
  sel: -1, rows: [], lastStem: null
};  // keyboard-highlighted card, rows shown, image last opened
const REG_PAGE = 120;
const REG_REPORT_EVERY_MS = 10000;  // report reload while a review runs
// What each image status means for the chosen pair (reference → target entry); "the brand" is
// the image's target brand from the suite CSV, "names" = among the entry's labels >= threshold.
const REG_STATUS_HINTS = {
  improved: (r, t) => `${t} names the brand, ${r} does not`,
  regressed: (r, t) => `${r} names the brand, ${t} does not`,
  incorrect: (r, t) => `neither names the brand; ${t} names other brands`,
  no_change: (r, t) => `both ${r} and ${t} name the brand`,
  "no-detection": (r, t) => `${t} names no brand at all (and ${r} misses it or names nothing)`,
};
const statusHint = (s) => REG_STATUS_HINTS[s]?.(D$("r-ref").value || "reference", D$("r-tgt").value || "target") || s;
// Model spec fields of the New entry form: [key, type] (list = choices).
const SPEC_FIELDS = [
  ["model_kind", ["yolov8", "rfdetr"]], ["confidence_threshold", "number"], ["brand_agnostic", "bool"],
  ["num_classes", "int"], ["identify_logos", "bool"], ["use_db", "bool"], ["gallery_dir", "text"],
  ["knn_k", "int"], ["min_vote_share", "number"], ["min_similarity", "number"],
  ["gallery_min_side_px", "int"], ["gallery_exclude_suspects", "bool"], ["rank_by", ["detector", "detector_x_vote"]],
];
const regRun = (stem) => `rg.${REG.suite}.${stem}`;
const regUsd = (x) => x == null ? "unpriced" : `$${x.toFixed(x < 1 ? 4 : 2)}`;

async function regApi(path, params = {}, body = null) {
  return detApi(path, {det_run: null, suite: REG.suite, ...params}, body);
}

// Once per page.
function initReg() {
  REG.ready ||= (async () => {
    REG.config = await regApi("/api/reg/config", {suite: null});
    D$("r-suite").innerHTML = REG.config.suites.map((x) =>
      `<option value="${dEsc(x.name)}" ${x.available ? "" : "disabled"}>${dEsc(x.name)}${x.available ? "" : " (no CSV)"}</option>`).join("");
    // Stay on the subtab shown (Runs or Cost) for the other suite.
    D$("r-suite").onchange = () => {
      const cost = !$("tab-reg-cost").classList.contains("hidden");
      location.hash = `#/reg/${encodeURIComponent(D$("r-suite").value)}${cost ? "/cost" : ""}`;
    };
    D$("r-judge").onchange = scheduleReport;
    // The delete button of an entry row: before the row's click (which opens the log).
    D$("r-entries").addEventListener("click", (e) => {
      const button = e.target.closest("[data-remove]");
      if (!button) return;
      e.stopPropagation();
      removeEntry(button.dataset.remove);
    }, true);
    for (const id of ["r-ref", "r-tgt"]) D$(id).onchange = () => {saveRegPair(); scheduleReport();};
    D$("r-swap").onclick = () => {
      [D$("r-ref").value, D$("r-tgt").value] = [D$("r-tgt").value, D$("r-ref").value];
      saveRegPair(); scheduleReport();
    };
    for (const id of ["r-q", "r-missed", "r-judged", "r-sort", "r-pending"]) D$(id).oninput = () => renderRegImages(true);
    D$("r-more").onclick = () => renderRegImages(false);
    // A card opened by mouse is highlighted on the way back too.
    D$("r-grid").addEventListener("click", (e) => {
      const cards = [...D$("r-grid").querySelectorAll(".reg-run")], i = cards.indexOf(e.target.closest(".reg-run"));
      if (i >= 0) {REG.sel = i; REG.lastStem = REG.rows[i]?.stem ?? null;}
    }, true);
    D$("r-review").onclick = () => startRegReview({objects: true});
    D$("r-sweep").onclick = () => startRegReview({objects: false, sweep: true});
    D$("r-cancel").onclick = cancelPredict;
    D$("r-new").onclick = openNewEntry;
    D$("r-vlm").onchange = () => {
      D$("r-vlm-other").classList.toggle("hidden", D$("r-vlm").value !== OTHER_JUDGE);
      loadRegPlan();
    };
    D$("r-vlm-other").onchange = loadRegPlan;
    for (const id of ["r-rejudge", "r-resweep"]) D$(id).onchange = loadRegPlan;
  })();
  return REG.ready;
}

// Options of a select, keeping the current value when still offered, else `fallback`.
function fillOptions(el, values, empty, fallback = "") {
  const keep = el.value;
  el.innerHTML = (empty != null ? `<option value="">${dEsc(empty)}</option>` : "") +
    values.map((v) => `<option value="${dEsc(v)}">${dEsc(v)}</option>`).join("");
  el.value = values.includes(keep) ? keep : fallback;
}

async function openSuite(name) {
  if (!name) throw new Error("No regression suite available: check --highfive-dir.");
  if (REG.suite !== name) {REG.statusFilter = null; REG.report = null;}
  REG.suite = name; D$("r-suite").value = name;
  await loadSuite();
  await loadReport();
  loadRegPlan();
  watchRegJob();
}

// What Run judge / Sweep would do now with the chosen VLM and toggles, on their buttons.
async function loadRegPlan() {
  const judge = regVlm(), seq = REG.planSeq = (REG.planSeq || 0) + 1;
  if (!judge) return;
  const p = await regApi("/api/reg/plan", {
    judge, rejudge: D$("r-rejudge").checked ? 1 : 0,
    resweep: D$("r-resweep").checked ? 1 : 0
  }).catch(() => null);
  if (!p || seq !== REG.planSeq) return;  // a newer request (toggle, VLM, suite) was sent
  REG.plan = p;
  D$("r-review").textContent = `Run judge (${p.objects} object${p.objects === 1 ? "" : "s"}` +
    `${p.objects ? ` on ${p.object_images} image${p.object_images === 1 ? "" : "s"}` : ""})`;
  D$("r-sweep").textContent = `Sweep ${p.sweeps} image${p.sweeps === 1 ? "" : "s"}` +
    (p.swept_by_others ? ` · ${p.swept_by_others} swept by another VLM` : "");
  D$("r-sweep").title = `${p.swept}/${p.images} images already swept by ${p.judge}` +
    (p.swept_by_others ? `; ${p.swept_by_others} swept only by another VLM (a sweep counts for the VLM that made it: pick that VLM to skip them)` : "") +
    `${D$("r-resweep").checked ? " (re-sweep: all of them again)" : ": skipped (tick re-sweep to sweep them again)"}. ` +
    "Logos outside every box count as FN for every entry until rejected.";
  D$("r-review").title = `${p.calls} call${p.calls === 1 ? "" : "s"} (crops of many images each). ` +
    (D$("r-rejudge").checked ? `Re-judge: every object again, also on the ${p.swept} image(s) ${p.judge} already swept.`
      : `The ${p.swept} image(s) ${p.judge} already swept are skipped (tick re-judge to include them).`);
  const running = REG.running;
  D$("r-review").disabled = running || !p.objects;
  D$("r-sweep").disabled = running || !p.sweeps;
}

async function loadSuite() {
  REG.info = await withLoading(regApi("/api/reg/suite"), "Loading suite…");
  const done = REG.info.entries.filter((e) => e.status === "done").map((e) => e.alias);
  const saved = regPair();
  const pick = (alias, fallback) => done.includes(alias) ? alias : fallback;
  fillOptions(D$("r-ref"), done, "—", pick(saved.reference, done.length > 1 ? done[0] : ""));
  fillOptions(D$("r-tgt"), done, "—", pick(saved.target, done.length > 1 ? done[done.length - 1] : ""));
  fillOptions(D$("r-missed"), done, "any entry / off");
  fillOptions(D$("r-judge"), REG.info.judges_used, "judge with most verdicts");
  const vlms = [...new Set([...REG.config.judges, ...REG.info.judges_used])], keep = D$("r-vlm").value;
  D$("r-vlm").innerHTML = vlms.map((j) => `<option value="${dEsc(j)}">${dEsc(j)}${j === REG.config.default_judge ? " (default)" : ""}</option>`).join("") +
    `<option value="${OTHER_JUDGE}">other…</option>`;
  D$("r-vlm").value = keep && [...D$("r-vlm").options].some((o) => o.value === keep) ? keep : REG.config.default_judge;
  renderEntries();
  regApi("/api/reg/spend").then((s) => {D$("r-spend").textContent = `judge spend ≈ ${regUsd(s.run_usd)}`;}).catch(() => { });
}

function renderEntries() {
  const rows = REG.info.entries.map((e) => ({
    ...e, kind: e.spec.model_kind, conf: e.spec.confidence_threshold, uri: e.spec.mlflow_model_uri,
    id: e.spec.identify_logos ? `${e.spec.use_db ? "db" : "npy"} · ${e.spec.rank_by}` : "–",
    created: (e.created_at || "").replace("T", " ").slice(0, 16),
  }));
  detTable(D$("r-entries"), rows, [
    "alias",
    {
      key: "status", label: "status", html: (r) => dEsc(r.status) + (r.status === "predicting" ? ` <span class="help">${r.n_predicted}/${r.n_images}</span>` : "") +
        (r.error ? ` <span class="err" title="${dEsc(r.error)}">!</span>` : "")
    },
    {key: "model_id", label: "model id", html: (r) => `<span title="${dEsc(r.model_id)}">${dEsc((r.model_id || "").slice(0, 8))}</span>`},
    "kind", "conf", {key: "id", label: "identification"},
    {key: "uri", label: "mlflow uri", html: (r) => `<span class="det-mid" style="max-width:360px;display:inline-block" title="${dEsc(r.uri)}">${dEsc(r.uri)}</span>`},
    "created",
    {key: "remove", label: "", html: (r) => `<button class="plain" data-remove="${dEsc(r.alias)}" title="Delete this entry and all its results">🗑</button>`},
  ], (row) => showEntryLog(row.alias));
}

// Delete an entry with everything it produced (after a confirm naming what goes).
async function removeEntry(alias) {
  const entry = REG.info.entries.find((e) => e.alias === alias);
  if (!confirm(`Delete entry ${alias} of ${REG.suite}?\n\nThis removes its predictions, its boxes in every image, and the objects only it ` +
    `boxed together with their verdicts and your overrides. Verdicts on objects other entries boxed stay.\n\n` +
    `${entry?.spec.mlflow_model_uri || ""}\n\nThis cannot be undone.`)) return;
  try {
    const res = await withLoading(regApi("/api/reg/remove_entry", {}, {alias}), `Deleting ${alias}…`);
    saveRegEntryOrder(regEntryOrder().filter((a) => a !== alias));
    await loadSuite(); await loadReport(); loadRegPlan();
    alert(`Deleted ${res.alias}: boxes removed from ${res.images} images, ${res.objects_removed} objects only it boxed.`);
  } catch (err) {alert(err.message);}
}

function scheduleReport() {
  clearTimeout(REG.timer);
  REG.timer = setTimeout(() => loadReport().catch((e) => alert(e.message)), 150);
}

async function loadReport() {
  const suite = REG.suite;
  const report = await withLoading(() => regApi("/api/reg/report", {
    thresholds: thrParam(REG.thr), judge: D$("r-judge").value,
    reference: D$("r-ref").value, target: D$("r-tgt").value
  }), `Loading ${suite} report…`);
  if (suite !== REG.suite) return;
  REG.report = report; REG.reportAt = Date.now();
  thresholdSliders(D$("r-thrs"), report.kind_thresholds, (kind, t) => {
    REG.thr[kind] = t; history.replaceState(null, "", tabHash(currentTab())); scheduleReport();
  });
  renderRegMetrics(); renderRegStatus(); renderRegImages(true);
}

// Column explanations of the regression metrics table (shown on header hover).
const REG_POOLED = "Counts are summed over every image of the suite, then the rate is computed.";
const OUTCOME_SHARE = "\n% = share of this entry's TP + FP + FN + TN.";
const REG_METRIC_HELP = {
  entry: "Entry: one model variant (MLflow model + settings) predicted over the suite.",
  p_threshold: "Score threshold of this entry: its model kind's slider (View bar). Boxes below it are ignored in every column.",
  p_recall: "Pickup recall: share of images whose target brand is among this entry's labels with score ≥ threshold " +
    "(generic 'logo' dropped). At threshold 0 this is highfive's regression recall. No judge needed.",
  p_top_recall: "Top recall: share of images where the target brand is this entry's top-ranked label " +
    "(rank = detector score, or detector × vote share with rank_by detector_x_vote).",
  p_mean_rank: "Mean rank: average position of the target brand among this entry's ranked labels, over the images where it was picked up. " +
    "1 = always first; lower is better.",
  p_labels_per_image: "Labels per image: distinct brands this entry names per image at score ≥ threshold. " +
    "More labels make pickup easier but mean more noise to check.",
  j_tp: "Detection TP: objects the judge called a logo that this entry boxed at score ≥ threshold." + OUTCOME_SHARE,
  j_fp: "Detection FP: this entry's boxes (score ≥ threshold) on objects the judge called not a logo, " +
    "plus second boxes on an object it already boxed (duplicates)." + OUTCOME_SHARE,
  j_fn: "Detection FN: logos in the pool this entry has no box ≥ threshold on. The pool is every object any entry boxed " +
    "that the judge called a logo, plus logos the sweep found outside every box (not rejected)." + OUTCOME_SHARE,
  j_tn: "Detection TN: judged non-logo candidates (things some entry boxed) this entry has no box ≥ threshold on. " +
    "Background nobody boxed is not counted." + OUTCOME_SHARE,
  j_unjudged: "Objects this entry's counts cannot use yet: the judge has not judged them. Run judge to include them.",
};

// Manual order of the metrics table's entries, per suite, in this browser only.
const ENTRY_ORDER_KEY = () => `cleanup.reg.entryOrder.${REG.suite}`;
function regEntryOrder() {
  try {return JSON.parse(localStorage.getItem(ENTRY_ORDER_KEY()) || "[]");} catch {return [];}
}
function saveRegEntryOrder(entries) {
  try {localStorage.setItem(ENTRY_ORDER_KEY(), JSON.stringify(entries));} catch {/* private mode: order lasts the page */}
  REG.entryOrder = entries;
}
// Rows by `order` (entries not in it keep their report order, after the ordered ones).
function inManualOrder(rows, order) {
  const known = order.length ? order : REG.entryOrder || [];
  const rank = (row) => {const i = known.indexOf(row.entry); return i < 0 ? known.length : i;};
  return rows.map((row, i) => [row, i]).sort(([a, i], [b, j]) => rank(a) - rank(b) || i - j).map(([row]) => row);
}

function renderRegMetrics() {
  const r = REG.report;
  const tile = (k, v, sub = "") => `<div class="tile"><div class="k">${dEsc(k)}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`;
  D$("r-tiles").innerHTML =
    tile("images", r.n_images, `${r.entries.length} finished entr${r.entries.length === 1 ? "y" : "ies"}`) +
    tile("objects judged", `${r.n_judged}/${r.n_objects}`, `judge: ${dEsc(r.judge || "none yet")}`) +
    tile("images swept", `${r.n_swept}/${r.n_images}`, `${r.n_sweep_missed} missed logos · ${r.n_sweep_pending} to review`);
  const byEntry = r.entries.map((entry, i) => ({entry, ...prefixed(r.pickup[i], "p_"), ...prefixed(r.judged[i], "j_")}));
  const rows = inManualOrder(byEntry, regEntryOrder());
  const pct = (k) => ({key: k, label: k, html: (row) => dPct(row[k])});
  // A detection count with its share of the entry's TP + FP + FN + TN.
  const outcomes = (row) => row.j_tp + row.j_fp + row.j_fn + row.j_tn;
  const count = (k, label) => ({
    key: k, label, tip: REG_METRIC_HELP[k],
    html: (row) => `${row[k]} <span class="help">${outcomes(row) ? dPct(row[k] / outcomes(row)) : ""}</span>`
  });
  const judged = (k, label, help) => ({...pct(k), label, tip: `${help}\n\n${REG_POOLED}`});
  detTable(D$("r-metrics"), rows, [
    {key: "entry", label: "entry", tip: REG_METRIC_HELP.entry},
    {key: "p_threshold", label: "score ≥", tip: REG_METRIC_HELP.p_threshold, html: (row) => row.p_threshold.toFixed(2)},
    {...pct("p_recall"), label: "pickup recall", tip: REG_METRIC_HELP.p_recall},
    {...pct("p_top_recall"), label: "top recall", tip: REG_METRIC_HELP.p_top_recall},
    {key: "p_mean_rank", label: "mean rank", tip: REG_METRIC_HELP.p_mean_rank},
    {key: "p_labels_per_image", label: "labels/img", tip: REG_METRIC_HELP.p_labels_per_image},
    judged("j_precision", "det P", METRIC_HELP.precision),
    judged("j_recall", "det R (rel.)", METRIC_HELP.recall),
    judged("j_f1", "F1", METRIC_HELP.f1),
    count("j_tp", "TP"), count("j_fp", "FP"), count("j_fn", "FN"), count("j_tn", "TN"),
    judged("j_id_precision", "ID P", METRIC_HELP.id_precision),
    judged("j_id_recall", "ID R", METRIC_HELP.id_recall),
    judged("j_e2e_recall", "e2e R", METRIC_HELP.e2e_recall),
    {key: "j_unjudged", label: "unjudged", tip: REG_METRIC_HELP.j_unjudged},
  ], null, (moved) => {saveRegEntryOrder(moved.map((row) => row.entry)); renderRegMetrics();});
}

const prefixed = (obj, prefix) => Object.fromEntries(Object.entries(obj || {}).map(([k, v]) => [prefix + k, v]));

// Reference / target entry of the image statuses, per suite, in this browser only.
const PAIR_KEY = () => `cleanup.reg.pair.${REG.suite}`;
function regPair() {
  try {return JSON.parse(localStorage.getItem(PAIR_KEY()) || "{}");} catch {return {};}
}
function saveRegPair() {
  try {localStorage.setItem(PAIR_KEY(), JSON.stringify({reference: D$("r-ref").value, target: D$("r-tgt").value}));} catch {/* private mode */}
}

function renderRegStatus() {
  const counts = REG.report.status_counts || {};
  const ref = D$("r-ref").value, tgt = D$("r-tgt").value;
  D$("r-compare-help").textContent = !ref || !tgt ? "pick both to classify every image (improved / regressed / …)"
    : ref === tgt ? "the same entry twice: every image is no_change"
    : `improved = ${tgt} names the image's target brand and ${ref} does not; regressed = the other way round`;
  if (!Object.keys(counts).length) {
    D$("r-status").innerHTML = "";
    REG.statusFilter = null;
    return;
  }
  D$("r-status").innerHTML = `<span class="rs ${REG.statusFilter ? "" : "on"}" data-s="">all</span> ` +
    Object.entries(counts).map(([s, n]) =>
      `<span class="rs rs-${dEsc(s)} ${REG.statusFilter === s ? "on" : ""}" data-s="${dEsc(s)}" title="${dEsc(statusHint(s))}">${dEsc(s)} ${n}</span>`).join(" ");
  D$("r-status").querySelectorAll(".rs").forEach((el) => el.onclick = () => {
    REG.statusFilter = el.dataset.s || null; renderRegStatus(); renderRegImages(true);
  });
}

function judgedOf(im) {
  const j = im.judged;
  if (!j || (j.n_objects && !j.n_judged)) return "none";
  return j.n_judged < j.n_objects ? "partial" : "done";
}

function renderRegImages(reset) {
  const r = REG.report;
  if (!r) return;
  const q = D$("r-q").value.trim().toLowerCase(), missed = D$("r-missed").value;
  const judged = D$("r-judged").value, sort = D$("r-sort").value, target = r.target || r.entries[r.entries.length - 1];
  const pendingReview = (im) => (im.judged?.n_sweep_pending ?? 0) > 0;
  const nPending = r.images.filter(pendingReview).length;
  D$("r-pending-label").textContent = `sweep to review (${nPending})`;
  const onlyPending = D$("r-pending").checked;
  const rows = r.images.filter((im) =>
    (!REG.statusFilter || im.status === REG.statusFilter) && (!missed || im.ranks[missed] == null) &&
    (!judged || judgedOf(im) === judged) && (!onlyPending || pendingReview(im)) &&
    (!q || [im.stem, ...im.targets, ...Object.values(im.labels).flat()].some((x) => x.toLowerCase().includes(q))));
  const key = {
    objects: (im) => im.judged?.n_objects ?? 0,
    unjudged: (im) => (im.judged?.n_objects ?? 0) - (im.judged?.n_judged ?? 0),
    fn: (im) => im.judged?.counts[target]?.fn ?? 0,
  }[sort];
  if (key) rows.sort((a, b) => key(b) - key(a));
  REG.order = rows.filter((im) => im.judged).map((im) => regRun(im.stem));
  REG.shown = Math.min(rows.length, (reset ? 0 : REG.shown) + REG_PAGE);
  D$("r-count").textContent = `${rows.length} of ${r.images.length} · labels at score ≥ ${thrText(r.kind_thresholds)}`;
  D$("r-grid").innerHTML = rows.slice(0, REG.shown).map((im) => regCard(im, r)).join("") ||
    `<p class="help">${r.entries.length ? "No image matches the filters." : "No finished entry yet: start one with New entry…"}</p>`;
  D$("r-grid").querySelectorAll("[data-frame]").forEach((el) => el.onclick = () => showFrame(el.dataset.frame));
  D$("r-more").classList.toggle("hidden", REG.shown >= rows.length);
  D$("r-more").textContent = `Show more (${rows.length - REG.shown} left)`;
  // Keyboard selection: back from an image, select it; else keep the index when paging.
  REG.rows = rows;
  const back = REG.lastStem ? rows.findIndex((im) => im.stem === REG.lastStem) : -1;
  if (back >= 0 && back < REG.shown) {REG.sel = back; REG.lastStem = null;}
  else if (reset) REG.sel = -1;
  markRegSel(back >= 0);
}

// Arrows / hjkl move a highlight over the image cards (rows follow the grid's wrapping);
// Enter opens the highlighted image.
function markRegSel(scroll = true) {
  const cards = [...D$("r-grid").querySelectorAll(".reg-run")];
  cards.forEach((c, i) => c.classList.toggle("kbd", i === REG.sel));
  if (scroll && cards[REG.sel]) cards[REG.sel].scrollIntoView({block: "nearest"});
}

function regGridColumns() {
  const cards = [...D$("r-grid").querySelectorAll(".reg-run")];
  return Math.max(1, cards.filter((c) => c.offsetTop === cards[0]?.offsetTop).length);
}

function moveRegSel(step) {
  if (!REG.rows?.length) return;
  const next = Math.max(0, Math.min(REG.rows.length - 1, (REG.sel < 0 ? 0 : REG.sel + step)));
  if (next >= REG.shown) {REG.sel = next; renderRegImages(false); REG.sel = next; markRegSel(); return;}
  REG.sel = next; markRegSel();
}

function openRegSel() {
  const card = D$("r-grid").querySelectorAll(".reg-run")[REG.sel];
  if (!card) return;
  REG.lastStem = REG.rows[REG.sel].stem;
  card.click();
}

// Image view of a suite or sample image: previous / next image of its grid's order.
function stepSuiteImage(step) {
  const sample = DET.run.startsWith("sm.");
  const order = sample ? SM.order : REG.order || [], i = order.indexOf(DET.run);
  if (i < 0 || !order[i + step]) return;
  if (!sample) REG.lastStem = order[i + step].split(".").slice(2).join(".");
  location.hash = `#/det/run/${encodeURIComponent(order[i + step])}`;
}

document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || document.querySelector("dialog[open]")) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.target.isContentEditable) return;
  const k = e.key;
  if (currentTab() === "reg") {
    const cols = regGridColumns();
    const step = {ArrowRight: 1, l: 1, ArrowLeft: -1, h: -1, ArrowDown: cols, j: cols, ArrowUp: -cols, k: -cols}[k];
    if (step) {e.preventDefault(); moveRegSel(step);}
    else if (k === "Enter" && REG.sel >= 0) {e.preventDefault(); openRegSel();}
  } else if (currentTab() === "det" && /^(rg|sm)\./.test(DET.run || "")) {
    const step = {ArrowRight: 1, l: 1, ArrowLeft: -1, h: -1}[k];
    if (step) {e.preventDefault(); stepSuiteImage(step);}
  }
});

const regFrameUrl = (stem, kind) => `/reg/${encodeURIComponent(REG.suite)}/${kind}/${encodeURIComponent(stem)}.jpg`;

// A frame of the suite full size (images no entry was added to yet).
function showFrame(stem) {
  const im = REG.report.images.find((x) => x.stem === stem);
  D$("dlg-body").innerHTML = `<h3>${dEsc(stem)}</h3><p>target: <b>${dEsc(im?.targets.join(", ") || "–")}</b> ·
    <span class="help">no entry added yet: boxes and verdicts appear after the first entry</span></p>
    <img src="${regFrameUrl(stem, "image")}" alt="${dEsc(stem)}" style="display:block;max-width:100%;max-height:75vh;margin:auto">`;
  D$("dlg").showModal();
}

function regCard(im, r) {
  const j = im.judged, st = judgedOf(im), run = regRun(im.stem);
  const badge = j ? {none: "not judged", partial: `${j.n_judged}/${j.n_objects} judged`, done: "judged"}[st] : "no entries";
  const lines = r.entries.map((a) => {
    const rank = im.ranks[a], labels = im.labels[a] || [];
    const mark = rank ? `<span class="reg-hit" title="target picked up, rank ${rank}">✓${rank}</span>`
      : `<span class="reg-miss" title="target not picked up">✗</span>`;
    return `<span class="det-mid" title="${dEsc(a)}">${mark} ${dEsc(a)}</span>` +
      `<span class="lbls" title="${dEsc(labels.join(", "))}">${dEsc(labels.slice(0, 4).join(", ")) || "–"}</span>`;
  }).join("");
  // An image has a detection-eval run only once an entry was added to it; before that the
  // card previews the frame and a click shows it full size.
  const open = j ? `<a class="det-run reg-run" href="#/det/run/${encodeURIComponent(run)}?t=${encodeURIComponent(thrParam(r.thresholds))}" title="Open ${dEsc(im.stem)}">`
    : `<div class="det-run reg-run" data-frame="${dEsc(im.stem)}" style="cursor:zoom-in" title="No entry added to this image yet: click to view the frame">`;
  const thumb = j ? `/det/${encodeURIComponent(run)}/thumb.jpg` : regFrameUrl(im.stem, "thumb");
  return open +
    `<div class="thumb"><img loading="lazy" src="${thumb}" alt="${dEsc(im.stem)}" onerror="this.parentElement.textContent='frame not downloaded yet'"></div>` +
    `<div class="name">${dEsc(im.stem)}</div>` +
    `<div class="meta">${im.status ? `<span class="rs rs-${dEsc(im.status)}" title="${dEsc(`${D$("r-ref").value} → ${D$("r-tgt").value}: ${statusHint(im.status)}`)}">${dEsc(im.status)}</span>` : ""}` +
    `<span class="det-badge ${st}">${badge}</span>` +
    (j?.n_sweep_pending ? `<span class="det-badge partial">${j.n_sweep_pending} sweep to review</span>` : "") +
    `${j ? `${j.n_objects} objects` : ""}</div>` +
    `<div class="tgt">target: <b>${dEsc(im.targets.join(", ") || "–")}</b></div>` +
    `<div class="elab">${lines}</div>${j ? "</a>" : "</div>"}`;
}

// Polls the suite's job (predict + ingest, review, sweep) and review progress while running.
async function watchRegJob() {
  clearTimeout(REG.poll);
  const suite = REG.suite;
  const [job, prog] = await Promise.all([regApi("/api/reg/job"), regApi("/api/reg/progress")]);
  if (suite !== REG.suite) return;
  const running = job.status === "running", reviewing = prog.status === "running";
  const predicting = running && job.kind.startsWith("predict") && job.stage === "predicting";
  if (predicting) REG.info = await regApi("/api/reg/suite");
  const entry = predicting ? REG.info.entries.find((e) => e.status === "predicting") : null;
  const percent = entry ? Math.round(100 * entry.n_predicted / entry.n_images) : job.percent;
  D$("r-job").classList.toggle("hidden", job.status === "idle");
  D$("r-job-kind").textContent = job.kind;
  D$("r-job-bar").value = percent;
  D$("r-job-text").textContent = job.status === "error" ? `error: ${job.error}`
    : running ? (entry ? `predicting ${entry.n_predicted}/${entry.n_images} frames` : job.stage) : `${job.status} ${job.finished || ""}`;
  D$("r-cancel").classList.toggle("hidden", !predicting);
  D$("r-progress").textContent = prog.status === "none" ? "" :
    `${reviewing ? "judging" : `last review ${prog.status}`}: ${prog.done_units}/${prog.total_units} calls · ` +
    `${prog.done_crops}/${prog.total_crops} crops${prog.errors ? ` · ${prog.errors} errors` : ""} (${prog.judge})`;
  REG.running = running;
  D$("r-new").disabled = running;
  D$("r-review").disabled = running || REG.plan?.objects === 0;
  D$("r-sweep").disabled = running || REG.plan?.sweeps === 0;
  if (predicting) renderEntries();
  if (running || reviewing) {
    REG.wasRunning = true;
    if (reviewing && Date.now() - REG.reportAt > REG_REPORT_EVERY_MS) loadReport().catch(() => { });
    REG.poll = setTimeout(() => watchRegJob().catch(() => { }), 2000);
  } else if (REG.wasRunning) {
    REG.wasRunning = false;
    await loadSuite(); await loadReport(); loadRegPlan();
  }
}

const regVlm = () => D$("r-vlm").value === OTHER_JUDGE ? D$("r-vlm-other").value.trim() : D$("r-vlm").value;

async function startRegReview(extra) {
  const judge = regVlm();
  if (!judge) {alert("Pick a VLM."); return;}
  const p = REG.plan || {};
  const what = extra.objects ? `${p.objects ?? "the pending"} object(s) on ${p.object_images ?? "?"} image(s) (${p.calls ?? "?"} calls)`
    : `${p.sweeps ?? "the unswept"} image(s) (one call each)`;
  if (!confirm(`Judge ${what} of ${REG.suite} with ${judge}?\nPaid judges bill per call.`)) return;
  try {
    await regApi("/api/reg/review", {}, {judge, rejudge: D$("r-rejudge").checked, resweep: D$("r-resweep").checked, ...extra});
    REG.wasRunning = true;
    await watchRegJob();
  } catch (err) {alert(err.message);}
}

async function cancelPredict() {
  if (!confirm("Stop the running prediction? The entry is marked cancelled; start it again under the same alias.")) return;
  try {await regApi("/api/reg/cancel", {}, {});} catch (err) {alert(err.message);}
}

function openNewEntry() {
  openEntryForm({
    title: `New regression entry ${REG.suite}`, config: REG.config,
    start: async (body) => {
      const res = await regApi("/api/reg/predict", {}, body);
      REG.wasRunning = true;
      await loadSuite();
      await watchRegJob();
      showEntryLog(res.alias);
    }
  });
}

// The model form, shared with the Samples page: {title, config: presets and spec defaults,
// start(body): sends the form}.
let ENTRY_FORM = null;
function openEntryForm(form) {
  ENTRY_FORM = form;
  D$("r-f-title").textContent = form.title;
  D$("r-f-preset").innerHTML = `<option value="">(no preset)</option>` +
    Object.keys(form.config.presets).map((p) => `<option value="${dEsc(p)}">${dEsc(p)}</option>`).join("");
  D$("r-f-err").textContent = "";
  fillEntryForm();
  D$("r-dlg").showModal();
}

// The spec fields from the defaults overlaid with the chosen preset, and its model URI if it
// has one.
function fillEntryForm() {
  const {spec_defaults: defaults, presets} = ENTRY_FORM.config;
  const values = {...defaults, ...(presets[D$("r-f-preset").value] || {})};
  if (values.mlflow_model_uri) D$("r-f-uri").value = values.mlflow_model_uri;
  D$("r-f-spec").innerHTML = SPEC_FIELDS.map(([k, type]) => {
    const v = values[k], id = `r-s-${k}`;
    const input = Array.isArray(type)
      ? `<select id="${id}">${type.map((o) => `<option ${o === v ? "selected" : ""}>${dEsc(o)}</option>`).join("")}</select>`
      : type === "bool" ? `<input type="checkbox" id="${id}" ${v ? "checked" : ""}>`
        : `<input id="${id}" ${type === "text" ? 'size="28"' : 'type="number" step="any" style="width:90px"'} value="${dEsc(v ?? "")}">`;
    return `<label>${dEsc(k)} ${input}</label>`;
  }).join("");
}

function entrySpec() {
  return Object.fromEntries(SPEC_FIELDS.map(([k, type]) => {
    const el = D$(`r-s-${k}`);
    if (type === "bool") return [k, el.checked];
    const raw = el.value.trim();
    if (Array.isArray(type) || type === "text") return [k, raw || null];
    return [k, raw === "" ? null : Number(raw)];
  }));
}

async function startEntry() {
  const uri = D$("r-f-uri").value.trim();
  if (!uri) {D$("r-f-err").textContent = "mlflow_model_uri is required"; return;}
  D$("r-f-start").disabled = true; D$("r-f-err").textContent = "";
  try {
    await ENTRY_FORM.start({
      alias: D$("r-f-alias").value, tag: D$("r-f-tag").value,
      spec: {mlflow_model_uri: uri, ...entrySpec()}
    });
    D$("r-dlg").close();
  } catch (err) {
    D$("r-f-err").textContent = err.message;
  } finally {D$("r-f-start").disabled = false;}
}

async function showEntryLog(alias) {
  if (!alias) return;
  const res = await regApi("/api/reg/entry_log", {alias});
  const m = res.manifest;
  showLog(`${alias} · ${m.status}`, `${m.spec.mlflow_model_uri} · created ${m.created_at}` +
    (m.finished_at ? ` · finished ${m.finished_at}` : "") + (m.error ? ` · ${m.error}` : ""), res.log, () => showEntryLog(alias));
}

// The log dialog, shared with the Samples page.
function showLog(title, meta, text, refresh) {
  D$("r-log-title").textContent = title;
  D$("r-log-meta").textContent = meta;
  D$("r-log-text").textContent = text || "(no output yet)";
  D$("r-log-refresh").onclick = refresh;
  if (!D$("r-log").open) D$("r-log").showModal();
  D$("r-log-text").scrollTop = D$("r-log-text").scrollHeight;
}

// Bound once here: both pages use the form.
D$("r-f-preset").onchange = fillEntryForm;
D$("r-f-start").onclick = startEntry;

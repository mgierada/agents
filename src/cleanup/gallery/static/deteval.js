// ---- Detection eval (cleanup deteval): runs grid, run detail, sweep review, report, jobs ----
// Also the view of a regression suite's image (run rg.<suite>.<stem>).

// ---- runs grid ----
function scheduleCards() {
  clearTimeout(DET.cardTimer);
  DET.cardTimer = setTimeout(() => loadCards().catch((e) => alert(e.message)), 150);
}

async function loadCards() {
  DET.cards = await withLoading(detApi("/api/det/cards", {det_run: null, threshold: threshold()}), "Loading runs…");
  const models = [...new Set(DET.cards.flatMap((c) => c.models.map((m) => m.model)))].sort();
  const keep = D$("dr-model").value;
  D$("dr-model").innerHTML = `<option value="">any</option>` + models.map((m) => `<option value="${dEsc(m)}">${dEsc(m)}</option>`).join("");
  D$("dr-model").value = models.includes(keep) ? keep : "";
  renderCards();
}

const judgedState = (c) => c.n_judged === 0 ? "none" : c.n_judged < c.n_objects ? "partial" : "done";

function renderCards() {
  const cards = DET.cards || [];
  const q = D$("dr-q").value.trim().toLowerCase(), status = D$("dr-status").value;
  const model = D$("dr-model").value, sort = D$("dr-sort").value;
  const rated = (c) => model ? c.models.filter((m) => m.model === model) : c.models;
  const best = (c, key) => Math.max(-1, ...rated(c).map((m) => m[key] ?? -1));
  const shown = cards.filter((c) =>
    (!q || [c.run, ...c.models.map((m) => m.model), ...Object.values(c.model_ids)].some((x) => String(x).toLowerCase().includes(q))) &&
    (!status || judgedState(c) === status) && (!model || c.models.some((m) => m.model === model)));
  const by = {
    new: (a, b) => (b.created_at || "").localeCompare(a.created_at || ""),
    old: (a, b) => (a.created_at || "").localeCompare(b.created_at || ""),
    name: (a, b) => a.run.localeCompare(b.run),
    objects: (a, b) => b.n_objects - a.n_objects,
  }[sort] || ((a, b) => best(b, sort) - best(a, sort));
  shown.sort(by);
  renderModelStats(shown, model);
  D$("dr-count").textContent = `${shown.length} of ${cards.length} run${cards.length === 1 ? "" : "s"} · rates at score ≥ ${threshold().toFixed(2)}`;
  if (!cards.length) {
    D$("dr-grid").innerHTML = `<p class="help">No detection-eval runs yet. Create one with <b>New run…</b> or <code>cleanup deteval init</code>.</p>`;
    return;
  }
  D$("dr-grid").innerHTML = shown.map((c) => {
    const st = judgedState(c);
    const badge = {none: "not judged", partial: `${c.n_judged}/${c.n_objects} judged`, done: "judged"}[st];
    const rows = c.models.map((m) => `<span class="det-mid" title="${dEsc(m.model)}">${dEsc(m.model)}</span>` +
      `<span data-help="P = ${dEsc(METRIC_HELP.precision)}\n\nR = ${dEsc(METRIC_HELP.recall)}\n\nFP = false positive boxes at score ≥ t\n\nID P = ${dEsc(METRIC_HELP.id_precision)}">` +
      `P ${dPct(m.precision)} · R ${dPct(m.recall)} · FP ${m.fp} · ID P ${dPct(m.id_precision)}</span>`).join("");
    return `<a class="det-run" href="#/det/run/${encodeURIComponent(c.run)}" title="Open ${dEsc(c.run)}">` +
      `<div class="thumb"><img loading="lazy" src="${dEsc(c.thumb)}" alt="${dEsc(c.run)}"></div>` +
      `<div class="name">${dEsc(c.run)}</div>` +
      `<div class="meta"><span class="det-badge ${st}">${badge}</span>` +
      (c.n_sweep_pending ? `<span class="det-badge partial" title="Sweep finds count as FN until rejected">${c.n_sweep_pending} sweep to review</span>` : "") +
      `${c.n_objects} objects · ${c.width}×${c.height} · ${dEsc((c.created_at || "").slice(0, 10))}</div>` +
      `<div class="mrates">${rows}</div></a>`;
  }).join("") || `<p class="help">No run matches the filters.</p>`;
}

// Chosen model over the runs shown: rates from pooled counts (one image has few objects, so
// a per-run rate swings), with the mean of per-run rates underneath. Recomputed on every
// threshold or filter change.
function renderModelStats(shown, model) {
  const el = D$("dr-stats");
  el.classList.toggle("hidden", !model);
  if (!model) return;
  const rows = shown.flatMap((c) => c.models.filter((m) => m.model === model).map((m) => ({...m, n_identified: c.n_identified})));
  const sum = (k) => rows.reduce((a, m) => a + (m[k] || 0), 0);
  const ratio = (n, d) => d ? n / d : null;
  const tp = sum("tp"), fp = sum("fp"), fn = sum("fn"), tn = sum("tn");
  const idTp = sum("id_tp"), idFp = sum("id_fp");
  const precision = ratio(tp, tp + fp), recall = ratio(tp, tp + fn);
  const pooled = {
    precision, recall, fpr: ratio(fp, fp + tn),
    f1: precision != null && recall != null && precision + recall ? 2 * precision * recall / (precision + recall) : null,
    id_precision: ratio(idTp, idTp + idFp), id_recall: ratio(idTp, idTp + sum("id_fp_wrong_brand") + sum("id_fn")),
    e2e_recall: ratio(idTp, sum("n_identified")),
  };
  const mean = (k) => {
    const v = rows.map((m) => m[k]).filter((x) => x != null);
    const avg = v.length ? v.reduce((a, x) => a + x, 0) / v.length : null;
    return v.length ? `mean per run ${k === "f1" ? avg.toFixed(3) : dPct(avg)} (${v.length} run${v.length === 1 ? "" : "s"})` : "no run defines it";
  };
  const tile = (k, label) => `<div class="tile"><div class="k">${label} ${helpTip(k)}</div>` +
    `<div class="v">${k === "f1" ? (pooled.f1 == null ? "n/a" : pooled.f1.toFixed(3)) : dPct(pooled[k])}</div><div class="s">${mean(k)}</div></div>`;
  const unjudged = sum("unjudged");
  el.innerHTML = `<h3><span class="det-mid" style="display:inline">${dEsc(model)}</span></h3>` +
    `<p class="help" style="margin:0">Pooled over ${rows.length} run${rows.length === 1 ? "" : "s"} shown (search and judged filters apply), boxes with score ≥ ${threshold().toFixed(2)}: ` +
    `counts summed, then the rate.${unjudged ? ` ${unjudged} object(s) not judged yet are left out.` : ""}</p>` +
    `<h4>Detection: did the model find a logo?</h4><div class="tiles">` +
    tile("precision", "precision") + tile("recall", "recall (relative)") + tile("f1", "F1") + tile("fpr", "false positive rate") +
    `<div class="tile counts"><div class="k">counts</div><div class="v" style="font-size:16px">TP ${tp} · FP ${fp} · FN ${fn} · TN ${tn}</div>` +
    `<div class="s">FP incl. ${sum("fp_duplicate")} duplicate · FN incl. ${sum("fn_sweep")} sweep · ${sum("emitted")} boxes</div></div></div>` +
    `<h4>Identification: is the detected logo's brand right?</h4><div class="tiles">` +
    tile("id_precision", "precision") + tile("id_recall", "recall") + tile("e2e_recall", "end-to-end recall") +
    `<div class="tile counts"><div class="k">counts</div><div class="v" style="font-size:16px">TP ${idTp} · FP ${idFp} · FN ${sum("id_fn")} · TN ${sum("id_tn")}</div>` +
    `<div class="s">FP: ${sum("id_fp_wrong_brand")} wrong brand · ${sum("id_fp_unrecognisable")} unverified</div></div></div>`;
}

// Detail of one run (#/det/run/<run>); reloads only when the run changes.
async function openDetRun(run) {
  if (DET.run !== run) await selectDetRun(run);
  else {renderModelSliders(); await loadDetView(true);}
}

// An image of a suite (rg.<suite>.<stem>) or sample (sm.<sample>.<stem>) links back to it, with
// prev / next over the images its grid showed last.
function regBackLink(run) {
  const sample = run.startsWith("sm."), suite = sample || run.startsWith("rg.") ? run.split(".")[1] : null;
  const kinds = typeof REG !== "undefined" && Object.keys(REG.thr).length ? `?t=${thrParam(REG.thr)}` : "";
  D$("d-back").href = sample ? `#/sample/${encodeURIComponent(suite)}` : suite ? `#/reg/${encodeURIComponent(suite)}${kinds}` : "#/det";
  D$("d-back").textContent = suite ? `← ${suite}` : "← runs";
  const order = (sample ? SM.order : typeof REG !== "undefined" && REG.order) || [], i = order.indexOf(run);
  D$("d-nav").innerHTML = suite && i >= 0
    ? `${i + 1}/${order.length}` +
    (i > 0 ? `<a href="#/det/run/${encodeURIComponent(order[i - 1])}">‹ prev</a>` : "") +
    (i + 1 < order.length ? `<a href="#/det/run/${encodeURIComponent(order[i + 1])}">next ›</a>` : "")
    : "";
}

// VLM dropdown: configured judges (+ ones used in the run), "other…" for any spec.
// Keeps the current choice when it is still offered.
function fillVlm(judges, defaultJudge) {
  const select = D$("d-vlm"), keep = select.value;
  select.innerHTML = judges.map((j) => `<option value="${dEsc(j)}">${dEsc(j)}${j === defaultJudge ? " (default)" : ""}</option>`).join("") +
    `<option value="${OTHER_JUDGE}">other…</option>`;
  select.value = keep && [...select.options].some((o) => o.value === keep) ? keep : defaultJudge;
  D$("d-vlm-other").classList.toggle("hidden", select.value !== OTHER_JUDGE);
}

// Ground-truth judge picker; keeps the current choice when still offered.
function fillJudgeSelect(m) {
  const select = D$("d-judge"), keep = select.value;
  select.innerHTML = `<option value="">judge with most verdicts</option>` +
    m.judges_used.map((j) => `<option value="${dEsc(j)}">${dEsc(j)}</option>`).join("");
  if ([...select.options].some((o) => o.value === keep)) select.value = keep;
}

// The VLM picked in the toolbar (dropdown or "other…" text).
const chosenVlm = () => D$("d-vlm").value === OTHER_JUDGE ? D$("d-vlm-other").value.trim() : D$("d-vlm").value;

// Ask the chosen VLM about the selected object only, then refresh in place.
async function judgeSelected() {
  const judge = chosenVlm(), oid = DET.sel, btn = D$("d-judge-one");
  if (!judge) {alert("Pick a VLM in the toolbar."); return;}
  btn.disabled = true; btn.textContent = `Judging with ${judge}…`;
  D$("d-judge-one-err").textContent = "";
  try {
    await detApi("/api/det/judge_object", {}, {object_id: oid, judge});
    DET.meta = await detApi("/api/det/meta");
    fillJudgeSelect(DET.meta);
    await loadDetView(true);  // keeps DET.sel, re-renders the detail panel
  } catch (err) {
    D$("d-judge-one-err").textContent = err.message;
    btn.disabled = false; btn.textContent = "Judge this crop";
  }
}

async function selectDetRun(run) {
  DET.run = run; DET.sel = null; DET.spend = null; DET.filter = null;
  regBackLink(run);
  D$("d-run-name").textContent = run; D$("d-run-name").title = run;
  const m = DET.meta = await detApi("/api/det/meta");
  fillJudgeSelect(m);
  fillVlm(m.judges, m.default_judge);
  // Default: every object, so a model without boxes never shows an empty image.
  D$("d-show").innerHTML = `<option value="__objects">all objects (judge verdict)</option>` +
    m.models.map((x) => `<option value="${dEsc(x)}">${dEsc(x)}</option>`).join("");
  D$("d-show").value = "__objects";
  renderModelSliders();
  await loadDetView(true);
  watchDetReview();
}

// A model's score threshold in the run detail: the one you set, else the server's default
// for it (a suite image: its model kind's view threshold), else the runs grid's.
const modelThr = (model) => DET.thr[model] ?? DET.view?.report.thresholds?.[model] ?? threshold();
// Only thresholds you set go to the server: it fills in the defaults of the others.
const setThresholds = () => Object.fromEntries((DET.meta?.models || []).filter((m) => m in DET.thr).map((m) => [m, DET.thr[m]]));
const runThresholds = () => Object.fromEntries((DET.meta?.models || []).map((m) => [m, modelThr(m)]));

function renderModelSliders() {
  thresholdSliders(D$("d-thrs"), runThresholds(), (model, t) => {
    DET.thr[model] = t; history.replaceState(null, "", tabHash("det")); scheduleView();
  });
}

function scheduleView() {
  clearTimeout(DET.timer);
  DET.timer = setTimeout(() => loadDetView(false).catch((e) => alert(e.message)), 120);
}

async function loadDetView(withCurve) {
  if (!DET.run) return;
  const v = await withLoading(() => detApi("/api/det/view", {
    judge: D$("d-judge").value, threshold: threshold(),
    thresholds: thrParam(setThresholds()), curve: withCurve ? 1 : 0
  }), withCurve ? "Loading image…" : "Updating counts…");
  if (withCurve) DET.curve = v.report.curve;
  DET.view = v;
  renderModelSliders();  // defaults are known now (a suite image: its kinds' view thresholds)
  renderSummary(); renderStage(); renderDetail(); renderReport();
  if (withCurve) loadDetSpend().catch(() => { });  // full reloads only, not slider moves
}

function renderSummary() {
  const r = DET.view.report, m = DET.meta;
  const sweep = r.sweep_done ? `${r.n_sweep_missed} logo(s) outside every box` +
    (r.n_sweep_rejected ? ` (${r.n_sweep_rejected} rejected by you)` : "") : "not run";
  const deleted = DET.view.sweep_deleted || [];
  const targets = DET.view.targets;  // suite images: the brands the image must show (ground truth)
  D$("d-targets").classList.toggle("hidden", targets == null);
  D$("d-targets").innerHTML = targets == null ? "" : `Target brand${targets.length === 1 ? "" : "s"}: ` +
    (targets.length ? targets.map((t) => `<b class="target">${dEsc(t)}</b>`).join(" ") : "<span class=\"help\">none (image no longer in the suite)</span>");
  D$("d-summary").innerHTML = `<b>${dEsc(r.run)}</b> · ${m.width}×${m.height} · ${r.n_objects} objects from ${m.n_detections} boxes · ` +
    `judge <b>${dEsc(r.judge || "none yet")}</b>: ${r.n_judged}/${r.n_objects} judged · sweep: ${dEsc(sweep)}` +
    (r.n_sweep_pending ? ` · <a href="#" id="d-sweep-next" class="err" title="Sweep finds count as FN until you reject them. Click to review the next one">` +
      `${r.n_sweep_pending} sweep find(s) to review</a>` : "") +
    (deleted.length ? ` · ${deleted.length} sweep find(s) deleted <a href="#" id="d-sweep-restore" title="Bring every deleted sweep find back (unreviewed)">restore</a>` : "") +
    (r.n_judged < r.n_objects ? ` · <a href="#" id="d-unjudged-next" class="err" title="Objects no judge has judged yet are left out of the counts. Click to show the next one (judge it from its panel)">` +
      `${r.n_objects - r.n_judged} not judged: counts incomplete</a>` : "") +
    (DET.spend ? ` · <span title="Estimated judge spend; see the Cost tab">≈ ${dUsd(DET.spend.run_usd)} spent (run) · ${dUsd(DET.spend.all_usd)} (all runs)` +
      (DET.spend.recent[0]?.usd_per_request != null ? ` · last ${dUsd(DET.spend.recent[0].usd_per_request, 5)}/call` : "") + "</span>" : "") +
    (Object.values(m.n_generic_dropped || {}).some(Boolean)
      ? ` · <span title="Boxes labelled 'logo': the detector could not identify them, so they are not detections">dropped unidentified ('logo'): ` +
      Object.entries(m.n_generic_dropped).map(([k, n]) => `${dEsc(k)} ${n}`).join(", ") + "</span>"
      : "");
  D$("d-sweep-next")?.addEventListener("click", (e) => {e.preventDefault(); nextSweepFind();});
  D$("d-unjudged-next")?.addEventListener("click", (e) => {e.preventDefault(); nextUnjudgedObject();});
  D$("d-sweep-restore")?.addEventListener("click", (e) => {e.preventDefault(); restoreSweepFinds(deleted);});
}

async function restoreSweepFinds(ids) {
  try {
    for (const id of ids) await detApi("/api/det/sweep_review", {}, {miss_id: id, decision: "clear", judge: DET.view.report.judge});
    await loadDetView(true);
  } catch (err) {alert(err.message);}
}

// ---- image with boxes ----
function renderStage() {
  const v = DET.view, m = DET.meta;
  if (!v) return;
  const img = D$("d-img");
  if (img.getAttribute("src") !== v.image) img.src = v.image;
  const W = m.width, H = m.height, sw = Math.max(2, W / 450), fs = Math.max(10, W / 85);
  const show = D$("d-show").value, tags = D$("d-tags").checked, f = DET.filter;
  const boxes = [];  // {x1,y1,x2,y2,color,dash,tag,title,oid}
  if (show === "__objects") {
    for (const o of v.objects) {
      const vd = o.verdict?.verdict;
      const st = vd == null ? "unjudged" : (vd === "not_a_logo" ? "fp" : "tp");
      const what = vd == null ? "not judged" : (vd === "identified" ? o.verdict.brand : vd);
      boxes.push({
        ...o, color: `var(--st-${st})`, dash: "",
        tag: `${o.object_id} ${what}`, title: `${o.object_id}: ${what}\ncandidates: ${o.candidates.join(", ")}`, oid: o.object_id
      });
    }
  } else if (boxMode() === "id" && f?.key === ID_MISSED.key) {
    // Identified logos this model did not box: its FN objects the judge named, and branded
    // sweep finds (logos outside every box).
    for (const o of v.objects.filter((o) => o.statuses[show] === "fn" && o.verdict?.verdict === "identified")) {
      boxes.push({
        ...o, color: ID_MISSED.color, dash: `${sw * 3} ${sw * 2}`, tag: `not detected ${o.verdict.brand}`,
        title: `${o.object_id}: ${o.verdict.brand}, identified by the judge; ${show} has no box ≥ ${modelThr(show).toFixed(2)} on it`, oid: o.object_id
      });
    }
    for (const sf of v.sweep.filter((x) => x.brand && x.review !== "reject")) {
      boxes.push({
        ...sf, color: ID_MISSED.color, dash: `${sw} ${sw}`, tag: `not detected (sweep) ${sf.brand}`,
        title: `${sf.brand}: found by the sweep outside every model's box`, oid: `sweep:${sf.miss_id}`
      });
    }
  } else if (boxMode() === "id") {
    // Identification: the model's detection-TP boxes only, coloured by whether the label names
    // the brand the judge identified.
    for (const d of v.detections.filter((d) => d.model === show && d.id_status && (!f || f.key === d.id_status))) {
      const judged = d.id_status === "fp_wrong_brand" ? ` ≠ ${d.brand}` : "";
      boxes.push({
        ...d, color: `var(${ID_VARS[d.id_status]})`, dash: "",
        tag: `${ID_NAMES[d.id_status]} ${d.label}${judged}`,
        title: `identification ${ID_NAMES[d.id_status]}: ${ID_HINTS[d.id_status]}\nlabel ${d.label} · judge ${d.brand || "unrecognisable"} · score ${d.score.toFixed(3)} · ${d.object_id}`,
        oid: d.object_id
      });
    }
  } else {
    // Every box >= t: coloured by outcome, grey while the object is not judged yet. A clicked
    // bar segment (DET.filter) narrows this to exactly the boxes it counts.
    const keepDet = (d) => !f || (f.kind === "id" ? d.id_status === f.key : f.key === "fp" ? ["fp", "duplicate"].includes(d.status) : d.status === f.key);
    for (const d of v.detections.filter((d) => d.model === show && ["tp", "fp", "duplicate", "unjudged"].includes(d.status) && keepDet(d))) {
      boxes.push({
        ...d, color: `var(--st-${d.status})`, dash: d.status === "duplicate" ? `${sw} ${sw * 1.5}` : "",
        tag: `${ST_NAMES[d.status]} ${d.label} ${d.score.toFixed(2)}${d.id_status ? ` · ID ${ID_NAMES[d.id_status]}` : ""}`,
        title: `${ST_NAMES[d.status]}: ${ST_HINTS[d.status]}\n${d.label} · score ${d.score.toFixed(3)} · ${d.object_id}` +
          (d.id_status ? `\nidentification ${ID_NAMES[d.id_status]}: ${ID_HINTS[d.id_status]}` : ""), oid: d.object_id
      });
    }
    const wanted = f ? (f.kind === "det" && ["fn", "tn"].includes(f.key) ? [f.key] : []) : (D$("d-tn").checked ? ["fn", "tn"] : ["fn"]);
    for (const o of v.objects.filter((o) => wanted.includes(o.statuses[show]))) {
      const s = o.statuses[show], what = o.verdict?.brand || o.verdict?.verdict || "";
      boxes.push({
        ...o, color: `var(--st-${s})`, dash: `${sw * 3} ${sw * 2}`, tag: `${ST_NAMES[s]} ${what}`,
        title: `${ST_NAMES[s]}: ${ST_HINTS[s]}\n${o.object_id} · judged ${what} · candidates ${o.candidates.join(", ")}`, oid: o.object_id
      });
    }
  }
  const idView = show !== "__objects" && boxMode() === "id";
  // Sweep finds: FN for every model until a human rejects them; rejected ones stay faint and
  // clickable (to undo), hidden while a bar filter is on.
  const sweepOn = !idView && (!f || (f.kind === "det" && f.key === "fn"));
  for (const found of v.sweep.filter((s) => sweepOn && !(f && s.review === "reject"))) {
    const s = DET.boxDraft?.id === found.miss_id ? {...found, ...DET.boxDraft} : found;
    const rej = s.review === "reject", what = s.brand || s.visible_text || "";
    boxes.push({
      ...s, color: rej ? "var(--muted)" : "var(--st-fn)", dash: rej ? `${sw * 0.6} ${sw * 2.5}` : `${sw} ${sw}`, faint: rej,
      tag: rej ? `rejected (sweep) ${what}` : `FN (sweep ${SWEEP_MARK[s.review] || "?"}) ${what}`,
      title: `${rej ? "Rejected by you: not counted" : "Missed by every model (whole-image sweep)"} · ${SWEEP_STATE[s.review] || SWEEP_STATE.pending}\n` +
        `${s.brand || "?"} · ${s.visible_text || ""} · ${s.confidence}\nClick to review`, oid: `sweep:${s.miss_id}`
    });
  }
  const svg = D$("d-svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  // The selected box last: on top, so overlapping boxes never take its clicks or drags.
  boxes.sort((a, b) => (a.oid === DET.sel) - (b.oid === DET.sel));
  svg.innerHTML = boxes.map((b) => {
    const sel = b.oid && b.oid === DET.sel;
    const ring = sel ? `<rect x="${b.x1}" y="${b.y1}" width="${b.x2 - b.x1}" height="${b.y2 - b.y1}" stroke-width="${sw * 3.5}" style="stroke:var(--panel);pointer-events:none"/>` : "";
    const editable = sel && b.oid.startsWith("sweep:");
    const rect = `<rect data-oid="${dEsc(b.oid || "")}"${editable ? ' data-h="move"' : ""} x="${b.x1}" y="${b.y1}" width="${b.x2 - b.x1}" height="${b.y2 - b.y1}" ` +
      `style="stroke:${b.color}${b.faint ? ";opacity:.55" : ""}" stroke-width="${sel ? sw * 2 : sw}" stroke-dasharray="${b.dash}"><title>${dEsc(b.title)}</title></rect>`;
    const ty = b.y1 > fs * 1.2 ? b.y1 - sw * 1.5 : Math.min(b.y2 + fs, H - sw);
    // Right-hand boxes anchor their tag at the right edge so it stays inside the image.
    const right = b.x1 > W * 0.55;
    const tag = tags || sel ? `<text x="${right ? b.x2 : b.x1}" y="${ty}" text-anchor="${right ? "end" : "start"}" font-size="${fs}" style="fill:var(--text);stroke:var(--panel)" stroke-width="${fs / 4}" paint-order="stroke">${dEsc(b.tag)}</text>` : "";
    const hs = sw * 4;  // corner handles of the sweep find being edited
    const handles = editable ? [["nw", b.x1, b.y1], ["ne", b.x2, b.y1], ["sw", b.x1, b.y2], ["se", b.x2, b.y2]]
      .map(([h, x, y]) => `<rect class="handle" data-h="${h}" x="${x - hs / 2}" y="${y - hs / 2}" width="${hs}" height="${hs}" stroke-width="${sw / 2}"/>`).join("") : "";
    return ring + rect + tag + handles;
  }).join("");
  svg.querySelectorAll("rect[data-oid]").forEach((r) => r.onclick = () => {
    if (DET.dragged) {DET.dragged = false; return;}  // the end of a drag is not a click
    if (r.dataset.oid) selectObject(r.dataset.oid);
  });
  svg.onpointerdown = startBoxDrag;
  const statuses = show === "__objects"
    ? [["tp", "judged a logo"], ["fp", "judged not a logo"], ["unjudged", "not judged"]]
    : idView ? []
      : [["tp", "TP"], ["fp", "FP"], ["duplicate", "duplicate (FP)"], ["fn", "FN"], ...(D$("d-tn").checked ? [["tn", "TN"]] : []),
      ...(v.detections.some((d) => d.model === show && d.status === "unjudged") ? [["unjudged", "not judged yet (Run judge)"]] : [])];
  D$("d-legend").innerHTML = (boxes.length ? "" : `<span class="err">Nothing to draw: ${show === "__objects" ? "no boxes in this run" :
    idView ? `${dEsc(show)} has no detected logo (detection TP) at score ≥ ${modelThr(show).toFixed(2)}` :
      `${dEsc(show)} has no box with score ≥ ${modelThr(show).toFixed(2)}${v.report.n_judged ? " and misses nothing" : "; run the judge to see its misses (FN)"}`}.</span>`) +
    statuses.map(([s, l]) => `<span><i style="background:var(--st-${s})"></i>${dEsc(l)}</span>`).join("") +
    (idView ? Object.keys(ID_NAMES).map((s) => `<span title="${dEsc(ID_HINTS[s])}"><i style="background:var(${ID_VARS[s]})"></i>ID ${ID_NAMES[s]}</span>`).join("") : "") +
    (v.sweep.length && !idView ? `<span title="? = not reviewed yet (counts), ✓ = you confirmed it"><i style="background:var(--st-fn)"></i>FN found by sweep (dotted, click to review)</span>` : "") +
    (v.sweep.some((s) => s.review === "reject") && !idView && !f ? `<span><i style="background:var(--muted)"></i>sweep find you rejected (not counted)</span>` : "");
  renderFilterChip();
  labelShowOptions();
}

function renderFilterChip() {
  const f = DET.filter, el = D$("d-filter");
  el.classList.toggle("hidden", !f);
  if (!f) {el.innerHTML = ""; return;}
  el.innerHTML = `<span class="chip">${dEsc(f.model)} · ${f.kind === "id" ? "identification" : "detection"} ${dEsc(f.name)}</span>` +
    `<button class="plain" id="d-filter-clear">show all</button>`;
  D$("d-filter-clear").onclick = () => setFilter(null);
}

// Clicked bar segment: show that model and only the boxes the segment counts; again clears.
function setFilter(next) {
  const same = next && DET.filter && ["model", "kind", "key"].every((k) => DET.filter[k] === next[k]);
  DET.filter = same ? null : next;
  if (DET.filter) {
    D$("d-show").value = DET.filter.model;
    checkBoxMode(DET.filter.kind);
  }
  renderStage(); renderReport();
  if (DET.filter) D$("d-stage").scrollIntoView({behavior: "smooth", block: "nearest"});
}

// Detection / identification toggle for the image. Identification needs one model: from
// "all objects" it switches to the model with the most detected logos.
const boxMode = () => document.querySelector('input[name="d-mode"]:checked').value;
const checkBoxMode = (mode) => {document.querySelector(`input[name="d-mode"][value="${mode}"]`).checked = true;};
function setBoxMode(mode) {
  checkBoxMode(mode);
  if (DET.filter && DET.filter.kind !== mode) DET.filter = null;
  if (mode === "id" && D$("d-show").value === "__objects" && DET.view) {
    const best = [...DET.view.report.models].sort((a, b) => b.tp - a.tp)[0];
    if (best) D$("d-show").value = best.model;
  }
  renderStage(); renderReport();
}

// "model X · N boxes ≥ t" in the show dropdown, so an empty model is obvious before picking it.
function labelShowOptions() {
  for (const option of D$("d-show").options) {
    if (option.value === "__objects") continue;
    const t = modelThr(option.value);
    const n = DET.view.detections.filter((d) => d.model === option.value && d.score >= t).length;
    option.textContent = `${option.value} · ${n} box${n === 1 ? "" : "es"} ≥ ${t.toFixed(2)}`;
  }
}

function selectObject(oid) {
  if (DET.boxDraft && `sweep:${DET.boxDraft.id}` !== oid) DET.boxDraft = null;  // unsaved edit dropped
  DET.sel = oid;
  renderStage(); renderDetail(); highlightObjectRow();
}

function highlightObjectRow() {
  D$("d-objects").querySelectorAll("tr[data-i]").forEach((tr) => tr.classList.toggle("sel", DET.view.objects[Number(tr.dataset.i)]?.object_id === DET.sel));
}

// ---- human review of sweep finds ----
const SWEEP_MARK = {accept: "✓", reject: "✗"};
const SWEEP_STATE = {
  pending: "not reviewed yet: counts as FN for every model until you reject it",
  accept: "confirmed by you: a real logo every model missed (FN)",
  reject: "rejected by you: not a logo, not counted",
};

function renderSweepDetail(id) {
  const v = DET.view, s = v.sweep.find((x) => x.miss_id === id);
  if (!s) {
    if (DET.deletedId === id) {
      D$("d-detail").innerHTML = `<p class="help">Sweep find ${dEsc(id)} deleted: not counted, not drawn.</p>` +
        `<p><button class="plain" id="d-sw-undelete">Undo</button></p><p class="err" id="d-sw-err"></p>`;
      D$("d-sw-undelete").onclick = () => {DET.deletedId = null; reviewSweepFind(id, "clear");};
      return;
    }
    const covered = DET.boxSaved === id;
    D$("d-detail").innerHTML = `<p class="help">${covered
      ? "With the corrected box this logo overlaps a model's box: it counts as found by that model, no longer as a sweep miss."
      : "That sweep find is gone (a newer sweep replaced it)."}</p>` +
      (covered ? `<p><button class="plain" id="d-box-undo">Undo: back to the VLM's box</button></p><p class="err" id="d-box-err"></p>` : "");
    D$("d-box-undo")?.addEventListener("click", () => saveSweepBox(id, {reset: true}));
    return;
  }
  const left = v.sweep.filter((x) => !x.review && x.miss_id !== id).length;
  const editing = DET.boxDraft?.id === id;
  D$("d-detail").innerHTML = (editing ? `<canvas id="d-sw-preview" title="Preview of the corrected box (saved crops are cut on the server)"></canvas>`
    : `<img src="${dEsc(s.crop)}" alt="sweep find ${dEsc(id)}">`) +
    `<div class="row"><b>sweep find ${dEsc(id)}</b><span class="help">${Math.round(s.x2 - s.x1)}×${Math.round(s.y2 - s.y1)} px${editing ? " (saved box)" : ""}</span></div>` +
    `<p>The VLM <span class="det-mid" title="${dEsc(v.report.judge)}">${dEsc((v.report.judge || "").split(":").pop())}</span> ` +
    `found <b>${dEsc(s.brand || "an unnamed logo")}</b> outside every model's box <span class="help">(${dEsc(s.confidence)})</span></p>` +
    (s.visible_text ? `<p class="help">visible text: ${dEsc(s.visible_text)}</p>` : "") +
    `<p>Status: <b>${dEsc(SWEEP_STATE[s.review || "pending"])}</b></p>` + sweepBoxSection(s) +
    `<p class="row"><button class="act" id="d-sw-accept" ${s.review === "accept" ? "disabled" : ""} title="Keep it: a logo every model missed (FN for each)">✓ Real logo, missed</button>` +
    `<button class="act" id="d-sw-reject" ${s.review === "reject" ? "disabled" : ""} title="The VLM was wrong: drop this find from every count (stays on the image, faint)">✗ Not a logo — remove</button>` +
    `<button class="plain" id="d-sw-delete" title="Delete this box completely: not counted, not drawn, not listed (restore from the summary line)">🗑 Delete</button>` +
    (s.review ? `<button class="plain" id="d-sw-clear" title="Back to not reviewed (counts as FN)">undo</button>` : "") + `</p>` +
    (left ? `<p><button class="plain" id="d-sw-next">next unreviewed (${left} left) →</button></p>` : "") +
    `<p class="err" id="d-sw-err"></p>`;
  for (const [btn, decision] of [["d-sw-accept", "accept"], ["d-sw-reject", "reject"], ["d-sw-delete", "delete"], ["d-sw-clear", "clear"]]) {
    const el = D$(btn);
    if (el) el.onclick = () => reviewSweepFind(id, decision);
  }
  D$("d-sw-next")?.addEventListener("click", nextSweepFind);
  D$("d-box-save")?.addEventListener("click", () => saveSweepBox(id, DET.boxDraft));
  D$("d-box-cancel")?.addEventListener("click", () => {DET.boxDraft = null; renderStage(); renderDetail();});
  D$("d-box-reset")?.addEventListener("click", () => saveSweepBox(id, {reset: true}));
  if (editing) drawBoxPreview();
}

// The crop of the box being dragged, cut in the browser from the image already shown.
function drawBoxPreview() {
  const canvas = D$("d-sw-preview"), img = D$("d-img"), b = DET.boxDraft;
  if (!canvas || !b || !img.naturalWidth) return;
  const scale = img.naturalWidth / DET.meta.width, w = Math.max(1, b.x2 - b.x1), h = Math.max(1, b.y2 - b.y1);
  const fit = Math.min(1, 600 / w, 440 / h);  // enough pixels for the panel; CSS sizes it
  canvas.width = Math.round(w * fit); canvas.height = Math.round(h * fit);
  canvas.getContext("2d").drawImage(img, b.x1 * scale, b.y1 * scale, w * scale, h * scale, 0, 0, canvas.width, canvas.height);
  const size = D$("d-box-size");
  if (size) size.textContent = boxText(b);
}

// ---- correcting a sweep find's box ----
const boxText = (b) => `${Math.round(b.x1)},${Math.round(b.y1)} → ${Math.round(b.x2)},${Math.round(b.y2)} (${Math.round(b.x2 - b.x1)}×${Math.round(b.y2 - b.y1)} px)`;

function sweepBoxSection(s) {
  const draft = DET.boxDraft?.id === s.miss_id ? DET.boxDraft : null;
  return `<h4>Box</h4><p class="help">Drag the box on the image to move it, a corner to resize it. ` +
    `If it then overlaps a model's box, the logo counts as found by that model, not missed.</p>` +
    `<p><span id="d-box-size">${boxText(draft || s)}</span>${s.box_edited && !draft ? ` <span class="help">· corrected by you (the VLM's: ${boxText(s.vlm_box)})</span>` : ""}</p>` +
    (draft ? `<p class="row"><button class="act" id="d-box-save">Save box</button><button class="plain" id="d-box-cancel">Cancel</button></p>`
      : s.box_edited ? `<p><button class="plain" id="d-box-reset" title="Use the box the VLM gave again">Reset to the VLM's box</button></p>` : "") +
    `<p class="err" id="d-box-err"></p>`;
}

// Pointer on the selected sweep find: "move" drags the box, a corner resizes it.
function startBoxDrag(ev) {
  const h = ev.target.dataset?.h, id = DET.sel?.startsWith("sweep:") ? DET.sel.slice(6) : null;
  const found = id && DET.view.sweep.find((x) => x.miss_id === id);
  if (!h || !found) return;
  ev.preventDefault();
  const svg = D$("d-svg"), toImage = (e) => new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const start = toImage(ev), from = DET.boxDraft?.id === id ? {...DET.boxDraft} : {id, x1: found.x1, y1: found.y1, x2: found.x2, y2: found.y2};
  const W = DET.meta.width, H = DET.meta.height, clamp = (v, hi) => Math.min(hi, Math.max(0, v));
  let frame = null;
  svg.setPointerCapture(ev.pointerId);
  svg.onpointermove = (e) => {
    const p = toImage(e), dx = p.x - start.x, dy = p.y - start.y, b = {...from};
    if (h === "move") {
      const w = from.x2 - from.x1, hgt = from.y2 - from.y1;
      b.x1 = clamp(from.x1 + dx, W - w); b.y1 = clamp(from.y1 + dy, H - hgt); b.x2 = b.x1 + w; b.y2 = b.y1 + hgt;
    } else {
      if (h.includes("w")) b.x1 = clamp(from.x1 + dx, W); else b.x2 = clamp(from.x2 + dx, W);
      if (h.includes("n")) b.y1 = clamp(from.y1 + dy, H); else b.y2 = clamp(from.y2 + dy, H);
      [b.x1, b.x2] = [Math.min(b.x1, b.x2), Math.max(b.x1, b.x2)];[b.y1, b.y2] = [Math.min(b.y1, b.y2), Math.max(b.y1, b.y2)];
    }
    DET.boxDraft = b; DET.dragged = Math.abs(dx) + Math.abs(dy) > 0;
    frame ||= requestAnimationFrame(() => {
      frame = null; renderStage();
      if (!D$("d-sw-preview")) renderDetail();  // first move: the panel shows the live preview
      else drawBoxPreview();
    });
  };
  svg.onpointerup = () => {
    svg.onpointermove = svg.onpointerup = null;
    if (DET.dragged) renderDetail();
  };
}

async function saveSweepBox(id, box) {
  if (!box) return;
  const {x1, y1, x2, y2, reset} = box;
  try {
    await detApi("/api/det/sweep_box", {}, reset ? {miss_id: id, reset: true} : {miss_id: id, x1, y1, x2, y2});
    DET.boxDraft = null;
    DET.boxSaved = id;
    await loadDetView(true);  // coverage and counts change with the box
  } catch (err) {
    D$("d-box-err").textContent = err.message;
  }
}

async function reviewSweepFind(id, decision) {
  if (decision === "delete") DET.deletedId = id;
  try {
    await detApi("/api/det/sweep_review", {}, {miss_id: id, decision, judge: DET.view.report.judge});
    await loadDetView(true);  // counts change: rejected finds stop being FN
  } catch (err) {
    D$("d-sw-err").textContent = err.message;
  }
}

// The next unreviewed sweep find after the selected one (wraps around).
// Objects nobody has a verdict on (no judge, no override of yours): not in the counts yet.
const unjudgedObjects = () => DET.view.objects.filter((o) => !o.verdict);

// The next object not judged yet after the selected one (wraps around), shown on the image.
function nextUnjudgedObject() {
  const all = DET.view.objects, at = all.findIndex((o) => o.object_id === DET.sel);
  const next = [...all.slice(at + 1), ...all.slice(0, at + 1)].find((o) => !o.verdict);
  if (!next) return;
  if (D$("d-show").value !== "__objects") {D$("d-show").value = "__objects"; DET.filter = null;}
  selectObject(next.object_id);
  D$("d-stage").scrollIntoView({behavior: "smooth", block: "nearest"});
}

function nextSweepFind() {
  const all = DET.view.sweep, at = all.findIndex((x) => `sweep:${x.miss_id}` === DET.sel);
  const next = [...all.slice(at + 1), ...all.slice(0, at + 1)].find((x) => !x.review);
  if (!next) return;
  if (boxMode() === "id") setBoxMode("det");
  selectObject(`sweep:${next.miss_id}`);
  D$("d-stage").scrollIntoView({behavior: "smooth", block: "nearest"});
}

function renderDetail() {
  if (DET.sel?.startsWith("sweep:")) {renderSweepDetail(DET.sel.slice(6)); return;}
  const v = DET.view, o = v?.objects.find((x) => x.object_id === DET.sel);
  if (!o) {D$("d-detail").innerHTML = `<p class="help">Click a box or a row of the Objects table.</p>`; return;}
  const verdicts = Object.entries(o.verdicts);
  const boxes = v.detections.filter((d) => d.object_id === o.object_id);
  const left = unjudgedObjects().filter((x) => x.object_id !== o.object_id).length;
  D$("d-detail").innerHTML = `<img src="/det/${encodeURIComponent(DET.run)}/crops/${dEsc(o.object_id)}.jpg" alt="crop ${dEsc(o.object_id)}">` +
    `<div class="row"><b>${dEsc(o.object_id)}</b><span class="help">${Math.round(o.x2 - o.x1)}×${Math.round(o.y2 - o.y1)} px</span></div>` +
    `<h4>Models</h4><table><colgroup><col><col style="width:52px"><col style="width:76px"></colgroup>` +
    `<tr><th>label</th><th class="num">score</th><th>at t</th></tr>` +
    DET.meta.models.map((m) => {
      const mine = boxes.filter((d) => d.model === m);
      const status = o.statuses[m];
      const head = `<tr><td colspan="3" class="mrow"><div class="det-mid" title="${dEsc(m)}">${dEsc(m)}</div></td></tr>`;
      if (!mine.length) return head + `<tr><td class="help">no box</td><td></td><td>${stChip(status)}</td></tr>`;
      return head + mine.map((d) => `<tr><td>${dEsc(d.label)}${idChip(d.id_status)}</td>` +
        `<td class="num">${d.score.toFixed(2)}</td><td>${stChip(d.status === "below" ? status : d.status)}</td></tr>`).join("");
    }).join("") + `</table>` +
    `<h4>Judges</h4>` + (o.override ? `<p class="help">✎ Your verdict below is used instead of the judges.</p>` : "") + (verdicts.length ? `<table><tr><th>judge</th><th>verdict</th><th>text</th></tr>` +
      verdicts.map(([j, r]) => `<tr><td title="${dEsc(j)}${j === v.report.judge ? " (ground truth in this view)" : ""}">` +
        `<div class="det-mid">${j === v.report.judge ? "★ " : ""}${dEsc(j.split(":").pop())}</div></td><td>${dEsc(r.verdict === "identified" ? r.brand : r.verdict)}` +
        ` <span class="help">${dEsc(r.confidence)}</span></td><td class="text">${dEsc(r.visible_text)}</td></tr>`).join("") + `</table>` +
      `<p class="help">★ = judge used for the metrics (toolbar "judge").</p>`
      : `<p class="help">Not judged yet.</p>`) +
    aliasSuggestions(o, boxes) + overrideForm(o) +
    `<p><button class="act" id="d-judge-one" title="Ask the VLM picked in the toolbar about this crop only">Judge this crop</button>` +
    ` <span class="help">with ${dEsc(chosenVlm() || "?")}</span></p><p class="err" id="d-judge-one-err"></p>` +
    (left ? `<p><button class="plain" id="d-unjudged-more">next not judged (${left} left) →</button></p>` : "");
  D$("d-judge-one").onclick = judgeSelected;
  D$("d-unjudged-more")?.addEventListener("click", nextUnjudgedObject);
  D$("d-detail").querySelectorAll("[data-alias]").forEach((b) => b.onclick = () => saveAlias(b.dataset.brand, b.dataset.alias));
  D$("d-ov-save").onclick = () => saveOverride(o.object_id, D$("d-ov-verdict").value, D$("d-ov-brand").value);
  D$("d-ov-clear")?.addEventListener("click", () => saveOverride(o.object_id, "clear", ""));
  D$("d-ov-verdict").onchange = () => D$("d-ov-brand").disabled = D$("d-ov-verdict").value !== "identified";
}

// The judge named the brand differently from a model's label on this object (scored as a
// wrong brand): one click saves "judge name = label" for every run and suite.
function aliasSuggestions(o, boxes) {
  const judged = o.verdicts[DET.view.report.judge];
  if (o.override || judged?.verdict !== "identified" || !judged.brand) return "";
  const labels = [...new Set(boxes.filter((d) => d.id_status === "fp_wrong_brand").map((d) => d.label))];
  if (!labels.length) return "";
  return `<h4>Same brand?</h4><p class="help">The judge said <b>${dEsc(judged.brand)}</b>; these labels count as a wrong brand. ` +
    `If they are the same brand, save it once: it applies to every image, run and suite (brand_aliases.toml).</p>` +
    labels.map((l) => `<p><button class="plain" data-brand="${dEsc(judged.brand)}" data-alias="${dEsc(l)}">` +
      `“${dEsc(judged.brand)}” = ${dEsc(l)}</button></p>`).join("") + `<p class="err" id="d-alias-err"></p>`;
}

// Your verdict for this object: wins over every judge (metrics, boxes, tables).
function overrideForm(o) {
  const ov = o.override, judged = o.verdicts[DET.view.report.judge];
  const verdict = ov?.verdict || judged?.verdict || "identified";
  const brand = ov?.brand || judged?.brand || o.candidates.find((c) => !["logo"].includes(c)) || "";
  const opts = ["identified", "unrecognisable", "not_a_logo"].map((x) => `<option ${x === verdict ? "selected" : ""}>${x}</option>`).join("");
  return `<h4>Your verdict</h4>` +
    (ov ? `<p><b>${dEsc(ov.verdict === "identified" ? ov.brand : ov.verdict)}</b> <span class="help">(${dEsc(ov.ts)}): used instead of every judge</span> ` +
      `<button class="plain" id="d-ov-clear" title="Hand this object back to the judge">Clear</button></p>` :
      `<p class="help">Set when the judge is wrong on this object; it wins over every judge.</p>`) +
    `<p><select id="d-ov-verdict">${opts}</select> <input id="d-ov-brand" list="d-ov-labels" size="18" placeholder="brand" ` +
    `value="${dEsc(brand)}" ${verdict === "identified" ? "" : "disabled"}><datalist id="d-ov-labels">` +
    o.candidates.map((c) => `<option value="${dEsc(c)}">`).join("") + `</datalist> <button class="act" id="d-ov-save">Save</button></p>` +
    `<p class="err" id="d-ov-err"></p>`;
}

async function saveOverride(objectId, verdict, brand) {
  try {
    await detApi("/api/det/override", {}, {object_id: objectId, verdict, brand});
    await loadDetView(true);
  } catch (err) {D$("d-ov-err").textContent = err.message;}
}

async function saveAlias(brand, label) {
  try {
    await detApi("/api/det/alias", {}, {brand, label});
    await loadDetView(true);
  } catch (err) {D$("d-alias-err").textContent = err.message;}
}

// ---- report ----
function renderReport() {
  const r = DET.view.report;
  D$("d-counts-help").textContent = `At score ≥ ${thrText(r.thresholds)}. FP includes second boxes on one object; FN includes sweep misses. ` +
    "Recall is relative: logos no model boxed are not counted. FPR = FP / (FP + TN) over judged candidates.";
  D$("d-tiles").innerHTML = r.models.map((m, i) =>
    `<div class="tile"><div class="k" title="${dEsc(m.model)} at score ≥ ${m.threshold.toFixed(2)}"><i style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${modelColor(i)}"></i> <span class="det-mid" style="display:inline">${dEsc(m.model)}</span></div>` +
    `<div class="v">${dPct(m.precision)} <span class="s">precision ${helpTip("precision")}</span></div>` +
    `<div class="s">recall (rel.) ${helpTip("recall")} ${dPct(m.recall)} · F1 ${helpTip("f1")} ${m.f1 == null ? "n/a" : m.f1.toFixed(3)} · FPR ${helpTip("fpr")} ${dPct(m.fpr)}</div>` +
    `<div class="s">${m.emitted} boxes · identification: precision ${helpTip("id_precision")} ${dPct(m.id_precision)} · recall ${helpTip("id_recall")} ${dPct(m.id_recall)} · ` +
    `end-to-end ${helpTip("e2e_recall")} ${dPct(m.e2e_recall)}</div></div>`).join("");
  const S = ["tp", "fp", "fn", "tn"];
  D$("d-st-legend").innerHTML = S.map((s) => `<span title="${dEsc(ST_HINTS[s])}"><i style="background:var(--st-${s})"></i>${ST_NAMES[s]}</span>`).join("");
  stackRows(D$("d-counts"), "det", r.models, S.map((s) => ({
    key: s, field: s, name: ST_NAMES[s], color: `var(--st-${s})`,
    note: (m) => s === "fp" && m.fp_duplicate ? ` (${m.fp_duplicate} duplicate)` : s === "fn" && m.fn_sweep ? ` (${m.fn_sweep} from sweep)` : ""
  })),
    (m) => m.unjudged ? ` · ${m.unjudged} not judged` : "");
  const I = Object.keys(ID_NAMES);
  D$("d-id-legend").innerHTML = I.map((s) => `<span title="${dEsc(ID_HINTS[s])}"><i style="background:var(${ID_VARS[s]})"></i>${ID_NAMES[s]}</span>`).join("") +
    `<span title="${dEsc(ID_MISSED.hint)}"><i style="background:${ID_MISSED.color}"></i>${ID_MISSED.name}</span>`;
  const idModels = r.models.map((m) => ({...m, id_not_detected: idMissed(m, r)}));
  stackRows(D$("d-id-counts"), "id", idModels, [
    ...I.map((s) => ({key: s, field: `id_${s}`, name: ID_NAMES[s], color: `var(${ID_VARS[s]})`, note: () => ""})),
    {key: ID_MISSED.key, field: "id_not_detected", name: ID_MISSED.name, color: ID_MISSED.color, note: () => ` of ${r.n_identified} identified`},
  ], () => "");
  renderCurve();
  const rows = DET.view.objects.map((o) => ({
    ...o, candidates_s: o.candidates.join(", "), score_max: o.score,
    judged: o.verdict ? `${o.override ? "✎ " : ""}${o.verdict.verdict === "identified" ? o.verdict.brand : o.verdict.verdict}` : "", text: o.verdict?.visible_text || "",
    confidence: o.verdict?.confidence || "", ...Object.fromEntries(DET.meta.models.map((m) => [`st_${m}`, o.statuses[m]]))
  }));
  detTable(D$("d-objects"), rows, tipped([
    {key: "object_id", label: "object"}, {key: "candidates_s", label: "candidate labels"}, {key: "score_max", label: "best score"},
    {key: "judged", label: "judge saw"}, "confidence", {key: "text", label: "visible text"},
    ...DET.meta.models.map((m) => ({
      key: `st_${m}`, label: m.slice(0, 8), html: (x) => stChip(x.statuses[m]),
      tip: `${m}: its outcome on this object at score ≥ ${modelThr(m).toFixed(2)}. TP = boxed a logo · FP = boxed a non-logo · ` +
        "FN = missed a logo · TN = left a non-logo alone · not judged = the judge has not seen it yet."
    })),
  ], OBJECT_HELP), (row) => {selectObject(row.object_id); D$("d-stage").scrollIntoView({behavior: "smooth", block: "nearest"});});
  if (DET.sel) selectObject(DET.sel);
}

// One stacked bar per model (id above, counts below); widths share one scale per chart.
// series: [{key, field, name, color, note(m)}]; a segment click filters the image to it.
function stackRows(el, kind, models, series, extra) {
  const total = (m) => series.reduce((a, s) => a + m[s.field], 0);
  const f = DET.filter;
  el.innerHTML = models.map((m) => {
    const segs = series.filter((s) => m[s.field]).map((s) => {
      const on = f && f.model === m.model && f.kind === kind && f.key === s.key;
      return `<span class="${on ? "on" : ""}" data-model="${dEsc(m.model)}" data-key="${s.key}" data-name="${dEsc(s.name)}" style="flex:${m[s.field]};background:${s.color}" ` +
        `title="${dEsc(m.model)} · ${dEsc(s.name)}: ${m[s.field]}${s.note(m)} (click: show on the image)"></span>`;
    }).join("");
    // grid-row: a model's detection and identification cards share a row (wide screens).
    return `<div style="--row:${models.indexOf(m) + 4}"><div class="lbl" title="${dEsc(m.model)}">${dEsc(m.model)}</div>` +
      (total(m) ? `<div class="stack">${segs}</div>`
        : `<p class="help" style="margin:6px 0 4px">nothing to score${kind === "id" ? ": no detected logos" : ""}</p>`) +
      `<div class="val">${series.map((s) => `${dEsc(s.name)} ${m[s.field]}`).join(" · ")}${extra(m)}</div></div>`;
  }).join("");
  el.querySelectorAll(".stack span").forEach((seg) => seg.onclick = () =>
    setFilter({model: seg.dataset.model, kind, key: seg.dataset.key, name: seg.dataset.name}));
}

// Three series per model chart; colour and dash both differ, so neither carries it alone.
const CURVE_SERIES = [
  {key: "precision", name: "precision", color: "var(--m0)", dash: ""},
  {key: "recall", name: "recall (rel.)", color: "var(--m1)", dash: "7 4"},
  {key: "id_precision", name: "identification precision", color: "var(--m2)", dash: "2 3"},
];

function renderCurve() {
  const box = D$("d-curve"), r = DET.view.report, models = DET.meta.models;
  if (!DET.curve.length) {box.innerHTML = "<p class='help'>No curve yet.</p>"; return;}
  const W = 420, H = 240, L = 34, R = 12, T = 10, B = 30, pw = W - L - R, ph = H - T - B;
  const x = (t) => L + t * pw, y = (v) => T + (1 - v) * ph;
  const path = (pts, key) => pts.reduce((acc, p) => {
    if (p[key] == null) return {d: acc.d, pen: false};
    return {d: acc.d + `${acc.pen ? "L" : "M"}${x(p.threshold).toFixed(1)},${y(p[key]).toFixed(1)}`, pen: true};
  }, {d: "", pen: false}).d;
  const grid = [0, 0.25, 0.5, 0.75, 1].map((g) =>
    `<line x1="${L}" x2="${L + pw}" y1="${y(g)}" y2="${y(g)}" style="stroke:var(--line)"/>` +
    `<text x="${L - 5}" y="${y(g) + 4}" text-anchor="end" font-size="10" style="fill:var(--muted)">${g}</text>` +
    `<text x="${x(g)}" y="${H - B + 14}" text-anchor="middle" font-size="10" style="fill:var(--muted)">${g}</text>`).join("");
  box.innerHTML = models.map((m, i) => {
    const pts = DET.curve.filter((p) => p.model === m);
    const lines = CURVE_SERIES.map((c) => `<path d="${path(pts, c.key)}" fill="none" style="stroke:${c.color}" stroke-width="2.25" stroke-dasharray="${c.dash}" stroke-linecap="round"/>`).join("");
    return `<div class="det-curve"><h4 title="${dEsc(m)}">${dEsc(m)}</h4>` +
      `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${dEsc(m)}: precision, recall and identification precision vs threshold">${grid}` +
      `<line x1="${x(r.thresholds[m] ?? r.threshold)}" x2="${x(r.thresholds[m] ?? r.threshold)}" y1="${T}" y2="${T + ph}" style="stroke:var(--muted)" stroke-dasharray="2 3"/>` +
      `${lines}<line class="cross" x1="0" x2="0" y1="${T}" y2="${T + ph}" style="stroke:var(--text)" visibility="hidden"/>` +
      `<text x="${L + pw / 2}" y="${H - 2}" text-anchor="middle" font-size="10" style="fill:var(--muted)">score threshold</text>` +
      `<rect class="hit" data-i="${i}" x="${L}" y="${T}" width="${pw}" height="${ph}" fill="transparent" style="cursor:crosshair"/></svg>` +
      `<div class="tip hidden"></div></div>`;
  }).join("");
  D$("d-curve-legend").innerHTML = CURVE_SERIES.map((c) =>
    `<span><svg width="26" height="10" style="vertical-align:middle;margin-right:5px"><line x1="1" x2="25" y1="5" y2="5" style="stroke:${c.color}" stroke-width="2.25" stroke-dasharray="${c.dash}" stroke-linecap="round"/></svg>${c.name} ${helpTip(c.key)}</span>`).join("") +
    `<span>· dotted grey line: current threshold</span>`;
  const charts = [...box.querySelectorAll(".det-curve")];
  const at = (ev, svg) => {
    const pt = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM().inverse());
    return Math.min(1, Math.max(0, Math.round(100 * (pt.x - L) / pw) / 100));
  };
  // Hovering one chart moves the crosshair and value box in all of them.
  const showAt = (t) => charts.forEach((chart, i) => {
    const cross = chart.querySelector(".cross"), tip = chart.querySelector(".tip");
    cross.setAttribute("x1", x(t)); cross.setAttribute("x2", x(t)); cross.setAttribute("visibility", "visible");
    const p = DET.curve.find((q) => q.model === models[i] && Math.abs(q.threshold - t) < 1e-9);
    tip.innerHTML = p ? `<b>score ≥ ${t.toFixed(2)}</b><br>P ${dPct(p.precision)} · R ${dPct(p.recall)} · ID P ${dPct(p.id_precision)}<br>TP ${p.tp} · FP ${p.fp}` : "";
    tip.classList.toggle("hidden", !p);
    const svgBox = chart.querySelector("svg").getBoundingClientRect(), cb = chart.getBoundingClientRect();
    const px = svgBox.left - cb.left + (x(t) / W) * svgBox.width;
    tip.style.left = `${Math.max(0, Math.min(px + 10, cb.width - tip.offsetWidth - 2))}px`;
    tip.style.top = `${svgBox.top - cb.top + 8}px`;
  });
  const hide = () => charts.forEach((chart) => {
    chart.querySelector(".cross").setAttribute("visibility", "hidden");
    chart.querySelector(".tip").classList.add("hidden");
  });
  charts.forEach((chart) => {
    const svg = chart.querySelector("svg"), hit = chart.querySelector(".hit");
    hit.onmousemove = (ev) => showAt(at(ev, svg));
    hit.onmouseleave = hide;
    hit.onclick = (ev) => {
      DET.thr[models[Number(hit.dataset.i)]] = at(ev, svg);
      renderModelSliders(); history.replaceState(null, "", tabHash("det")); scheduleView();
    };
  });
}

// ---- review job & new run ----
// "review" judges the crops, "sweep" asks for logos outside every box; one job per run.
async function startDetJob(kind, extra) {
  const judge = chosenVlm();
  if (!judge) {alert("Pick a VLM (provider:model)."); return;}
  try {
    await detApi(`/api/det/${kind}`, {}, {judge, ...extra});
    watchDetReview(true);
  } catch (err) {alert(err.message);}
}

async function watchDetReview(started = false) {
  if (DET.polling || !DET.run) return;
  DET.polling = true;
  let saw = started;
  try {
    for (; ;) {
      const [job, prog] = await Promise.all([detApi("/api/det/job"), detApi("/api/det/progress")]);
      const running = job.status === "running" || prog.status === "running";
      if (!running) {
        if (job.status === "error") alert(`${job.kind || "review"} failed: ${job.error}`);
        if (saw && job.kind === "sweep" && job.status === "done") alert(`Sweep with ${job.result.judge}: ${job.result.missed} logo(s) outside every box.`);
        if (saw) await selectDetRun(DET.run);
        return;
      }
      saw = true;
      D$("d-review").disabled = D$("d-sweep").disabled = true;
      D$("d-progress").classList.remove("hidden");
      loadDetSpend().catch(() => { });  // live cost of the running job
      D$("d-progress").textContent = job.kind === "sweep"
        ? `Sweeping the whole image with ${prog.judge || "…"} for logos outside every box…`
        : `Judging with ${prog.judge || "…"}: ${prog.done_units ?? 0}/${prog.total_units ?? "?"} sheets` + `${prog.errors ? ` · ${prog.errors} failed` : ""}`;
      await new Promise((r) => setTimeout(r, 1000));
    }
  } finally {
    DET.polling = false;
    D$("d-review").disabled = D$("d-sweep").disabled = false;
    D$("d-progress").classList.add("hidden");
  }
}

// `<run>_<model_id>.json` -> {run, model}; no underscore: the stem is the model.
function nameParts(path) {
  const stem = String(path).split(/[\\/]/).pop().replace(/\.[^.]*$/, "");
  const i = stem.indexOf("_");
  return i > 0 && i < stem.length - 1 ? {run: stem.slice(0, i), model: stem.slice(i + 1)} : {run: "", model: stem};
}

// Upload a picked file (the browser cannot hand over its local path) and put the server
// path into `input`; resolves to that path, or null when nothing was picked.
function pickFile(accept, input) {
  return new Promise((resolve) => {
    const picker = document.createElement("input");
    picker.type = "file"; picker.accept = accept;
    picker.onchange = async () => {
      const file = picker.files[0];
      if (!file) return resolve(null);
      D$("d-f-err").textContent = `uploading ${file.name}…`;
      try {
        const res = await fetch(`/api/det/upload?name=${encodeURIComponent(file.name)}`, {method: "POST", body: file});
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || res.statusText);
        input.value = data.path; input.title = `picked: ${file.name}`;
        D$("d-f-err").textContent = "";
        resolve(data.path);
      } catch (err) {D$("d-f-err").textContent = err.message; resolve(null);}
    };
    picker.click();
  });
}

// Fill the row's alias and the run name from the file name, unless typed by hand.
function fillFromName(row) {
  const path = row.querySelector(".path").value.trim();
  if (!path) return;
  const {run, model} = nameParts(path), alias = row.querySelector(".alias"), runInput = D$("d-f-run");
  if (!alias.value || alias.dataset.auto) {alias.value = model; alias.dataset.auto = "1";}
  if (run && (!runInput.value || runInput.dataset.auto)) {runInput.value = run; runInput.dataset.auto = "1";}
}

function addPredRow(alias = "", path = "") {
  const row = document.createElement("div");
  row.className = "pred bar";
  row.style.padding = "0";
  row.innerHTML = `<label>model <input class="alias" size="22" placeholder="alias (from file name)" value="${dEsc(alias)}"></label>` +
    `<input class="path" size="56" placeholder="/path/to/&lt;run&gt;_&lt;model_id&gt;.json" value="${dEsc(path)}">` +
    `<button class="plain pick" type="button">Choose file…</button>` +
    `<button class="plain del" type="button" title="Remove this model">✕</button>`;
  const aliasInput = row.querySelector(".alias");
  aliasInput.oninput = () => delete aliasInput.dataset.auto;
  row.querySelector(".path").onchange = () => fillFromName(row);
  row.querySelector(".pick").onclick = async () => {if (await pickFile(".json,application/json", row.querySelector(".path"))) fillFromName(row);};
  row.querySelector(".del").onclick = () => row.remove();
  D$("d-f-preds").appendChild(row);
}

function openNewRun() {
  D$("d-f-err").textContent = "";
  D$("d-f-run").oninput = () => delete D$("d-f-run").dataset.auto;
  if (!D$("d-f-preds").children.length) {addPredRow(); addPredRow();}
  D$("d-dlg").showModal();
}

async function createRun() {
  const preds = [...D$("d-f-preds").querySelectorAll(".pred")]
    .map((el) => ({alias: el.querySelector(".alias").value.trim(), path: el.querySelector(".path").value.trim()}))
    .filter((p) => p.path);
  try {
    const res = await detApi("/api/det/init", {det_run: null}, {run: D$("d-f-run").value.trim(), image: D$("d-f-image").value.trim(), preds});
    D$("d-dlg").close();
    location.hash = `#/det/run/${encodeURIComponent(res.run)}`;
  } catch (err) {D$("d-f-err").textContent = err.message;}
}

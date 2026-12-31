// ---- One image of a sample (#/sample/<sample>/<stem>): source boxes vs one model's --------
// Two colours only: the source's and the model's. Model and thresholds are the Samples page's.
const SI = {stem: null, view: null, sel: null, timer: null, seq: 0};
const SI_COLOR = {source: "var(--s-source)", target: "var(--s-target)", deleted: "var(--s-deleted)"};
const SI_OUTCOMES = {
  same: ["same", "rs-improved", "both boxed it under the same label"],
  label_differs: ["label differs", "rs-regressed", "both boxed it under different labels"],
  source_only: ["source only", "rs-regressed", "the model has no box here"],
  target_only: ["model only", "rs-regressed", "the source has no box here"],
  deleted: ["deleted in production", "", "the source had this box too, but production deleted it: not counted as a difference"],
};
const siChip = (outcome) => {
  const [label, css, hint] = SI_OUTCOMES[outcome];
  return `<span class="rs ${css}" title="${dEsc(hint)}">${label}</span>`;
};
const siHash = (stem) => `#/sample/${encodeURIComponent(SM.name)}/${encodeURIComponent(stem)}`;
const siName = (side) => side === "source" ? smSourceName(SI.view.source_model_id) : SI.view.target;

async function openSampleImage(stem) {
  if (SI.stem !== stem) {SI.sel = null; SI.view = null;}
  SI.stem = stem;
  await loadSampleImage();
}

async function loadSampleImage() {
  const name = SM.name, stem = SI.stem, seq = ++SI.seq;
  const view = await withLoading(smApi("image", {stem, target: SM.target, thresholds: thrParam(SM.thr)}), "Loading image…");
  if (seq !== SI.seq || name !== SM.name || stem !== SI.stem) return;  // a newer request
  SI.view = view;
  renderSampleImage();
}

function renderSampleImage() {
  const v = SI.view, order = SM.order, i = order.indexOf(v.stem);
  D$("si-back").href = `#/sample/${encodeURIComponent(SM.name)}`; D$("si-back").textContent = `← ${SM.name}`;
  D$("si-nav").innerHTML = i < 0 ? "" : `${i + 1}/${order.length}` +
    (i > 0 ? `<a href="${siHash(order[i - 1])}">‹ prev</a>` : "") + (i + 1 < order.length ? `<a href="${siHash(order[i + 1])}">next ›</a>` : "");
  D$("si-task").textContent = v.task_id; D$("si-task").href = v.portal_url;
  D$("si-target").innerHTML = v.targets.map((a) => `<option value="${dEsc(a)}">${dEsc(a)}</option>`).join("") || `<option value="">no model yet</option>`;
  D$("si-target").value = v.target || "";
  thresholdSliders(D$("si-thrs"), v.thresholds, (entry, t) => {
    SM.thr[entry] = t;
    clearTimeout(SI.timer);
    SI.timer = setTimeout(() => loadSampleImage().catch((e) => alert(e.message)), 120);
  }, {[SM_SOURCE]: smSourceName(v.source_model_id)});
  const count = (side) => v.boxes.filter((b) => b.side === side).length;
  D$("si-source-label").textContent = `source ${v.source_model_id} · ${count("source")} boxes`;
  D$("si-target-label").textContent = v.target ? `${v.target} · ${count("target")} boxes` : "no model run yet";
  D$("si-target-label").title = v.target_model_id || "";
  D$("si-deleted-label").textContent = `deleted in production · ${count("deleted")}`;
  D$("si-deleted-legend").classList.toggle("hidden", !count("deleted"));
  if (!v.objects.some((o) => o.object_id === SI.sel)) SI.sel = null;
  renderSampleStage(); renderSampleObjects();
}

// Source solid, model dashed on top: boxes in the same place stay visible in both colours.
// Source tags sit above their box, the model's below.
function renderSampleStage() {
  const v = SI.view, W = v.width, H = v.height, sw = Math.max(2, W / 400), fs = Math.max(11, W / 75);
  const img = D$("si-img");
  if (img.getAttribute("src") !== v.image) img.src = v.image;
  const shown = {source: D$("si-show-source").checked, target: D$("si-show-target").checked, deleted: D$("si-show-deleted").checked};
  const svg = D$("si-svg"), tags = D$("si-tags").checked;
  const rank = {deleted: 0, source: 1, target: 2};
  const boxes = v.boxes.filter((b) => shown[b.side]).sort((a, b) => rank[a.side] - rank[b.side]);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = boxes.map((b) => {
    const selected = b.object_id && b.object_id === SI.sel, faint = SI.sel && !selected;
    const w = b.x2 - b.x1, h = b.y2 - b.y1, line = selected ? sw * 1.8 : sw;
    const at = `x="${b.x1}" y="${b.y1}" width="${w}" height="${h}"`;
    const dash = {source: "", target: `${sw * 4} ${sw * 3}`, deleted: `${sw} ${sw * 2}`}[b.side];
    const name = b.side === "deleted" ? "deleted in production" : siName(b.side);
    const halo = b.side === "source" ? `<rect ${at} stroke-width="${line * 2}" style="stroke:rgba(0,0,0,.55);pointer-events:none"/>` : "";
    return `<g style="opacity:${faint ? 0.35 : 1}">${halo}<rect ${at} data-oid="${dEsc(b.object_id || "")}" stroke-width="${line}" stroke-dasharray="${dash}" style="stroke:${SI_COLOR[b.side]}">` +
      `<title>${dEsc(`${name}: ${b.label} · score ${b.score.toFixed(3)}`)}</title></rect></g>`;
  }).join("") + (tags ? boxes.filter((b) => !SI.sel || b.object_id === SI.sel).map((b) => sampleTag(b, W, H, fs, sw)).join("") : "");
  svg.querySelectorAll("rect[data-oid]").forEach((r) => r.onclick = () => {if (r.dataset.oid) selectSampleObject(r.dataset.oid);});
}

function sampleTag(b, W, H, fs, sw) {
  const text = `${b.label} ${b.score.toFixed(2)}`, width = text.length * fs * 0.56 + fs * 0.6, height = fs * 1.3;
  const above = b.y1 - height - sw, below = b.y2 + sw;
  const wanted = b.side === "target" ? (below + height <= H ? below : b.y2 - height) : (above >= 0 ? above : b.y1);
  const x = Math.max(0, Math.min(b.x1, W - width));
  return `<g style="pointer-events:none"><rect x="${x}" y="${wanted}" width="${width}" height="${height}" rx="${fs * 0.2}" style="fill:${SI_COLOR[b.side]};stroke:none"/>` +
    `<text x="${x + fs * 0.3}" y="${wanted + fs}" font-size="${fs}" style="fill:#111">${dEsc(text)}</text></g>`;
}

function renderSampleObjects() {
  const v = SI.view;
  const side = (key, name) => [
    {key: `${key}_label`, label: name, html: (o) => o[`${key}_label`] == null ? `<span class="help">no box</span>` : `<i class="s-dot" style="background:${SI_COLOR[key]}"></i> ${dEsc(o[`${key}_label`])}`},
    {key: `${key}_score`, label: "score", html: (o) => o[`${key}_score`] == null ? "" : o[`${key}_score`].toFixed(2)},
  ];
  detTable(D$("si-objects"), v.objects, [
    {key: "crop", label: "", html: (o) => `<img class="s-crop" loading="lazy" alt="" src="/det/${encodeURIComponent(smRun(v.stem))}/crops/${dEsc(o.object_id)}.jpg">`},
    ...side("source", siName("source")), ...(v.target ? side("target", v.target) : []),
    ...(v.target ? [{key: "outcome", label: "result", html: (o) => siChip(o.outcome)}] : []),
  ], (o) => {selectSampleObject(o.object_id); D$("si-stage").scrollIntoView({behavior: "smooth", block: "nearest"});});
  markSampleRow();
  const n = (outcome) => v.objects.filter((o) => o.outcome === outcome).length;
  D$("si-summary").innerHTML = !v.target ? "Run a model on the sample to compare it with the source."
    : Object.keys(SI_OUTCOMES).filter(n).map((k) => `${siChip(k)} ${n(k)}`).join(" &nbsp; ") || "Neither side has a box at these thresholds.";
}

// Click again to clear.
function selectSampleObject(oid) {
  SI.sel = SI.sel === oid ? null : oid;
  renderSampleStage(); markSampleRow();
}
function markSampleRow() {
  D$("si-objects").querySelectorAll("tr[data-i]").forEach((tr) => tr.classList.toggle("sel", SI.view.objects[Number(tr.dataset.i)]?.object_id === SI.sel));
}

for (const id of ["si-show-source", "si-show-target", "si-show-deleted", "si-tags"]) D$(id).onchange = renderSampleStage;
D$("si-target").onchange = () => {SM.target = D$("si-target").value || null; loadSampleImage().catch((e) => alert(e.message));};
document.addEventListener("keydown", (e) => {
  if (currentTab() !== "sample-image" || e.metaKey || e.ctrlKey || e.altKey || document.querySelector("dialog[open]")) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.key === "Escape" && SI.sel) {selectSampleObject(SI.sel); return;}
  const step = {ArrowRight: 1, l: 1, ArrowLeft: -1, h: -1}[e.key], i = SM.order.indexOf(SI.stem);
  if (step && i >= 0 && SM.order[i + step]) {e.preventDefault(); location.hash = siHash(SM.order[i + step]);}
});

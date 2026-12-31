// Shared by every app of the page (gallery cleanup, detection eval, regression, cost): the
// loading indicator, popup dismissal, DOM / format helpers, help texts, tooltips, tables and
// threshold sliders. Loaded first; the other scripts are classic scripts sharing its globals.

// ---- Loading indicator (any part of the page) --------------------------------------
// withLoading(promise or async fn, "Loading suite…") resolves like the work and shows a
// spinner pill while it runs; it appears only past LOADING_DELAY_MS so quick loads don't
// flicker. Overlapping loads share it (newest message shown) until the last one ends.
const LOADING_DELAY_MS = 250;
const loadingJobs = [];
let loadingTimer = null;
function renderLoading() {
  const el = document.getElementById("loading");
  if (!loadingJobs.length) {clearTimeout(loadingTimer); loadingTimer = null; el.hidden = true; return;}
  document.getElementById("loading-text").textContent = loadingJobs[loadingJobs.length - 1].label;
  loadingTimer ||= setTimeout(() => {loadingTimer = null; if (loadingJobs.length) el.hidden = false;}, LOADING_DELAY_MS);
}
async function withLoading(work, label = "Loading…") {
  const job = {label};
  loadingJobs.push(job); renderLoading();
  try {
    return await (typeof work === "function" ? work() : work);
  } finally {
    loadingJobs.splice(loadingJobs.indexOf(job), 1); renderLoading();
  }
}

// View-only popups close on a click outside them (the backdrop) as well as on Esc (native).
// Form dialogs keep Esc only, so a stray click does not lose what was typed.
for (const id of ["dlg", "r-log"]) {
  const dialog = document.getElementById(id);
  dialog.addEventListener("click", (e) => {
    const r = dialog.getBoundingClientRect();
    const inside = e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
    if (e.target === dialog && !inside) dialog.close();
  });
}

// ---- DOM, format and table helpers -------------------------------------------------------

const D$ = (id) => document.getElementById(id);
const dEsc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const dPct = (x) => x == null ? "n/a" : `${(100 * x).toFixed(1)}%`;
const ST_NAMES = {tp: "TP", fp: "FP", fn: "FN", tn: "TN", duplicate: "DUP", unjudged: "not judged"};
const ST_HINTS = {
  unjudged: "object not judged yet: run the judge", tp: "box on a real logo", fp: "box on something that is not a logo", fn: "logo without a box ≥ t",
  tn: "non-logo candidate the model kept below t", duplicate: "second box on the same object"
};
// Identification outcomes reuse the status colour slots (own chart, own legend, text tags).
const ID_NAMES = {tp: "TP", fp_wrong_brand: "FP wrong brand", fp_unrecognisable: "FP unverified", fn: "FN", tn: "TN"};
const ID_VARS = {tp: "--st-tp", fp_wrong_brand: "--st-fp", fp_unrecognisable: "--st-duplicate", fn: "--st-fn", tn: "--st-tn"};
const ID_HINTS = {
  tp: "label names the brand the judge identified", fp_wrong_brand: "label names another brand",
  fp_unrecognisable: "label names a brand, judge found the logo unrecognisable", fn: "generic label on a logo the judge identified",
  tn: "generic label on an unrecognisable logo: no claim"
};
// Identification bar: identified logos the model has no box >= t on (not in ID_NAMES: no box).
const ID_MISSED = {
  key: "not_detected", name: "not detected", color: "color-mix(in srgb, var(--muted) 45%, transparent)",
  hint: "logos the judge identified (incl. branded sweep finds) that this model did not box at its threshold"
};
const idMissed = (m, r) => Math.max(0, r.n_identified - (m.id_tp + m.id_fp_wrong_brand + m.id_fn));
const idChip = (s) => s ? ` <span class="help" title="${dEsc(ID_HINTS[s])}">ID ${dEsc(ID_NAMES[s])}</span>` : "";
// Metric definitions: one source for every ⓘ tooltip (run cards, model panel, run detail, curves).
const METRIC_HELP = {
  precision: "Detection precision = TP / (TP + FP).\nOf the model's boxes with score ≥ t, the share on something the judge called a logo (identified or unrecognisable). " +
    "FP = boxes on non-logos, plus a second box on an object already boxed (duplicate).",
  recall: "Detection recall (relative) = TP / (TP + FN).\nOf the logos in the candidate pool, the share the model boxed at score ≥ t. " +
    "The pool is every object any model boxed (at any score) that the judge called a logo, plus logos the whole-image sweep found. " +
    "Relative: logos no model boxed and the sweep missed are not counted, so this is an upper bound on true recall.",
  f1: "F1 = 2 · P · R / (P + R).\nHarmonic mean of detection precision and relative recall: high only when both are.",
  fpr: "False positive rate = FP / (FP + TN).\nOf the judged non-logo candidates (things at least one model boxed), the share this model boxed at score ≥ t. " +
    "TN = non-logo candidates it has no box ≥ t on. Background nobody boxed is not counted, so this is a rate over hard negatives, not over the whole image.",
  id_precision: "Identification precision = ID TP / (ID TP + ID FP).\nOf the detected logos whose label names a brand, the share naming the brand the judge identified. " +
    "ID FP = another brand (wrong brand), or a brand named on a logo the judge found unrecognisable (unverified). Uses the label of the model's top box on the object.",
  id_recall: "Identification recall = ID TP / (ID TP + wrong brand + ID FN).\nOf the logos the model detected and the judge identified, the share it named right. " +
    "ID FN = a generic 'logo' label on an identified logo. Logos it never boxed are not counted here (they are detection FNs).",
  e2e_recall: "End-to-end recall = ID TP / every logo the judge identified.\nFound and named right, out of all identified logos in the pool (plus branded sweep finds): " +
    "the share of nameable logos this model fully gets. Penalised by both detection misses and wrong names.",
};
const helpTip = (k) => `<span class="mhelp" tabindex="0" role="button" data-help="${dEsc(METRIC_HELP[k])}" aria-label="${dEsc(METRIC_HELP[k])}">ⓘ</span>`;

// One floating tooltip for every [data-help] element: instant on hover or keyboard focus,
// click / tap pins it (native title tooltips are slow and absent on touch).
(() => {
  const tip = document.createElement("div");
  tip.id = "help-tip"; tip.setAttribute("role", "tooltip"); tip.hidden = true;
  document.body.appendChild(tip);
  let pinned = null;
  const show = (el) => {
    tip.textContent = el.dataset.help; tip.hidden = false;
    const b = el.getBoundingClientRect(), t = tip.getBoundingClientRect();
    const left = Math.min(Math.max(8, b.left + b.width / 2 - t.width / 2), innerWidth - t.width - 8);
    const below = b.bottom + 6 + t.height < innerHeight;
    tip.style.left = `${left}px`;
    tip.style.top = `${below ? b.bottom + 6 : b.top - t.height - 6}px`;
  };
  const hide = () => {if (!pinned) tip.hidden = true;};
  const target = (e) => e.target.closest?.("[data-help]");
  document.addEventListener("mouseover", (e) => {const el = target(e); if (el && !pinned) show(el);});
  document.addEventListener("mouseout", (e) => {if (target(e)) hide();});
  document.addEventListener("focusin", (e) => {const el = target(e); if (el) show(el);});
  document.addEventListener("focusout", (e) => {if (target(e)) hide();});
  document.addEventListener("click", (e) => {
    const el = target(e);
    if (el?.classList.contains("mhelp")) {
      e.preventDefault(); e.stopPropagation();  // inside a run card: explain, don't open it
      pinned = pinned === el ? null : el;
      if (pinned) show(el); else tip.hidden = true;
    } else if (pinned) {pinned = null; tip.hidden = true;}
  }, true);
  document.addEventListener("keydown", (e) => {if (e.key === "Escape") {pinned = null; tip.hidden = true;} });
  addEventListener("scroll", () => {if (!tip.hidden) {pinned = null; tip.hidden = true;} }, true);
})();
const OTHER_JUDGE = "__other";
const DET = {
  run: null, meta: null, view: null, curve: [], sel: null, timer: null, polling: null, ready: null,
  filter: null, sorts: {}, cards: null, cardTimer: null,  // filter: {model, kind: "det" | "id", key, name} from a clicked bar segment
  thr: {}
};  // thr: score threshold per model (URL ?t=); a model not set: the runs grid's

// Score thresholds per model (or model kind) as "a:0.30,b:0.10" (API and URL ?t=) and back.
const thrParam = (o) => Object.entries(o).map(([k, v]) => `${k}:${Number(v).toFixed(2)}`).join(",");
const parseThr = (text) => Object.fromEntries((text || "").split(",").filter(Boolean).map((pair) => {
  const i = pair.lastIndexOf(":");
  return [pair.slice(0, i), Math.min(1, Math.max(0, Number(pair.slice(i + 1))))];
}).filter(([k, v]) => k && !Number.isNaN(v)));
const thrText = (o) => Object.entries(o).map(([k, v]) => `${k} ${Number(v).toFixed(2)}`).join(" · ") || "–";
const hashQuery = () => new URLSearchParams(location.hash.split("?")[1] || "");

// One "name ≥ [slider][number]" per key of `values`. Rebuilt only when the names change, so a
// slider being dragged keeps its focus; `onChange(name, t)` on every move. `labels`: text shown
// for a name instead of the name itself.
function thresholdSliders(el, values, onChange, labels = {}) {
  const names = Object.keys(values), shown = names.map((n) => labels[n] ?? n).join("|");
  el.onThreshold = onChange;
  if (el.dataset.names !== shown) {
    el.dataset.names = shown;
    const short = (n) => n.length > 14 ? `${n.slice(0, 12)}…` : n;
    el.innerHTML = names.map((n) => `<label title="${dEsc(n)}: a box counts when its score is at least this">${dEsc(labels[n] ?? short(n))} ≥ ` +
      `<input type="range" min="0" max="1" step="0.01" data-n="${dEsc(n)}">` +
      `<input type="number" min="0" max="1" step="0.01" style="width:60px" data-n="${dEsc(n)}"></label>`).join("") ||
      `<span class="help">score ≥ (no models yet)</span>`;
    el.querySelectorAll("input").forEach((input) => input[input.type === "range" ? "oninput" : "onchange"] = () => {
      const t = Math.min(1, Math.max(0, Number(input.value) || 0));
      el.querySelectorAll(`input[data-n="${CSS.escape(input.dataset.n)}"]`).forEach((x) => x.value = t);
      el.onThreshold(input.dataset.n, t);
    });
  }
  el.querySelectorAll("input").forEach((x) => {if (x !== document.activeElement) x.value = values[x.dataset.n];});
}

function stChip(s) {return `<span class="st st-${dEsc(s)}" title="${dEsc(ST_HINTS[s] || s)}">${dEsc(ST_NAMES[s] || s)}</span>`;}
const modelColor = (i) => `var(--m${i % 4})`;
const threshold = () => Number(D$("dr-thr").value);  // the runs grid's, and a model's default

async function detApi(path, params = {}, body = null) {
  const url = new URL(path, location.href);
  for (const [k, v] of Object.entries({det_run: DET.run, ...params})) if (v != null && v !== "") url.searchParams.set(k, v);
  const res = await fetch(url.pathname + url.search, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const data = await res.json().catch(() => ({error: res.statusText}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

// Sortable plain table (the gallery's `table` lives in the other script; this one is self-contained).
// Sortable table: click a header to sort (again to flip). The order is kept per table across
// re-renders (threshold changes). data-i stays the row's index in `rows`, so onRow and
// row highlighting work whatever the order.
// Drag & drop of a table's rows (`shown`: rows in display order); `onMove(rowsInNewOrder)`.
function dragRows(el, shown, onMove) {
  const trs = [...el.querySelectorAll("tr[data-i]")];
  let from = -1;
  const clear = () => trs.forEach((tr) => tr.classList.remove("drop-above", "drop-below", "dragging"));
  trs.forEach((tr, i) => {
    tr.ondragstart = (e) => {from = i; tr.classList.add("dragging"); e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", String(i));};
    tr.ondragend = () => {from = -1; clear();};
    tr.ondragover = (e) => {
      if (from < 0) return;
      e.preventDefault();
      const below = e.offsetY > tr.offsetHeight / 2;
      clear(); trs[from].classList.add("dragging"); tr.classList.add(below ? "drop-below" : "drop-above");
    };
    tr.ondrop = (e) => {
      if (from < 0) return;
      e.preventDefault();
      const below = e.offsetY > tr.offsetHeight / 2, next = [...shown], [row] = next.splice(from, 1);
      next.splice(i + (below ? 1 : 0) - (from < i ? 1 : 0), 0, row);
      from = -1; clear();
      onMove(next);
    };
  });
}

// `cols` with a header tooltip from `help` (by column key) where the column has none.
const tipped = (cols, help) => cols.map((c) => {
  const col = typeof c === "string" ? {key: c, label: c} : c;
  return help[col.key] && !col.tip ? {...col, tip: help[col.key]} : col;
});

// Header tooltips of the run detail's Objects table.
const OBJECT_HELP = {
  object_id: "Object: boxes of every model that overlap enough (IoU) are one object, judged once.",
  candidates_s: "Labels the models gave this object's boxes (shown to the judge as hints).",
  score_max: "Highest score of any box on the object, any model.",
  judged: "The judge's verdict: the brand it identified, or not_a_logo / unrecognisable. Empty: not judged yet.",
  confidence: "The judge's confidence in that verdict (low / medium / high).",
  text: "Text the judge read on the crop.",
};
// Header tooltips of every cost table (detection eval, regression, overall Cost page).
const COST_HELP = {
  ts: "When the review call batch ended (a running or killed review: its last progress).",
  kind: "App that made the calls: gallery cleanup, detection eval or regression tests.",
  run: "Run (gallery or detection eval) or suite (regression) the calls were for.",
  status: "finished · running · killed (stopped without a log entry; usage from its progress file) · error.",
  judge: "VLM that made the calls (provider:model).",
  units: "Review sheets planned (one VLM request each: crops of several objects, or one whole image for a sweep).",
  units_done: "Review sheets finished.",
  crops: "Crops (objects) sent to the judge.",
  calls: "Reviews logged (one per Run judge / Sweep / single judge).",
  requests: "Successful API requests: the ones that were billed.",
  input_tokens: "Input tokens not served from the prompt cache.",
  cache_read: "Input tokens read from the prompt cache (about a tenth of the input price).",
  cache_write: "Input tokens written to the prompt cache (priced above input).",
  output_tokens: "Tokens the judge generated.",
  usd: "Estimated cost: tokens × the reference prices below. Unpriced judges show n/a and are left out of totals.",
  usd_per_request: "Estimated cost per successful request.",
  last: "Time of the newest call.",
  input: "USD per 1M input tokens.",
  output: "USD per 1M output tokens.",
  source: "Where the price comes from.",
};
const PRICE_HELP = {
  ...COST_HELP,
  judge: "VLM (provider:model) the price applies to.",
  cache_read: "USD per 1M input tokens read from the prompt cache.",
  cache_write: "USD per 1M input tokens written to the prompt cache (5-minute rate).",
};

// `reorder(rowsInNewOrder)`: rows get a grip to drag them into a manual order; a header click
// sorts, a second flips it, a third goes back to the manual order.
function detTable(el, rows, cols, onRow = null, reorder = null) {
  if (!rows.length) {el.innerHTML = "<tr><td class='help'>Nothing yet.</td></tr>"; return;}
  const keyOf = (c) => c.key || c;
  const num = (k) => rows.every((r) => r[k] == null || typeof r[k] === "number");
  const sort = DET.sorts[el.id];
  const order = rows.map((_, i) => i);
  if (sort && cols.some((c) => keyOf(c) === sort.key)) {
    const cmp = (a, b) => {
      if (a === b) return 0;
      if (a == null) return 1;
      if (b == null) return -1;
      const o = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b), undefined, {numeric: true});
      return sort.asc ? o : -o;
    };
    order.sort((i, j) => cmp(rows[i][sort.key], rows[j][sort.key]) || i - j);
  }
  const grip = reorder ? `<th title="Drag a row by its grip to reorder"></th>` : "";
  el.innerHTML = `<tr>${grip}${cols.map((c) => {
    const k = keyOf(c), on = sort?.key === k;
    const tip = c.tip ? ` data-help="${dEsc(c.tip)}"` : "";  // instant tooltip on hover (see help-tip)
    return `<th data-k="${dEsc(k)}"${tip} class="sortable ${num(k) ? "num" : ""} ${on ? "sorted" : ""}">${dEsc(c.label ?? c)}` +
      (on ? `<span class="arrow">${sort.asc ? "▲" : "▼"}</span>` : "") + "</th>";
  }).join("")}</tr>` +
    order.map((i) => `<tr data-i="${i}"${reorder ? ' draggable="true"' : ""}>${reorder ? `<td class="grip" title="Drag to reorder">⋮⋮</td>` : ""}${cols.map((c) => {
      const k = keyOf(c), v = rows[i][k];
      const html = c.html ? c.html(rows[i]) : (typeof v === "number" && !Number.isInteger(v) ? v.toFixed(3) : dEsc(v));
      return `<td class="${num(k) ? "num" : ""}">${html}</td>`;
    }).join("")}</tr>`).join("");
  el.querySelectorAll("th[data-k]").forEach((th) => th.onclick = () => {
    const k = th.dataset.k, prev = DET.sorts[el.id], first = !num(k);
    // First click: numbers high-to-low, text A-Z; next click flips; with a manual order,
    // a third click goes back to it.
    DET.sorts[el.id] = prev?.key !== k ? {key: k, asc: first}
      : reorder && prev.asc !== first ? null : {key: k, asc: !prev.asc};
    detTable(el, rows, cols, onRow, reorder);
  });
  if (reorder) dragRows(el, order.map((i) => rows[i]), (moved) => {
    DET.sorts[el.id] = null;  // the order shown, with the move, becomes the manual order
    reorder(moved);
  });
  if (onRow) el.querySelectorAll("tr[data-i]").forEach((tr) => tr.onclick = () => onRow(rows[Number(tr.dataset.i)]));
  if (el.id === "d-objects" && DET.sel) highlightObjectRow();
}

// Once per page; every caller awaits the same setup (the Cost tab needs DET.run).
function initDet() {
  DET.ready ||= setupDet();
  return DET.ready;
}

async function setupDet() {
  D$("d-judge").onchange = () => loadDetView(true);
  // The runs grid has one threshold; a run's detail one per model (starting at the grid's).
  D$("dr-thr").oninput = () => {setThreshold(D$("dr-thr").value); scheduleCards();};
  D$("dr-thr-n").onchange = () => {setThreshold(D$("dr-thr-n").value); scheduleCards();};
  for (const id of ["dr-q", "dr-status", "dr-model", "dr-sort"]) D$(id).oninput = renderCards;
  for (const id of ["d-tags", "d-tn"]) D$(id).onchange = renderStage;
  document.querySelectorAll('input[name="d-mode"]').forEach((r) => r.onchange = () => setBoxMode(r.value));
  D$("d-show").onchange = () => {DET.filter = null; renderStage(); renderReport();};
  D$("d-review").onclick = () => startDetJob("review", {rejudge: D$("d-rejudge").checked});
  D$("d-sweep").onclick = () => startDetJob("sweep", {});
  D$("d-new").onclick = openNewRun;
  D$("d-f-add").onclick = () => addPredRow();
  D$("d-f-image-pick").onclick = () => pickFile("image/*", D$("d-f-image"));
  D$("d-vlm").onchange = () => {
    D$("d-vlm-other").classList.toggle("hidden", D$("d-vlm").value !== OTHER_JUDGE);
    if (DET.view) renderDetail();  // "Judge this crop … with <VLM>"
  };
  D$("d-vlm-other").onchange = () => DET.view && renderDetail();
  D$("d-f-create").onclick = createRun;
  const config = await detApi("/api/det/config", {det_run: null});
  fillVlm(config.judges, config.default_judge);
  setThreshold(config.default_threshold);
}

function setThreshold(value) {
  const t = Math.min(1, Math.max(0, Number(value) || 0));
  for (const id of ["dr-thr", "dr-thr-n"]) D$(id).value = t;
}

// Money, as in the Cost tabs and the run summary.
const dUsd = (v, digits = 2) => v == null ? "n/a" : `$${v.toFixed(v < 1 && digits === 2 ? 4 : digits)}`;

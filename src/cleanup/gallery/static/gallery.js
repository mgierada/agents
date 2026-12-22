// ---- Gallery cleanup (cleanup gallery): crops, labels, jobs, brand stats -----------------

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  const pref = (k, d) => {try {return Number(localStorage.getItem(k)) || d;} catch {return d;} };
  const save = (k, v) => {try {localStorage.setItem(k, v);} catch { } };
  let COLS = pref("cols", 6), ROWS = pref("rows", 10), LIMIT = COLS * ROWS;
  let HARD = new Set();
  const KEYS = {"1": "brand_match", "2": "different_brand", "3": "unrecognisable", "4": "not_a_logo"};
  let meta = null, items = [], total = 0, offset = 0, sel = 0;

  let currentRun = new URLSearchParams(location.search).get("run");
  const withRun = (path) => {
    const url = new URL(path, location.href);
    if (currentRun) url.searchParams.set("run", currentRun);
    return url.pathname + url.search;
  };

  const JOB_POLL_MS = 500;
  const JOB_BUTTONS = ["resolve", "refine", "accept-relabels"];

  async function api(path, body) {
    const res = await fetch(withRun(path), body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }

  function fillSelect(id, values) {
    const el = $(id);
    for (const v of values) el.insertAdjacentHTML("beforeend", `<option>${esc(v)}</option>`);
  }

  async function loadMeta() {
    meta = await api("/api/meta");
    if (currentRun !== meta.run) {
      currentRun = meta.run;
      const url = new URL(location.href); url.searchParams.set("run", meta.run);
      history.replaceState(null, "", url);
    }
    HARD = new Set(meta.hard_flags);
    document.title = `Gallery cleanup · ${meta.run}`;
    const d = meta.summary.decisions || {};
    $("stats").textContent = `${meta.n_crops} crops · ${meta.n_judged} judged · ${meta.n_labelled} labelled by you` +
      (meta.has_decisions ? ` · ${Object.entries(d).map(([k, v]) => `${k} ${v}`).join(" · ")}` : " · not resolved yet");
  }

  function initLayout() {
    for (const [id, cur, max] of [["cols", COLS, 12], ["rows", ROWS, 20]]) {
      $(id).innerHTML = Array.from({length: max}, (_, i) => `<option${i + 1 === cur ? " selected" : ""}>${i + 1}</option>`).join("");
      $(id).onchange = () => {
        COLS = Number($("cols").value); ROWS = Number($("rows").value); LIMIT = COLS * ROWS;
        save("cols", COLS); save("rows", ROWS); applyLayout();
        offset = Math.floor(offset / LIMIT) * LIMIT; loadItems();
      };
    }
    applyLayout();
  }

  function applyLayout() {$("grid").style.setProperty("--cols", COLS);}

  async function initFilters() {
    fillSelect("f-brand", meta.brands); fillSelect("f-verdict", meta.verdicts);
    fillSelect("f-flag", meta.flags); fillSelect("f-stratum", meta.strata);
    $("targets").innerHTML = meta.targets.map((t) => `<option value="${esc(t)}">`).join("");
    $("judges").innerHTML = meta.judges.map((j) => `<option value="${esc(j)}">`).join("");
    $("f-unit").addEventListener("search", () => {offset = 0; loadItems();});  // Enter or the clear (×) button
    for (const el of document.querySelectorAll("#filters select:not(#cols):not(#rows), #filters input"))
      el.addEventListener("change", () => {offset = 0; loadItems();});
  }

  function filters() {
    const f = {};
    for (const k of ["brand", "decision", "verdict", "flag", "stratum", "review", "labelled"]) {
      const v = $(`f-${k}`).value; if (v) f[k] = v;
    }
    if ($("f-changed").checked) f.changed = "1";
    if ($("f-disagree").checked) f.disagree = "1";
    if ($("f-unit").value.trim()) f.unit = $("f-unit").value.trim();
    return f;
  }

  function query() {return new URLSearchParams({offset, limit: LIMIT, ...filters()});}

  async function countSuggested() {
    const btn = $("accept-relabels");
    if (!meta?.has_decisions) {btn.disabled = true; btn.textContent = "Accept suggested relabels"; return 0;}
    const f = filters();
    if (f.decision && f.decision !== "suggested_relabel") {btn.disabled = true; btn.textContent = "Accept suggested relabels (0)"; return 0;}
    const {total: n} = await api(`/api/items?${new URLSearchParams({...f, decision: "suggested_relabel", offset: 0, limit: 1})}`);
    btn.disabled = n === 0; btn.textContent = `Accept suggested relabels (${n})`;
    return n;
  }

  async function loadItems() {
    const data = await withLoading(api(`/api/items?${query()}`), "Loading crops…");
    items = data.items; total = data.total; sel = Math.min(sel, Math.max(0, items.length - 1));
    $("page").textContent = total ? `${offset + 1}–${offset + items.length} of ${total}` : "0";
    render();
    countSuggested();
  }

  function chip(cls, text, title = "") {return `<span class="chip ${cls}" title="${esc(title)}">${esc(text)}</span>`;}

  function card(it, i) {
    const judge = it.judge_verdict
      ? chip(`v-${it.judge_verdict}`, it.judge_verdict.replace(/_/g, " ") + (it.judge_suggested_brand ? `: ${it.judge_suggested_brand}` : ""), it.judge) +
      ` <span class="stats">${esc(it.judge_confidence || "")}</span>`
      : `<span class="stats">not judged</span>`;
    const reviewing = it.review_status === "judging" ? ` ${chip("d-pending", "judging…", "being judged by the running review")}`
      : it.review_status === "queued" ? ` ${chip("soft", "queued", "waiting in the running review")}` : "";
    const after = it.decision
      ? chip(`d-${it.decision}`, it.decision.replace(/_/g, " ")) + (it.brand_after && it.decision !== "keep" ? ` → <b>${esc(it.brand_after)}</b>` : "") +
      (it.decision === "suggested_relabel" && it.relabel_target ? ` → <i>${esc(it.relabel_target)}?</i>` : "") +
      ` <span class="stats" title="${esc(it.reason)}">${esc(it.decided_by || "")}</span>`
      : `<span class="stats">—</span>`;
    const you = it.human
      ? chip(`v-${it.human.verdict}`, it.human.verdict.replace(/_/g, " ") + (it.human.suggested_brand ? `: ${it.human.suggested_brand}` : ""), it.human.ts)
      : `<span class="stats">—</span>`;
    const flags = (it.flags || []).map((f) => chip(HARD.has(f) ? "hard" : "soft", f)).join(" ");
    const origin = it.origin && it.origin !== "unknown"
      ? chip("soft", it.origin + (it.teacher_conf ? ` ${(+it.teacher_conf).toFixed(2)}` : "")) : "";
    return `<div class="card ${i === sel ? "sel" : ""}" data-i="${i}">
  <div class="thumb"><img loading="lazy" src="/crops/${encodeURIComponent(it.crop_id)}.jpg" alt=""></div>
  <div class="row"><span class="k">before</span><b>${esc(it.brand)}</b> ${origin}</div>
  <div class="row"><span class="k">judge</span>${judge}${reviewing}</div>
  ${it.judge_visible_text ? `<div class="row"><span class="k"></span><span class="text">“${esc(it.judge_visible_text)}”</span></div>` : ""}
  <div class="row"><span class="k">after</span>${after}</div>
  <div class="row"><span class="k">you</span>${you}</div>
  <div class="row">${flags}</div>
  <div class="row id">${esc(it.crop_id)} · ${it.box_w}×${it.box_h}px · agr ${(+it.knn_agreement).toFixed(1)} · knn ${esc(it.knn_pred)}</div>
  ${it.judge_unit_id ? `<div class="row id">unit <a href="#" data-unit="${esc(it.judge_unit_id)}" title="Show every crop of this montage">${esc(it.judge_unit_id)}</a></div>` : ""}
  <div class="btns">
    <button class="plain" data-v="brand_match">1 match</button>
    <button class="plain" data-v="different_brand">2 other</button>
    <button class="plain" data-v="unrecognisable">3 unrec.</button>
    <button class="plain" data-v="not_a_logo">4 no logo</button>
    <button class="plain" data-v="">0 clear</button>
    <button class="plain" data-h="1">h</button>
    <button class="plain" data-r="1" title="Second opinion: judge this crop again with a model you pick">↻ VLM</button>
  </div>
  <div class="other hidden"><input list="targets" placeholder="brand shown (Enter)" style="width:100%">
    <div class="err"></div></div>
  <div class="rejudge hidden"><div class="row"><input list="judges" placeholder="judge, e.g. bedrock-converse:..." style="flex:1">
    <button class="act" data-run="1">Run</button></div><div class="err"></div></div>
</div>`;
  }

  function render() {
    $("grid").innerHTML = items.map(card).join("") || `<p class="stats">No crops match.</p>`;
    for (const el of document.querySelectorAll(".card")) {
      const i = +el.dataset.i;
      el.addEventListener("click", (e) => {
        sel = i; markSel();
        const link = e.target.closest("a[data-unit]");
        if (link) {e.preventDefault(); $("f-unit").value = link.dataset.unit; offset = 0; loadItems(); return;}
        const b = e.target.closest("button");
        if (!b) return;
        if (b.dataset.h) return showHistory(items[i].crop_id);
        if (b.dataset.r) return openRejudge(i);
        if (b.dataset.run) return rejudge(i);
        label(i, b.dataset.v || null);
      });
      el.querySelector(".other input").addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter") label(i, "different_brand", e.target.value);
        if (e.key === "Escape") el.querySelector(".other").classList.add("hidden");
      });
      el.querySelector(".rejudge input").addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter") rejudge(i);
        if (e.key === "Escape") el.querySelector(".rejudge").classList.add("hidden");
      });
    }
  }

  function markSel() {
    document.querySelectorAll(".card").forEach((c) => c.classList.toggle("sel", +c.dataset.i === sel));
    document.querySelector(".card.sel")?.scrollIntoView({block: "nearest"});
  }

  const JUDGE_KEY = "gallery.secondOpinionJudge";

  function openRejudge(i) {
    const box = document.querySelector(`.card[data-i="${i}"] .rejudge`);
    box.classList.remove("hidden");
    const input = box.querySelector("input");
    let last = null;
    try {last = localStorage.getItem(JUDGE_KEY);} catch { }
    input.value = input.value || last || meta.judges.find((j) => j !== items[i].judge) || meta.default_judge;
    input.focus(); input.select();
  }

  async function rejudge(i) {
    const el = document.querySelector(`.card[data-i="${i}"]`);
    const box = el.querySelector(".rejudge"), input = box.querySelector("input"), btn = box.querySelector("button");
    const judge = input.value.trim();
    if (!judge) {box.querySelector(".err").textContent = "pick a judge"; return;}
    try {localStorage.setItem(JUDGE_KEY, judge);} catch { }
    btn.disabled = true; btn.textContent = "Judging…"; box.querySelector(".err").textContent = "";
    try {
      const res = await api("/api/rejudge", {crop_id: items[i].crop_id, judge});
      items[i] = res.item;
      el.outerHTML = card(items[i], i);
      render(); markSel(); loadSpend();
    } catch (err) {
      box.querySelector(".err").textContent = err.message;
      btn.disabled = false; btn.textContent = "Run";
    }
  }

  async function label(i, verdict, brand) {
    const el = document.querySelector(`.card[data-i="${i}"]`);
    if (verdict === "different_brand" && brand === undefined) {
      const box = el.querySelector(".other"); box.classList.remove("hidden");
      const input = box.querySelector("input"); input.value = items[i].judge_suggested_brand || ""; input.focus();
      return;
    }
    try {
      const ev = await api("/api/label", {crop_id: items[i].crop_id, verdict, suggested_brand: brand || ""});
      items[i].human = ev.verdict ? ev : null;
      if (sel < items.length - 1) sel += 1;
      render(); markSel();
    } catch (err) {
      el.querySelector(".err").textContent = err.message; el.querySelector(".other").classList.remove("hidden");
    }
  }

  // Not named `history`: that would hide window.history (used to put ?run= in the URL).
  async function showHistory(cropId) {
    const h = await api(`/api/history?crop_id=${encodeURIComponent(cropId)}`);
    const units = [...new Set(h.judgements.map((j) => j.unit_id))];
    const rows = [
      ...h.judgements.map((j) => ({ts: j.ts, who: j.judge, what: `${j.verdict}${j.suggested_brand ? ": " + j.suggested_brand : ""} (${j.confidence}) tile ${j.tile}`, extra: j.visible_text})),
      ...h.events.map((e) => ({ts: e.ts, who: "you", what: `${e.verdict || "cleared"}${e.suggested_brand ? ": " + e.suggested_brand : ""}`, extra: e.previous_verdict ? `was ${e.previous_verdict}` : ""})),
    ].sort((a, b) => a.ts.localeCompare(b.ts));
    $("dlg-body").innerHTML = `<h3>${esc(cropId)}</h3>
  <img src="/crops/${encodeURIComponent(cropId)}.jpg" style="max-height:200px">
  <table><tr><th>when</th><th>who</th><th>verdict</th><th></th></tr>
  ${rows.map((r) => `<tr><td>${esc(r.ts)}</td><td>${esc(r.who)}</td><td>${esc(r.what)}</td><td class="text">${esc(r.extra)}</td></tr>`).join("") || "<tr><td colspan=4>no history</td></tr>"}</table>
  ${units.map((u) => `<h4>What the judge saw (${esc(u)})</h4>
    <img src="${withRun(`/montages/${encodeURIComponent(u)}_refs.jpg`)}" onerror="this.remove()"><br>
    <img src="${withRun(`/montages/${encodeURIComponent(u)}.jpg`)}">`).join("")}`;
    $("dlg").showModal();
  }

  // Sortable table: click a header to sort (again to flip); ▲/▼ marks the sorted column.
  // `initial` ({key, asc}) marks an order the rows already arrive in (e.g. server ranking).
  function table(el, rows, cols, initial = null) {
    let sortKey = initial?.key ?? null, asc = initial?.asc ?? true, presorted = Boolean(initial);
    const compare = (a, b) => {
      if (a === b) return 0;
      if (a === null || a === undefined) return 1;   // empty cells last either way
      if (b === null || b === undefined) return -1;
      const order = typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b));
      return asc ? order : -order;
    };
    const draw = () => {
      const sorted = sortKey && !presorted ? [...rows].sort((a, b) => compare(a[sortKey], b[sortKey])) : rows;
      el.innerHTML = `<tr>${cols.map((c) => {
        const on = c === sortKey;
        const arrow = on ? `<span class="arrow">${asc ? "▲" : "▼"}</span>` : "";
        return `<th data-k="${c}" class="${typeof rows[0]?.[c] === "number" ? "num" : ""} ${on ? "sorted" : ""}">${c}${arrow}</th>`;
      }).join("")}</tr>` +
        sorted.map((r) => `<tr>${cols.map((c) => {
          const v = r[c]; const n = typeof v === "number";
          const cls = n ? `num ${c === "delta" ? (v > 0 ? "pos" : v < 0 ? "neg" : "") : ""}` : "";
          return `<td class="${cls}">${esc(v)}</td>`;
        }).join("")}</tr>`).join("");
      el.querySelectorAll("th").forEach((th) => th.onclick = () => {
        asc = sortKey === th.dataset.k ? !asc : typeof rows[0]?.[th.dataset.k] !== "number";
        sortKey = th.dataset.k; presorted = false; draw();
      });
    };
    draw();
  }

  const usd = (v, digits = 2) => v === null || v === undefined ? "n/a" : `$${v.toFixed(v < 1 && digits === 2 ? 4 : digits)}`;

  async function loadSpend() {
    const s = await api("/api/spend");
    $("spend").textContent = `· ≈ ${usd(s.run_usd)} spent (run) · ${usd(s.all_usd)} (all runs)` +
      (s.recent[0]?.usd_per_request != null ? ` · last ${usd(s.recent[0].usd_per_request, 5)}/call` : "");
    return s;
  }

  const duration = (s) => s < 90 ? `${Math.round(s)}s` : s < 5400 ? `${Math.round(s / 60)}m` : `${(s / 3600).toFixed(1)}h`;
  const ago = (iso) => duration(Math.max(0, (Date.now() - Date.parse(iso)) / 1000));
  const STALE_SECONDS = 300;

  async function loadProgress() {
    let p;
    try {p = await api("/api/progress");} catch {return;}
    const box = $("progress");
    if (p.status === "none") {box.classList.add("hidden"); return;}
    box.classList.remove("hidden");
    $("progress-bar").max = p.total_units || 1; $("progress-bar").value = p.done_units;
    const pct = p.total_units ? Math.round(100 * p.done_units / p.total_units) : 100;
    const elapsed = (Date.parse(p.updated) - Date.parse(p.started)) / 1000;
    const eta = p.status === "running" && p.done_units ? duration(elapsed / p.done_units * (p.total_units - p.done_units)) : null;
    const stale = p.status === "running" && (Date.now() - Date.parse(p.updated)) / 1000 > STALE_SECONDS;
    $("progress-text").innerHTML = `${esc(p.judge)} · ${p.done_units}/${p.total_units} units (${pct}%) · ${p.done_crops}/${p.total_crops} crops` +
      (p.errors ? ` · <span class="warn">${p.errors} errors</span>` : "") +
      (p.status === "running" ? (eta ? ` · ETA ${eta}` : "") : ` · <b>${esc(p.status)}</b> after ${duration(elapsed)}`) +
      ` · updated ${ago(p.updated)} ago` +
      (stale ? ` · <span class="warn">no update for ${ago(p.updated)}: stopped or stuck?</span>` : "");
  }

  const runLabel = (r) => `${r.run} · ${r.n_crops ?? "?"} crops${r.review_status === "running" ? " · reviewing…" : ""}`;

  async function loadRuns() {
    let runs;
    try {runs = await api("/api/runs");} catch {return;}
    const picker = $("run-picker");
    const names = runs.map((r) => r.run).join("\n");
    const shown = [...picker.options].map((o) => o.value).join("\n");
    if (names === shown) {
      // Same runs: only refresh the labels, so an open dropdown is not rebuilt under the user.
      runs.forEach((r, i) => {picker.options[i].textContent = runLabel(r);});
    } else {
      picker.innerHTML = runs.map((r) => `<option value="${esc(r.run)}">${esc(runLabel(r))}</option>`).join("");
    }
    markRun();
  }

  function markRun() {
    // currentRun is null on the bare homepage until /api/meta names the default run.
    if (currentRun && [...$("run-picker").options].some((o) => o.value === currentRun)) $("run-picker").value = currentRun;
  }

  async function poll() {
    await Promise.all([loadProgress(), loadSpend(), loadRuns()]);
    if ($("f-review").value && !document.querySelector(".other:not(.hidden), .rejudge:not(.hidden)")) loadItems();  // keep a review view live
  }

// ---- Brand stats tab -------------------------------------------------------------
const VERDICT_NAMES = {
  brand_match: "agrees with label", different_brand: "different brand (mislabelled)",
  unrecognisable: "unrecognisable", not_a_logo: "not a logo"
};
const fmt = (n) => (n ?? 0).toLocaleString();
const pct = (x, digits = 1) => `${(100 * (x || 0)).toFixed(digits)}%`;

// Legend items rank the brands by that verdict's share (click again to flip the order).
function legendHtml(verdicts, sorts) {
  const order = $("bs-order").value, sort = $("bs-sort").value;
  return verdicts.map((v) => {
    const on = sorts[v] === sort;
    const arrow = on ? (order === "desc" ? " ▼" : " ▲") : "";
    const hint = on ? "click to flip the order" : `rank brands by share of ${VERDICT_NAMES[v] || v}`;
    return `<span data-sort="${esc(sorts[v])}" class="${on ? "on" : ""}" title="${esc(hint)}"><i style="background:var(--v-${v})"></i>${esc(VERDICT_NAMES[v] || v)}${arrow}</span>`;
  }).join("");
}

function sortByLegend(sort) {
  if ($("bs-sort").value === sort) $("bs-order").value = $("bs-order").value === "desc" ? "asc" : "desc";
  else {$("bs-sort").value = sort; $("bs-order").value = "desc";}
  loadBrandStats().catch((err) => alert(err.message));
}

// One 100% stacked bar of verdict counts; each segment carries its own tooltip.
function stackHtml(counts, verdicts, label) {
  const total = verdicts.reduce((a, v) => a + (counts[v] || 0), 0);
  if (!total) return `<div class="stack"></div>`;
  return `<div class="stack">${verdicts.filter((v) => counts[v]).map((v) =>
    `<span style="flex:${counts[v]};background:var(--v-${v})" title="${esc(label)}\n${esc(VERDICT_NAMES[v])}: ${fmt(counts[v])} (${pct(counts[v] / total)})"></span>`).join("")}</div>`;
}

function tile(k, v, sub = "", hint = "") {
  return `<div class="tile" title="${esc(hint || `${k}: ${v}${sub ? ` (${sub})` : ""}`)}"><div class="k">${esc(k)}</div>` +
    `<div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`;
}

function showBrand(brand) {
  $("f-brand").value = brand; offset = 0;
  showTab("crops"); loadItems();
}

// Ranked brands loaded so far (Load more appends the next page) and the last response.
let bsBrands = [], bsLast = null;

function brandStatsQuery(offset) {
  return new URLSearchParams({
    sort: $("bs-sort").value, order: $("bs-order").value, top: $("bs-top").value,
    min_judged: $("bs-min").value, offset
  });
}

async function loadMoreBrands() {
  const st = await api(`/api/brand_stats?${brandStatsQuery(bsBrands.length)}`);
  bsBrands = bsBrands.concat(st.brands); bsLast = st;
  renderBrands();
}

function renderBrands() {
  const st = bsLast, V = st.verdicts;
  const sortName = $("bs-sort").selectedOptions[0].textContent;
  const asc = $("bs-order").value === "asc";
  $("bs-brands-title").textContent = `${bsBrands.length} brands by ${sortName}, ${asc ? "lowest" : "highest"} first`;
  $("bs-legend-2").innerHTML = legendHtml(V, st.verdict_sorts);
  $("bs-legend-2").querySelectorAll("span[data-sort]").forEach((el) => el.onclick = () => sortByLegend(el.dataset.sort));
  $("bs-brands-help").textContent = `${fmt(st.n_ranked)} of ${fmt(st.n_brands)} brands have ≥ ${$("bs-min").value} judged crops. Bars: verdict mix of each brand's judged crops; hover for counts.`;
  $("bs-brands").innerHTML = bsBrands.length ? bsBrands.map((b) => {
    const counts = Object.fromEntries(V.map((v) => [v, b[v]]));
    const extra = b.top_suggested ? ` · mostly → ${b.top_suggested} (${fmt(b.top_suggested_n)})` : "";
    return `<a class="lbl" data-brand="${esc(b.brand)}" title="${esc(b.brand)}: show crops">${esc(b.brand)}</a>` +
      stackHtml(counts, V, b.brand) +
      `<span class="val" title="${esc(b.brand)}${esc(extra)}">disagree ${pct(b.disagree_rate, 0)} · mislabel ${pct(b.mislabel_rate, 0)} · n=${fmt(b.judged)}</span>`;
  }).join("") : `<span class="help">No brand has enough judged crops.</span>`;
  $("bs-brands").querySelectorAll("a[data-brand]").forEach((a) => a.onclick = () => showBrand(a.dataset.brand));
  const pctCol = (x) => Math.round(1000 * (x || 0)) / 10;
  const RATE_COLS = {
    brand_match_rate: "agree_%", disagree_rate: "disagree_%", mislabel_rate: "mislabel_%",
    unrecognisable_rate: "unrecognisable_%", not_a_logo_rate: "not_a_logo_%", mislabelled: "different_brand", disagree: "disagree",
    net_change: "net_change"
  };
  const rows = bsBrands.map((b) => ({
    ...b, ...Object.fromEntries(
      Object.entries(RATE_COLS).filter(([k]) => k.endsWith("_rate")).map(([k, col]) => [col, pctCol(b[k])]))
  }));
  table($("bs-brands-table"), rows,
    ["brand", "crops", "judged", "brand_match", "different_brand", "unrecognisable", "not_a_logo", "disagree",
      "agree_%", "disagree_%", "mislabel_%", "unrecognisable_%", "not_a_logo_%",
      "top_suggested", "top_suggested_n", "relabelled_out", "relabelled_in", "after", "delta", "net_change"],
    {key: RATE_COLS[$("bs-sort").value], asc: $("bs-order").value === "asc"});
  const left = st.n_ranked - bsBrands.length;
  $("bs-more").hidden = left <= 0;
  $("bs-more").textContent = `Load ${Math.min(left, Number($("bs-top").value))} more (${fmt(left)} left)`;
}

async function loadBrandStats() {
  const st = await withLoading(api(`/api/brand_stats?${brandStatsQuery(0)}`), "Loading brand stats…");
  bsBrands = st.brands; bsLast = st;
  const o = st.overall, V = st.verdicts, judged = o.judged || 0;
  const hv = o.human_vs_vlm;
  $("bs-tiles").innerHTML = [
    tile("judged by VLM", fmt(judged), `${pct(judged / (o.crops || 1))} of ${fmt(o.crops)} crops`),
    tile("VLM agrees with label", pct(o.agree / (judged || 1)), `${fmt(o.agree)} crops`),
    tile("mislabelled (different brand)", pct(o.verdicts.different_brand / (judged || 1)), `${fmt(o.verdicts.different_brand)} crops`),
    tile("unrecognisable", pct(o.verdicts.unrecognisable / (judged || 1)), `${fmt(o.verdicts.unrecognisable)} crops`),
    tile("not a logo", pct(o.verdicts.not_a_logo / (judged || 1)), `${fmt(o.verdicts.not_a_logo)} crops`),
    tile("you vs VLM", hv.compared ? pct(hv.agree / hv.compared) : "n/a", `${fmt(hv.agree)} of ${fmt(hv.compared)} labels agree`,
      `Your labels that match the VLM's verdict` + (o.bulk_accepted ? `; ${fmt(o.bulk_accepted)} bulk-accepted relabels excluded (they copy the VLM)` : "")),
  ].join("");
  $("bs-legend").innerHTML = V.map((v) => `<span><i style="background:var(--v-${v})"></i>${esc(VERDICT_NAMES[v] || v)}</span>`).join("");
  $("bs-overall").innerHTML = `<span class="lbl">all judged crops</span>${stackHtml(o.verdicts, V, "all judged crops")}<span class="val">n=${fmt(judged)}</span>`;

  const decisions = Object.entries(o.decisions);
  const maxD = Math.max(1, ...decisions.map(([, n]) => n));
  $("bs-decisions").innerHTML = decisions.length ? decisions.map(([d, n]) =>
    `<span class="lbl">${esc(d)}</span><div><div class="hbar" style="width:${100 * n / maxD}%" title="${esc(d)}: ${fmt(n)} (${pct(n / o.crops)} of crops)"></div></div><span class="val">${fmt(n)} · ${pct(n / o.crops)}</span>`).join("")
    : `<span class="help">Run Resolve first.</span>`;

  renderBrands();

  const maxP = Math.max(1, ...st.pairs.map((p) => p.n));
  if (!st.pairs.length) $("bs-pairs").innerHTML = "<tr><td>No different_brand verdicts yet.</td></tr>";
  else {
    $("bs-pairs").innerHTML = `<tr><th>annotated brand</th><th>VLM says</th><th class="num">crops</th><th class="num">share</th></tr>` +
      st.pairs.map((p) => `<tr><td><a href="#" data-brand="${esc(p.brand)}">${esc(p.brand)}</a></td><td>${esc(p.suggested)}</td>` +
        `<td class="num">${fmt(p.n)}<span class="cellbar" style="width:${Math.round(60 * p.n / maxP)}px" title="${fmt(p.n)} crops"></span></td>` +
        `<td class="num">${pct(p.share_of_judged)}</td></tr>`).join("");
    $("bs-pairs").querySelectorAll("a[data-brand]").forEach((a) => a.onclick = (e) => {e.preventDefault(); showBrand(a.dataset.brand);});
  }
}
for (const id of ["bs-sort", "bs-order", "bs-top", "bs-min"]) $(id).onchange = loadBrandStats;
$("bs-more").onclick = () => loadMoreBrands().catch((err) => alert(err.message));

document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => {location.hash = tabHash(b.dataset.tab);});
$("prev").onclick = () => {if (offset > 0) {offset = Math.max(0, offset - LIMIT); loadItems();} };
$("next").onclick = () => {if (offset + LIMIT < total) {offset += LIMIT; loadItems();} };
$("run-picker").onchange = (e) => {
  const url = new URL(location.href);
  url.search = `?run=${encodeURIComponent(e.target.value)}`;
  location.href = url;  // fresh page: filters, paging and selection belong to the old run
};
$("accept-relabels").onclick = async () => {
  const n = await countSuggested();
  if (!n) return;
  const scope = Object.keys(filters()).length ? "matching the current filters" : "in this run";
  if (!confirm(`Accept ${n} suggested relabel(s) ${scope}?\n\nEach crop is labelled "different brand" with the judge's suggested brand (logged as "accepted (bulk)"; change any back with its buttons). Then Resolve runs.`)) return;
  try {await api("/api/accept_relabels", {filters: filters(), min_confidence: $("minconf").value}); await watchJob(true);}
  catch (err) {alert(err.message); countSuggested();}
};
$("resolve").onclick = async () => {
  try {await api("/api/resolve", {min_confidence: $("minconf").value}); await watchJob(true);}
  catch (err) {alert(err.message);}
};
$("refine").onclick = async () => {
  if (!meta?.has_decisions) {alert("Run Resolve first."); return;}
  const day = new Date().toISOString().slice(0, 10);
  const name = prompt(
    `New gallery dir name (created next to ${meta.gallery_name}).\n\nKeeps this run's keep + relabel crops under their new brand; embeddings sliced, crops linked. Then recompute kNN with highfive-models (command shown at the end).`,
    `${meta.gallery_name}__refined-${meta.run}-${day}`);
  if (!name) return;
  try {await api("/api/refine", {name: name.trim()}); await watchJob(true);}
  catch (err) {alert(err.message);}
};

// Resolve, accept relabels and refine run in the background on the server (one per run);
// poll the job until it ends, then refresh what it changed.
let watchingJob = false;
async function watchJob(started = false) {
  if (watchingJob) return;
  watchingJob = true;
  let sawRunning = started;  // on page load, a job finished earlier needs nothing
  try {
    for (; ;) {
      const job = await api("/api/job");
      if (job.status !== "running") {
        if (sawRunning) await jobEnded(job);
        return;
      }
      sawRunning = true;
      for (const id of JOB_BUTTONS) $(id).disabled = true;
      $("job").classList.remove("hidden");
      $("job-kind").textContent = job.kind;
      $("job-bar").value = job.percent;
      $("job-text").textContent = `${job.percent}% · ${job.stage} · started ${job.started.slice(11, 19)}`;
      await new Promise((r) => setTimeout(r, JOB_POLL_MS));
    }
  } finally {
    watchingJob = false;
    $("job").classList.add("hidden");
    $("resolve").disabled = false; $("refine").disabled = false;
    countSuggested();
  }
}

async function jobEnded(job) {
  if (job.status === "error") {alert(`${job.kind} failed: ${job.error}`); return;}
  if (job.kind === "refine") {
    const r = job.result;
    alert(`Refined gallery written:\n${r.gallery}\n${r.n_refined.toLocaleString()} of ${r.n_source.toLocaleString()} crops, ${r.n_brands} brands.\n\nNext, in highfive-models (training host):\n${r.analyze_command}`);
    return;
  }
  await loadMeta(); await loadItems();
}
document.addEventListener("keydown", (e) => {
  if ($("dlg").open || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if ($("tab-crops").classList.contains("hidden")) return;  // crop hotkeys only on the Crops tab
  if (e.key === "ArrowRight" || e.key === "j") {sel = Math.min(items.length - 1, sel + 1); markSel();}
  else if (e.key === "ArrowLeft" || e.key === "k") {sel = Math.max(0, sel - 1); markSel();}
  else if (e.key === "ArrowDown") {e.preventDefault(); sel = Math.min(items.length - 1, sel + COLS); markSel();}
  else if (e.key === "ArrowUp") {e.preventDefault(); sel = Math.max(0, sel - COLS); markSel();}
  else if (e.key === "n") $("next").click();
  else if (e.key === "p") $("prev").click();
  else if (e.key === "h" && items[sel]) showHistory(items[sel].crop_id);
  else if (e.key === "r" && items[sel]) {e.preventDefault(); openRejudge(sel);}
  else if (e.key === "0" && items[sel]) label(sel, null);
  else if (e.key === "a" && items[sel]?.decision === "suggested_relabel") label(sel, "different_brand", items[sel].relabel_target);
  else if (KEYS[e.key] && items[sel]) {e.preventDefault(); label(sel, KEYS[e.key]);}
});

function initGallery() {
  galleryReady ||= (async () => {
    initLayout(); loadRuns(); await loadMeta(); markRun(); poll(); setInterval(poll, 1000 * (meta.refresh_seconds || 10));
    await initFilters(); await loadItems(); watchJob();
  })();
  return galleryReady;
}

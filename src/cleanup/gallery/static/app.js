// ---- App shell: tabs, start page, routing, startup. Loaded last: startup routes at once. --

// Every view and its URL hash; showTab keeps the hash in step (replaceState: no re-route).
const TAB_HASH = {
  home: "#/", crops: "#/gallery", brands: "#/gallery/brands", log: "#/gallery/log", cost: "#/gallery/cost",
  "det-runs": "#/det", "det-cost": "#/det/cost", "all-cost": "#/cost"
};
const TAB_APP = {
  home: "home", crops: "gallery", brands: "gallery", log: "gallery", cost: "gallery", "det-runs": "det", det: "det", "det-cost": "det",
  reg: "reg", "reg-cost": "reg", sample: "sample", "sample-image": "sample", "all-cost": "cost"
};
// A run detail and a suite carry their thresholds (?t=) when any differs from the default.
const tQuery = (o) => Object.keys(o).length ? `?t=${thrParam(o)}` : "";
const detThrSet = () => Object.fromEntries(Object.entries(runThresholds()).filter(([, t]) => t !== threshold()));
const tabHash = (name) => name === "det" ? `#/det/run/${encodeURIComponent(DET.run || "")}${tQuery(detThrSet())}`
  : name === "reg" ? `#/reg/${encodeURIComponent(REG.suite || "")}${tQuery(REG.thr)}`
    : name === "reg-cost" ? `#/reg/${encodeURIComponent(REG.suite || "")}/cost`
      : name === "sample-image" ? siHash(SI.stem)
      : name === "sample" ? `#/sample${SM.name ? `/${encodeURIComponent(SM.name)}` : ""}` : TAB_HASH[name];
let CURRENT_TAB = "home";
const currentTab = () => CURRENT_TAB;

async function showTab(name) {
  CURRENT_TAB = name;
  const app = TAB_APP[name];
  for (const a of ["home", "gallery", "det", "reg", "sample", "cost"]) {
    document.body.classList.toggle(`app-${a}`, a === app);
    $(`app-${a}`)?.classList.toggle("on", a === app);
  }
  document.title = {home: "Cleanup", gallery: "Gallery cleanup", det: "Detection eval", reg: "Regression", sample: "Samples", cost: "Cost"}[app];
  // The run detail belongs to the Runs tab.
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === (name === "det" ? "det-runs" : name)));
  for (const t of Object.keys(TAB_APP)) $(`tab-${t}`).classList.toggle("hidden", t !== name);
  const hash = tabHash(name);
  if (location.hash !== hash) history.replaceState(null, "", hash);
  if (name === "det-cost") loadDetSpend().catch((err) => alert(err.message));
  if (name === "reg-cost") loadRegSpend().catch((err) => alert(err.message));
  if (name === "all-cost") loadAllSpend().catch((err) => alert(err.message));
  if (name === "cost") {
    const s = await loadSpend();
    $("cost-summary").textContent = `This run ≈ ${usd(s.run_usd)} · all runs of this gallery ≈ ${usd(s.all_usd)}` +
      (s.unpriced_judges.length ? ` · not priced (excluded): ${s.unpriced_judges.join(", ")}` : "");
    const recent = s.recent.map((r) => ({...r, usd: usd(r.usd), usd_per_request: usd(r.usd_per_request, 5)}));
    if (!recent.length) $("cost-recent").innerHTML = "<tr><td>No review calls in this run yet.</td></tr>";
    else table($("cost-recent"), recent, ["ts", "status", "judge", "units", "units_done", "crops", "requests", "input_tokens", "cache_read", "cache_write", "output_tokens", "usd", "usd_per_request"]);
    $("cost-asof").textContent = `Snapshot from ${s.prices_as_of}, standard tier, prompts under 100K tokens. ` +
      "Cache write is the 5-minute rate. ollama: free. Prices drift: check AWS / Anthropic pricing before relying on totals.";
    table($("cost-prices"), s.prices, ["judge", "input", "output", "cache_read", "cache_write", "source"]);
  }
  if (name === "brands") {
    loadBrandStats().catch((err) => alert(err.message));
    const rows = await withLoading(api("/api/brand_changes"), "Loading brand changes…");
    if (!rows.length) {$("brands").innerHTML = "<tr><td>Run Resolve first.</td></tr>"; return;}
    table($("brands"), rows, ["brand", "before", "kept", "relabelled_out", "relabelled_in", "removed", "pending", "after", "delta"]);
  }
  if (name === "log") {
    const rows = await withLoading(api("/api/changes"), "Loading change log…");
    if (!rows.length) {$("log").innerHTML = "<tr><td>No labels yet.</td></tr>"; return;}
    table($("log"), rows, ["ts", "crop_id", "brand", "previous_verdict", "verdict", "suggested_brand", "judge_verdict", "note"]);
  }
}

// ---- start page and routing --------------------------------------------------------
// #/sample[/<sample>[/<image>]] ·
// #/ start page · #/gallery[/brands|log|cost] · #/det (runs) · #/det/run/<run> · #/det/cost
let MODE = null, galleryReady = null;

function renderHome() {
  const g = MODE.gallery, d = MODE.deteval;
  $("home-gallery").classList.toggle("off", !g.available);
  $("app-gallery").classList.toggle("off", !g.available);
  $("home-gallery-note").textContent = g.available ? `${g.name} · run ${g.run} · ${g.note}` : `Not available: ${g.note.replace(/^not available: /, "")}`;
  $("home-det-note").textContent = `${d.runs} run${d.runs === 1 ? "" : "s"} in ${d.runs_dir}`;
  const r = MODE.regress || {};
  $("home-reg").classList.toggle("off", !r.available); $("app-reg").classList.toggle("off", !r.available);
  $("home-reg-note").textContent = r.available ? `suites in ${r.runs_dir} · highfive at ${r.highfive_dir}` : "Not available";
  const s = MODE.sample || {};
  $("home-sample").classList.toggle("off", !s.available); $("app-sample").classList.toggle("off", !s.available);
  $("home-sample-note").textContent = s.available ? `${s.samples} sample${s.samples === 1 ? "" : "s"} in ${s.runs_dir}` : "Not available";
}

const ROUTE_LABELS = {gallery: "Loading gallery…", reg: "Loading regression suite…", sample: "Loading samples…", det: "Loading detection eval…", cost: "Loading costs…"};
async function route() {
  const app = location.hash.split("?")[0].replace(/^#\/?/, "").split("/")[0];
  await withLoading(routeTo, ROUTE_LABELS[app] || "Loading…");
}

// Navigations so far. A slow page (regression report) can finish loading after the user has gone
// elsewhere: only the newest navigation may show its tab.
let ROUTE_SEQ = 0;
async function routeTo() {
  const seq = ++ROUTE_SEQ, outdated = () => seq !== ROUTE_SEQ;
  const [app, ...rest] = location.hash.split("?")[0].replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const t = hashQuery().get("t");  // thresholds per model kind (suite) or per model (run)
  try {
    if (app === "gallery" && MODE.gallery.available) {
      const shown = showTab({brands: "brands", log: "log", cost: "cost"}[rest[0]] || "crops");
      await initGallery();
      await shown;
    } else if (app === "reg" && MODE.regress?.available) {
      await initReg();
      if (outdated()) return;
      if (t != null) REG.thr = parseThr(t);
      const suite = rest[0] || REG.suite || REG.config.suites.find((x) => x.available)?.name;
      // The Cost subtab needs no suite report: switching to it from Runs does not reload one.
      if (rest[1] === "cost" && suite === REG.suite) showTab("reg-cost");
      else {await openSuite(suite); if (outdated()) return; showTab(rest[1] === "cost" ? "reg-cost" : "reg");}
    } else if (app === "sample" && MODE.sample?.available) {
      await initSample();
      if (outdated()) return;
      // Stepping through images keeps the sample (and its filtered order) as loaded.
      if (!rest[1] || rest[0] !== SM.name || !SM.view) await openSample(rest[0]);
      if (outdated()) return;
      if (rest[1] && rest[0] === SM.name) await openSampleImage(rest[1]);
      if (outdated()) return;
      showTab(rest[1] && rest[0] === SM.name ? "sample-image" : "sample");
    } else if (app === "cost") {
      showTab("all-cost");
    } else if (app === "det") {
      await initDet();
      if (outdated()) return;
      if (rest[0] === "cost") showTab("det-cost");
      else if (rest[0] === "run" && rest[1]) {
        if (t != null) DET.thr = {...DET.thr, ...parseThr(t)};
        await openDetRun(rest[1]);
        if (outdated()) return;
        showTab("det");
      }
      else {showTab("det-runs"); await loadCards();}
    } else {
      renderHome(); showTab("home");
    }
  } catch (err) {if (!outdated()) alert(err.message);}
}

(async () => {
  MODE = await (await fetch("/api/mode")).json();
  // Old links (?det_run=<run>) open that run's detail.
  const legacy = new URLSearchParams(location.search).get("det_run");
  if (legacy && !location.hash) history.replaceState(null, "", `${location.pathname}#/det/run/${encodeURIComponent(legacy)}`);
  window.addEventListener("hashchange", route);
  await route();
})();

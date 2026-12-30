// ---- Cost tabs: detection eval, regression suite and every app (estimated judge spend) ----

// Estimated judge spend, same source and numbers as the gallery's Cost tab.
async function loadDetSpend() {
  const run = DET.run || (await detApi("/api/det/runs", {det_run: null}))[0]?.run;
  if (!run) {D$("d-cost-summary").textContent = "No detection-eval runs yet."; return;}
  D$("d-cost-run").textContent = `run ${run}`;
  const s = await withLoading(detApi("/api/det/spend", {det_run: run}), "Loading costs…");
  if (run === DET.run) DET.spend = s;
  if (DET.view) renderSummary();
  D$("d-cost-summary").textContent = `This run ≈ ${dUsd(s.run_usd)} · all detection-eval runs ≈ ${dUsd(s.all_usd)}` +
    (s.unpriced_judges.length ? ` · not priced (excluded): ${s.unpriced_judges.join(", ")}` : "");
  const recent = s.recent.map((r) => ({...r, usd: dUsd(r.usd), usd_per_request: dUsd(r.usd_per_request, 5)}));
  detTable(D$("d-cost-recent"), recent, tipped(["ts", "status", "judge", "units", "units_done", "crops", "requests",
    "input_tokens", "cache_read", "cache_write", "output_tokens", "usd", "usd_per_request"], COST_HELP));
  D$("d-cost-asof").textContent = `Snapshot from ${s.prices_as_of}, standard tier, prompts under 100K tokens. ` +
    "Cache write is the 5-minute rate. ollama: free. Prices drift: check AWS / Anthropic pricing before relying on totals.";
  detTable(D$("d-cost-prices"), s.prices, tipped(["judge", "input", "output", "cache_read", "cache_write", "source"], PRICE_HELP));
}

const COST_ASOF = (s) => `Snapshot from ${s.prices_as_of}, standard tier, prompts under 100K tokens. ` +
  "Cache write is the 5-minute rate. ollama: free. Prices drift: check AWS / Anthropic pricing before relying on totals.";
const PRICE_COLS = ["judge", "input", "output", "cache_read", "cache_write", "source"];
const COST_COLS = ["ts", "status", "judge", "units", "units_done", "crops", "requests", "input_tokens", "cache_read", "cache_write", "output_tokens", "usd", "usd_per_request"];
const KIND_LABEL = {gallery: "gallery cleanup", deteval: "detection eval", regression: "regression tests", sample: "samples"};
const withUsd = (rows) => rows.map((r) => ({...r, usd: dUsd(r.usd), ...(r.usd_per_request !== undefined ? {usd_per_request: dUsd(r.usd_per_request, 5)} : {})}));

// A regression suite's spend: its suite reviews and the judge / sweep of single images.
async function loadRegSpend() {
  const s = await withLoading(regApi("/api/reg/spend"), "Loading costs…");
  D$("r-cost-suite").textContent = `suite ${REG.suite}`;
  D$("r-cost-summary").textContent = `This suite ≈ ${dUsd(s.run_usd)} · all suites ≈ ${dUsd(s.all_usd)}` +
    (s.unpriced_judges.length ? ` · not priced (excluded): ${s.unpriced_judges.join(", ")}` : "");
  detTable(D$("r-cost-recent"), withUsd(s.recent), tipped(COST_COLS, COST_HELP));
  document.querySelectorAll("#tab-reg-cost .cost-asof").forEach((el) => el.textContent = COST_ASOF(s));
  detTable(D$("r-cost-prices"), s.prices, tipped(PRICE_COLS, PRICE_HELP));
}

// Every served app's spend, split per app.
async function loadAllSpend() {
  const s = await withLoading(async () => (await fetch("/api/cost")).json(), "Loading costs of every app…");
  D$("c-tiles").innerHTML = [{kind: "total", usd: s.total_usd, calls: s.kinds.reduce((n, k) => n + k.calls, 0)}, ...s.kinds]
    .map((k) => `<div class="tile"><div class="k">${dEsc(KIND_LABEL[k.kind] || k.kind)}</div><div class="v">≈ ${dUsd(k.usd)}</div>` +
      `<div class="s help">${k.calls} call${k.calls === 1 ? "" : "s"}${k.requests !== undefined ? ` · ${k.requests} requests` : ""}</div></div>`).join("");
  D$("c-unpriced").textContent = s.unpriced_judges.length ? `Not priced (excluded from totals): ${s.unpriced_judges.join(", ")}` : "";
  const label = (rows) => rows.map((r) => ({...r, kind: KIND_LABEL[r.kind] || r.kind}));
  detTable(D$("c-judges"), withUsd(label(s.by_judge)), tipped(["kind", "judge", "calls", "requests", "input_tokens", "cache_read", "cache_write", "output_tokens", "usd", "last"], COST_HELP));
  D$("c-runs-n").textContent = s.n_runs > s.runs.length ? `(top ${s.runs.length} of ${s.n_runs})` : "";
  const runHash = (r) => r.kind === "gallery" ? `?run=${encodeURIComponent(r.run)}#/gallery`
    : r.kind === "deteval" ? `#/det/run/${encodeURIComponent(r.run)}` : r.kind === "sample" ? `#/sample/${encodeURIComponent(r.run)}` : `#/reg/${encodeURIComponent(r.run)}`;
  const runs = s.runs.map((r) => ({...r, href: runHash(r)}));
  detTable(D$("c-runs"), withUsd(label(runs)), tipped(["kind", "run", "calls", "requests", "usd", "last"], COST_HELP), (r) => {location.href = r.href;});
  detTable(D$("c-recent"), withUsd(label(s.recent)), tipped(["ts", "kind", "run", ...COST_COLS.slice(1)], COST_HELP));
  document.querySelectorAll("#tab-all-cost .cost-asof").forEach((el) => el.textContent = COST_ASOF(s));
  detTable(D$("c-prices"), s.prices, tipped(PRICE_COLS, PRICE_HELP));
}

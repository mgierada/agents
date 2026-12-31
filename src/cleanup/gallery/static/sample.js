// ---- Samples (cleanup sample): random production photos, their boxes vs a new model's -----
// A sample is pulled once by highfive's sample CLI and kept. Its production boxes are the entry
// "source"; every model run over it is compared with that. An image opens in its own view
// (sample_image.js); its files are served as detection-eval run sm.<sample>.<stem>.
const SM = {
  name: null, config: null, list: [], view: null, target: null, filter: null, order: [], shown: 0,
  thr: {}, timer: null, poll: null, ready: null, wasRunning: false, seq: 0
};  // thr: score threshold per entry the user set; others: the confidence it was predicted with
const SM_PAGE = 120;
const SM_SOURCE = "source";
// "source 3b5fe2ff": the source with the start of its submodel id (whole id in tooltips).
const smSourceName = (id) => id ? `${SM_SOURCE} ${id.slice(0, 8)}` : SM_SOURCE;
const smRun = (stem) => `sm.${SM.name}.${stem}`;
const smApi = (path, params = {}, body = null) => detApi(`/api/sample/${path}`, {det_run: null, suite: SM.name, ...params}, body);

// Image outcomes the grid filters by: [key, label, hint, test].
const SM_FILTERS = [
  ["same", "same", "no object differs", (a) => !smDiffers(a)],
  ["differs", "differ", "at least one object differs", (a) => smDiffers(a)],
  ["changed", "label differs", "both boxed an object but named it differently", (a) => a.changed.length > 0],
  ["source_only", "source only", "the source boxed an object the model did not", (a) => a.source_only.length > 0],
  ["target_only", "model only", "the model boxed an object the source did not", (a) => a.target_only.length > 0],
];
const smDiffers = (a) => a.changed.length + a.source_only.length + a.target_only.length > 0;
const SM_HELP = {
  target: "Model run over the sample, compared with the source (what production kept). Click a row to compare it below.",
  image_agreement: "Share of images where no object differs (images where neither side has a box count as same).",
  object_agreement: "same / (same + label differs + source only + model only).",
  same: "Objects both sides boxed (boxes overlapping enough, IoU) under the same label.",
  label_differs: "Objects both sides boxed under different labels.",
  source_only: "Objects only the source boxed.",
  deleted: "Objects only this model boxed where production deleted a source box of the same brand. Not a difference: left out of every other column.",
  target_only: "Objects only this model boxed. A low threshold raises it: production already cut the source's boxes at its own.",
};

// Once per page.
function initSample() {
  SM.ready ||= (async () => {
    SM.config = await smApi("config", {suite: null});
    const d = SM.config.defaults, day = (offset) => {
      const t = new Date(); t.setDate(t.getDate() + offset);
      return `${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, "0")}-${String(t.getDate()).padStart(2, "0")}`;
    };
    D$("s-f-environment").value = d.environment; D$("s-f-n_tasks").value = d.n_tasks;
    D$("s-f-frame_pool_size").value = d.frame_pool_size; D$("s-f-frame_pool_size").max = SM.config.max_frame_pool;
    D$("s-f-labels_scope").value = d.labels_scope;
    // One day: the API times out on wide windows.
    D$("s-f-created_from").value = day(-1); D$("s-f-created_to").value = day(0);
    D$("s-pick").onchange = () => {location.hash = `#/sample/${encodeURIComponent(D$("s-pick").value)}`;};
    D$("s-form").onsubmit = (e) => {e.preventDefault(); pullSample();};
    D$("s-delete").onclick = deleteSample;
    D$("s-cancel").onclick = cancelSampleJob;
    D$("s-log").onclick = showPullLog;
    D$("s-predict").onclick = () => openEntryForm({
      title: `New model on sample ${SM.name}`, config: SM.config,
      start: async (body) => {
        const res = await smApi("predict", {}, body);
        SM.target = null; SM.wasRunning = true;  // the new model is shown once it is done
        await loadSampleView(); await watchSampleJob();
        return res;
      }
    });
    D$("s-target").onchange = () => {SM.target = D$("s-target").value || null; loadSampleView().catch((e) => alert(e.message));};
    D$("s-q").oninput = () => renderSampleImages(true);
    D$("s-more").onclick = () => renderSampleImages(false);
    D$("s-models").addEventListener("click", (e) => {
      const button = e.target.closest("[data-remove]");
      if (!button) return;
      e.stopPropagation(); removeSampleModel(button.dataset.remove);
    }, true);
  })();
  return SM.ready;
}

async function openSample(name) {
  SM.list = await smApi("list", {suite: null});
  const wanted = name || SM.name;
  const pick = SM.list.some((s) => s.name === wanted) ? wanted : SM.list[0]?.name ?? null;
  if (pick !== SM.name) {SM.view = null; SM.target = null; SM.filter = null; SM.thr = {}; SM.wasRunning = false;}
  SM.name = pick;
  D$("s-pick").innerHTML = SM.list.map((s) => `<option value="${dEsc(s.name)}">${dEsc(s.name)} (${s.status === "done" ? s.n_images : s.running ? "pulling" : "failed"})</option>`).join("") ||
    `<option value="">no samples yet</option>`;
  D$("s-pick").value = pick || "";
  D$("s-new").open = !pick;
  D$("s-body").classList.toggle("hidden", !pick);
  clearTimeout(SM.poll);
  D$("s-job").classList.add("hidden");
  if (!pick) return;
  await loadSampleView();
  await watchSampleJob();
}

async function loadSampleView() {
  const name = SM.name, seq = ++SM.seq;
  const view = await withLoading(smApi("view", {target: SM.target, thresholds: thrParam(SM.thr)}), "Loading sample…");
  if (name !== SM.name || seq !== SM.seq) return;  // another sample or a newer request
  SM.view = view;
  renderSample();
}

function scheduleSampleView() {
  clearTimeout(SM.timer);
  SM.timer = setTimeout(() => loadSampleView().catch((e) => alert(e.message)), 150);
}

function renderSample() {
  const v = SM.view, p = v.pull, q = p.params, running = SM.list.find((s) => s.name === SM.name)?.running;
  const asked = [q.role && `role ${q.role}`, q.alias && `alias ${q.alias}`, q.model_id && `model ${q.model_id.slice(0, 8)}`].filter(Boolean).join(", ") || "a random live submodel";
  const sampled = p.model_id ? `${p.role} · model ${p.model_id}` : asked;
  const window_ = q.created_from ? ` · tasks ${q.created_from} → ${q.created_to || "now"}` : "";
  const labels = q.detected_labels.length ? ` · labels ${q.detected_labels.join(", ")}` : "";
  const missing = p.status === "done" && p.frames.length < q.n_tasks
    ? ` Fewer than the ${q.n_tasks} asked for${p.n_failed_downloads ? ` (${p.n_failed_downloads} could not be downloaded)` : ""}: photos are a small share of the frames sampled, so raise the frame pool or change the window.` : "";
  D$("s-info").textContent = `${q.environment} · ${sampled}${window_}${labels} · pulled ${p.created_at.replace("T", " ").slice(0, 16)}.${missing}`;
  D$("s-error").textContent = p.status === "error" ? `Pull failed: ${p.error}`
    : p.status === "pulling" && !running ? "The pull was interrupted: pull again under the same name, or delete it." : "";
  const ready = p.status === "done";
  D$("s-results").classList.toggle("hidden", !ready);
  if (!ready) return;
  const models = v.entries.filter((e) => e.alias !== SM_SOURCE);
  const stats = Object.fromEntries(v.agreements.map((a) => [a.target, a]));
  const rows = models.map((e) => ({
    ...stats[e.alias], target: e.alias, status: e.status, error: e.error, uri: e.spec.mlflow_model_uri,
    kind: e.spec.model_kind, conf: e.spec.confidence_threshold, predicted: `${e.n_predicted}/${e.n_images}`
  }));
  const pct = (key, label) => ({key, label, html: (r) => r[key] == null ? "–" : dPct(r[key])});
  const count = (key, label) => ({key, label, html: (r) => r[key] ?? "–"});
  detTable(D$("s-models"), rows, tipped([
    {key: "target", label: "model", html: (r) => r.target === v.target ? `<b>${dEsc(r.target)}</b>` : dEsc(r.target)},
    {key: "status", label: "status", html: (r) => dEsc(r.status) + (r.status === "predicting" ? ` <span class="help">${r.predicted}</span>` : "") + (r.error ? ` <span class="err" title="${dEsc(r.error)}">!</span>` : "")},
    "kind", "conf",
    {key: "uri", label: "mlflow uri", html: (r) => `<span class="det-mid" style="max-width:320px;display:inline-block" title="${dEsc(r.uri)}">${dEsc(r.uri)}</span>`},
    pct("image_agreement", "images same"), pct("object_agreement", "objects same"),
    count("same", "same"), count("label_differs", "label differs"), count("source_only", "source only"), count("target_only", "model only"), count("deleted", "deleted in prod"),
    {key: "remove", label: "", html: (r) => `<button class="plain" data-log="${dEsc(r.target)}" title="Prediction log">log</button> <button class="plain" data-remove="${dEsc(r.target)}" title="Delete this model's results">🗑</button>`},
  ], SM_HELP), (row) => {
    if (row.status !== "done") {showSampleLog(row.target); return;}
    SM.target = row.target; loadSampleView().catch((e) => alert(e.message));
  });
  D$("s-models").querySelectorAll("[data-log]").forEach((b) => b.onclick = (e) => {e.stopPropagation(); showSampleLog(b.dataset.log);});
  const done = v.agreements.map((a) => a.target);
  D$("s-target").innerHTML = done.map((a) => `<option value="${dEsc(a)}">${dEsc(a)}</option>`).join("") || `<option value="">no model yet</option>`;
  D$("s-target").value = v.target || "";
  thresholdSliders(D$("s-thrs"), v.thresholds, (entry, t) => {SM.thr[entry] = t; scheduleSampleView();}, {[SM_SOURCE]: smSourceName(p.model_id)});
  const a = stats[v.target];
  const tile = (k, value, sub) => `<div class="tile"><div class="k">${dEsc(k)}</div><div class="v">${value}</div><div class="s">${dEsc(sub)}</div></div>`;
  const nObjects = a ? a.same + a.label_differs + a.source_only + a.target_only : 0;
  const share = (n) => nObjects ? `${dPct(n / nObjects)} of ${nObjects} objects` : "no objects";
  D$("s-tiles").innerHTML = !a ? tile("images", v.images.length, "run a model to compare it with the source") :
    tile("images same", `${a.n_images_same}/${a.n_images}`, dPct(a.image_agreement)) +
    tile("images that differ", a.n_images - a.n_images_same, dPct(1 - a.image_agreement)) +
    tile("objects same", a.same, share(a.same)) + tile("label differs", a.label_differs, share(a.label_differs)) +
    tile("source only", a.source_only, share(a.source_only)) + tile("model only", a.target_only, share(a.target_only)) +
    tile("deleted in production", a.deleted, "found again, not a difference");
  if (!a) SM.filter = null;
  renderSampleImages(true);
}

function renderSampleImages(reset) {
  const v = SM.view;
  if (!v) return;
  D$("s-filter").innerHTML = !v.target ? "" : `<span class="rs ${SM.filter ? "" : "on"}" data-f="">all ${v.images.length}</span> ` +
    SM_FILTERS.map(([key, label, hint, test]) => `<span class="rs ${SM.filter === key ? "on" : ""}" data-f="${key}" title="Images: ${dEsc(hint)}">${label} ${v.images.filter((im) => test(im.agreement)).length}</span>`).join(" ");
  D$("s-filter").querySelectorAll(".rs").forEach((el) => el.onclick = () => {SM.filter = el.dataset.f || null; renderSampleImages(true);});
  const test = SM_FILTERS.find(([key]) => key === SM.filter)?.[3], q = D$("s-q").value.trim().toLowerCase();
  const rows = v.images.filter((im) => (!test || test(im.agreement)) &&
    (!q || [im.task_id, im.stem, ...im.source_labels, ...im.target_labels].some((x) => x.toLowerCase().includes(q))));
  SM.order = rows.map((im) => im.stem);
  SM.shown = Math.min(rows.length, (reset ? 0 : SM.shown) + SM_PAGE);
  D$("s-count").textContent = `${rows.length} of ${v.images.length} · labels at score ≥ ${thrText(Object.fromEntries(Object.entries(v.thresholds).map(([k, t]) => [k === SM_SOURCE ? smSourceName(v.pull.model_id) : k, t])))}`;
  D$("s-grid").innerHTML = rows.slice(0, SM.shown).map((im) => sampleCard(im, v)).join("") || `<p class="help">No image matches the filters.</p>`;
  D$("s-more").classList.toggle("hidden", SM.shown >= rows.length);
  D$("s-more").textContent = `Show more (${rows.length - SM.shown} left)`;
}

function sampleCard(im, v) {
  const run = encodeURIComponent(smRun(im.stem)), a = im.agreement;
  const line = (name, labels, title = name) => `<span class="det-mid" title="${dEsc(title)}">${dEsc(name)}</span><span class="lbls" title="${dEsc(labels.join(", "))}">${dEsc(labels.join(", ")) || "–"}</span>`;
  const differences = !a ? [] : [
    ...a.changed.map((c) => `≠ ${c.source} → ${c.target}`), ...a.source_only.map((l) => `− ${l}`), ...a.target_only.map((l) => `+ ${l}`)];
  const again = a?.deleted.length ? `, ${a.deleted.length} found again by the model: ${a.deleted.join(", ")}` : "";
  const status = !a ? "" : smDiffers(a) ? `<span class="rs rs-regressed">${differences.length} differ</span>` : `<span class="rs rs-improved">same</span>`;
  const badge = (n, text, hint) => n ? `<span class="det-badge partial" title="${dEsc(hint)}">${n} ${text}</span>` : "";
  return `<div class="det-run reg-run"><a class="s-open" href="${siHash(im.stem)}" title="Compare the boxes on ${dEsc(im.task_id)}">` +
    `<div class="thumb"><img loading="lazy" src="/det/${run}/thumb.jpg" alt="${dEsc(im.task_id)}"></div></a>` +
    `<div class="name"><a href="${dEsc(im.portal_url)}" target="_blank" rel="noopener" title="Open the task in the portal">${dEsc(im.task_id)}</a></div>` +
    `<div class="meta">${status}${badge(im.n_edited, "edited", "source boxes a moderator edited: they show the edited state")}` +
    `${badge(im.n_deleted, "deleted", `source boxes production deleted: left out of the comparison${again}`)}</div>` +
    `<div class="elab">${line(smSourceName(v.pull.model_id), im.source_labels, `source: submodel ${v.pull.model_id}`)}${v.target ? line(v.target, im.target_labels) : ""}</div>` +
    (differences.length ? `<div class="s-diff" title="≠ label differs · − source only · + model only">${differences.map((d) => `<span>${dEsc(d)}</span>`).join("")}</div>` : "") + "</div>";
}

// Polls the sample's job (pull, predict + ingest) while it runs.
async function watchSampleJob() {
  clearTimeout(SM.poll);
  const name = SM.name, job = await smApi("job");
  if (name !== SM.name) return;
  const running = job.status === "running", predicting = running && job.stage === "predicting";
  if (predicting) await loadSampleView();
  if (name !== SM.name) return;
  const entry = predicting ? SM.view.entries.find((e) => e.status === "predicting") : null;
  D$("s-job").classList.toggle("hidden", job.status === "idle");
  D$("s-job-kind").textContent = job.kind;
  D$("s-job-bar").value = entry ? Math.round(100 * entry.n_predicted / entry.n_images) : job.percent;
  D$("s-job-text").textContent = job.status === "error" ? `error: ${job.error}`
    : running ? (entry ? `predicting ${entry.n_predicted}/${entry.n_images} images` : job.stage) : `${job.status} ${job.finished || ""}`;
  // Only a subprocess can be stopped: the API request and the predictions.
  D$("s-cancel").classList.toggle("hidden", !(predicting || (running && job.stage.startsWith("sampling"))));
  D$("s-predict").disabled = D$("s-delete").disabled = running;
  if (running) {
    SM.wasRunning = true;
    SM.poll = setTimeout(() => watchSampleJob().catch(() => { }), 2000);
  } else if (SM.wasRunning) {
    SM.wasRunning = false;
    await openSample(SM.name);
    if (currentTab() === "sample-image") await loadSampleImage();
  }
}

async function pullSample() {
  const value = (key) => D$(`s-f-${key}`).value.trim();
  const params = Object.fromEntries(["environment", "role", "alias", "model_id", "created_from", "created_to", "labels_scope"].map((k) => [k, value(k)]));
  for (const k of ["n_tasks", "frame_pool_size"]) params[k] = value(k) === "" ? null : Number(value(k));
  params.detected_labels = value("detected_labels").split(",").map((l) => l.trim()).filter(Boolean);
  const now = new Date().toISOString().replace(/\D/g, "").slice(2, 14);
  const what = (params.role || params.alias || params.model_id.slice(0, 8) || "random").replace(/[^A-Za-z0-9_-]/g, "_");
  const name = value("name") || `${what}_${params.environment}_${now}`;
  D$("s-f-err").textContent = ""; D$("s-pull").disabled = true;
  try {
    await smApi("pull", {suite: name}, params);
    D$("s-f-name").value = "";
    location.hash = `#/sample/${encodeURIComponent(name)}`;
    if (SM.name === name) await openSample(name);  // pulled again under the name shown
  } catch (err) {D$("s-f-err").textContent = err.message;}
  finally {D$("s-pull").disabled = false;}
}

async function cancelSampleJob() {
  if (!confirm("Stop the running step?")) return;
  try {await smApi("cancel", {}, {});} catch (err) {alert(err.message);}
}

async function deleteSample() {
  if (!confirm(`Delete sample ${SM.name}?\n\nThis removes its images, every model's predictions and any verdicts on them. ` +
    "Pulling again returns different images. This cannot be undone.")) return;
  try {
    await smApi("delete", {}, {});
    SM.name = null;
    location.hash = "#/sample";
    await openSample(null);
  } catch (err) {alert(err.message);}
}

async function removeSampleModel(alias) {
  if (!confirm(`Delete model ${alias} from ${SM.name}?\n\nThis removes its predictions and boxes. This cannot be undone.`)) return;
  try {
    await withLoading(smApi("remove_entry", {}, {alias}), `Deleting ${alias}…`);
    if (SM.target === alias) SM.target = null;
    delete SM.thr[alias];
    await loadSampleView();
  } catch (err) {alert(err.message);}
}

// Both logs share the regression page's log dialog; its Refresh runs LOG_REFRESH.
async function showSampleLog(alias) {
  const res = await smApi("entry_log", {alias});
  showLog(`${alias} · ${res.manifest.status}`, res.manifest.error || res.manifest.spec.mlflow_model_uri, res.log, () => showSampleLog(alias));
}
async function showPullLog() {
  const res = await smApi("pull_log");
  showLog(`${SM.name} · pull`, SM.view.pull.command.join(" "), res.log, showPullLog);
}

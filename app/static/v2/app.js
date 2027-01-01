// LightShift inspection UI (API v2). No framework, no external resource.
"use strict";

const $ = (s) => document.querySelector(s);
const state = { product: null, lighting: "brightness-2", image: null, calImages: [], calOffset: 0, mock: false };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) node.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json", ...(options.headers || {}) }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const d = body.detail;
    throw new Error(typeof d === "string" ? d : d && d.message ? `${d.message} (minimum : ${d.minimum_images ?? d.minimum_calibration_images})` : `HTTP ${response.status}`);
  }
  return body;
}

const fmt = (x, d = 4) => (x === null || x === undefined ? "—" : typeof x === "number" ? x.toPrecision(d) : String(x));
const pct = (x) => (x === null || x === undefined ? "—" : `${(100 * x).toFixed(1)} %`);

function table(rows, columns) {
  if (!rows.length) return el("p", { class: "hint" }, "Aucune donnée.");
  return el("table", {}, el("thead", {}, el("tr", {}, columns.map(([, label]) => el("th", {}, label)))),
    el("tbody", {}, rows.map((r) => el("tr", {}, columns.map(([key, , f]) => {
      const v = typeof key === "function" ? key(r) : r[key];
      return el("td", {}, v instanceof Node ? v : (f ? f(v) : fmt(v)));
    })))));
}

function fileToB64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

// ---------------------------------------------------------------- tabs
const loaders = {};
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== `tab-${name}`));
  if (loaders[name]) loaders[name]().catch(showError);
}
function showError(error) { console.error(error); alert(error.message); }

// ---------------------------------------------------------------- dashboard
loaders.dashboard = async () => {
  const [health, metrics] = await Promise.all([api("/health").catch((e) => ({ status: "unavailable", warnings: [e.message] })), api("/metrics")]);
  const pill = $("#status-pill");
  pill.textContent = { ok: "Opérationnel", degraded: "Dégradé", unavailable: "Indisponible" }[health.status] || health.status;
  pill.className = `pill ${health.status}`;
  if (health.model) {
    state.product = health.model.product;
    state.mock = health.model.mock;
    $("#product").textContent = health.model.product;
    $("#mock-banner").hidden = !health.model.mock;
    for (const id of ["#sample-normal", "#sample-defect", "#cal-generate", "#eval-run", "#eval-banner"]) $(id).hidden = !health.model.mock;
    $("#eval-real").hidden = health.model.mock;
  }
  const predict = metrics.latency["POST /predict"] || {};
  const alarms = Object.values(metrics.score_drift || {}).filter((d) => d.alarm).length;
  const cards = [
    ["Modèle", health.model ? health.model.name : "—"], ["Banque (patchs)", health.model ? health.model.bank_rows : "—"],
    ["Calibrations actives", Object.keys(health.active_calibrations || {}).length], ["Versions enregistrées", metrics.calibrations],
    ["Prédictions journalisées", metrics.predictions_logged], ["Latence p95 /predict", predict.p95_ms ? `${predict.p95_ms.toFixed(1)} ms` : "—"],
    ["Alarmes de dérive", alarms], ["Seuil source", health.model ? fmt(health.model.source_threshold) : "—"],
  ];
  $("#dashboard-cards").replaceChildren(...cards.map(([l, v]) => el("div", { class: "card" }, el("div", { class: "label" }, l), el("div", { class: "value" }, String(v)))));
  const active = Object.entries(health.active_calibrations || {}).map(([k, v]) => ({ key: k, ...v, drift: (metrics.score_drift[k] || {}).status }));
  $("#active-list").replaceChildren(table(active, [["key", "Produit / éclairage", String], ["calibration_id", "Calibration", (v) => v.slice(0, 10)],
    ["activated_at", "Activée le", String], ["by", "Par", String], ["drift", "Dérive des scores", String]]));
  $("#warnings").replaceChildren(...(health.warnings || []).map((w) => el("li", {}, w)));
};

// ---------------------------------------------------------------- inspection
function setImage(b64, note) {
  state.image = b64;
  $("#preview").src = `data:image/png;base64,${b64}`;
  $("#sample-note").textContent = note || "";
  $("#run-predict").disabled = false;
  $("#compare").replaceChildren();
}
let sampleIndex = 0;
async function sample(defect) {
  const r = await api(`/demo/sample?lighting=${encodeURIComponent(state.lighting)}&defect=${defect}&index=${sampleIndex++}`);
  setImage(r.image, `${r.note} · ${defect ? "défectueuse" : "normale"} · ${r.lighting}`);
}
$("#sample-normal").addEventListener("click", () => sample(false).catch(showError));
$("#sample-defect").addEventListener("click", () => sample(true).catch(showError));
$("#upload").addEventListener("change", async (e) => { if (e.target.files[0]) setImage(await fileToB64(e.target.files[0]), e.target.files[0].name); });

function methodCard(title, r, reason) {
  if (!r) return el("div", { class: "method" }, el("h3", {}, title), el("p", { class: "hint" }, reason || "Indisponible."));
  return el("div", { class: "method" }, el("h3", {}, r.method),
    el("span", { class: `decision ${r.decision}` }, r.decision === "defect" ? "Défaut" : "Normal"),
    el("img", { src: r.heatmap, alt: `Carte de chaleur indicative, ${r.method}` }),
    el("dl", { class: "kv" }, el("dt", {}, "Score"), el("dd", {}, fmt(r.score)), el("dt", {}, "Seuil"), el("dd", {}, fmt(r.threshold)),
      el("dt", {}, "p-valeur"), el("dd", {}, fmt(r.p_value, 3)), el("dt", {}, "Calibration"), el("dd", {}, r.calibration_id ? r.calibration_id.slice(0, 10) : "seuil source")));
}
$("#run-predict").addEventListener("click", async () => {
  try {
    const r = await api("/predict", { method: "POST", body: JSON.stringify({ image: state.image, product: state.product, lighting: state.lighting }) });
    const notice = r.model_notice ? [el("p", { class: "banner" }, r.model_notice)] : [];
    $("#compare").replaceChildren(...notice, methodCard("Référence", r.baseline), methodCard("Adaptée", r.adapted, r.adapted_unavailable_reason),
      el("p", { class: "hint" }, `${r.heatmap_note} Modèle : ${r.model.name} (${r.model.version}). Latence : ${r.latency_ms.toFixed(1)} ms.`));
  } catch (e) { showError(e); }
});

// ---------------------------------------------------------------- calibration
function showCalImages() {
  $("#cal-count").textContent = `${state.calImages.length} image(s) prête(s).`;
  $("#cal-thumbs").replaceChildren(...state.calImages.slice(0, 60).map((b) => el("img", { src: `data:image/png;base64,${b}`, alt: "" })));
}
$("#cal-generate").addEventListener("click", async () => {
  try {
    const n = Number($("#cal-n").value);
    const r = await api(`/demo/calibration-set?lighting=${encodeURIComponent(state.lighting)}&n=${n}&offset=${state.calOffset}`);
    state.calOffset += n;
    state.calImages = r.images;
    showCalImages();
  } catch (e) { showError(e); }
});
$("#cal-upload").addEventListener("change", async (e) => { state.calImages = await Promise.all([...e.target.files].map(fileToB64)); showCalImages(); });
$("#cal-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = $("#cal-result");
  try {
    const body = { product: state.product, lighting: state.lighting, images: state.calImages, b2_variant: $("#cal-variant").value,
      n_correction: $("#cal-ncorr").value === "" ? null : Number($("#cal-ncorr").value),
      alpha: Number($("#cal-alpha").value), operator: $("#cal-operator").value, confirmed_normal: $("#cal-confirm").checked };
    const r = await api("/calibrate", { method: "POST", body: JSON.stringify(body), headers: { "X-API-Token": $("#cal-token").value } });
    out.replaceChildren(el("p", {}, `Calibration ${r.calibration_id.slice(0, 10)} créée et activée : seuil ${fmt(r.threshold)}, `,
      `${r.n_correction} image(s) pour B2, ${r.n_calibration} pour B3, FPR attendu ${pct(r.expected_fpr)} `,
      `(5e–95e centile sur les tirages : ${pct(r.fpr_draw_p05)} – ${pct(r.fpr_draw_p95)}).`),
      el("p", { class: "muted" }, `Répartition B2/B3 : ${r.allocation_rule}`));
    $("#cal-confirm").checked = false;
    loaders.calibrate();
  } catch (err) { out.replaceChildren(el("p", { class: "error" }, err.message)); }
});
loaders.calibrate = async () => {
  const r = await api(`/calibrations?product=${encodeURIComponent(state.product || "")}`);
  const activate = (c) => (c.active ? "active" : el("button", { onclick: async () => {
    try { await api(`/calibrations/${c.calibration_id}/activate`, { method: "POST", body: JSON.stringify({ operator: $("#cal-operator").value }), headers: { "X-API-Token": $("#cal-token").value } }); loaders.calibrate(); } catch (e) { showError(e); }
  } }, "Activer"));
  $("#cal-list").replaceChildren(table(r.calibrations, [["created_at", "Créée le", String], ["lighting", "Éclairage", String], ["b2_variant", "B2", String],
    ["n_correction", "n B2"], ["n_calibration", "n B3"], ["alpha", "α"], ["threshold", "Seuil"], ["operator", "Opérateur", String], [activate, "État"]]));
};

// ---------------------------------------------------------------- drift
function barChart(values) {
  const w = 600, h = 200, n = values.length, max = Math.max(1e-9, ...values.filter((v) => v !== null));
  const bw = w / Math.max(n, 1);
  const svg = [`<svg viewBox="0 0 ${w} ${h + 20}" role="img" aria-label="Dérive par canal">`];
  values.forEach((v, i) => { if (v !== null) svg.push(`<rect x="${i * bw}" y="${h - (v / max) * h}" width="${Math.max(bw - 1, 1)}" height="${(v / max) * h}" fill="#1f6f5c"/>`); });
  svg.push(`<text x="0" y="${h + 16}" font-size="12" fill="#5d6965">canaux 0–${n - 1} · max ${max.toFixed(2)} σ</text></svg>`);
  const div = el("div"); div.innerHTML = svg.join(""); return div;
}
function stripChart(groups, threshold) {
  const all = groups.flatMap((g) => g.values).concat([threshold]);
  const lo = Math.min(...all), hi = Math.max(...all), w = 600, rowH = 40, h = groups.length * rowH + 30;
  const x = (v) => 20 + ((v - lo) / Math.max(hi - lo, 1e-12)) * (w - 40);
  const svg = [`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Distribution des scores">`];
  groups.forEach((g, i) => {
    const y = 20 + i * rowH;
    svg.push(`<text x="20" y="${y - 4}" font-size="12" fill="#5d6965">${g.label} (${g.values.length})</text>`);
    g.values.forEach((v) => svg.push(`<circle cx="${x(v)}" cy="${y + 10}" r="4" fill="${g.colour}" fill-opacity=".6"/>`));
  });
  svg.push(`<line x1="${x(threshold)}" x2="${x(threshold)}" y1="10" y2="${h - 10}" stroke="#b3261e" stroke-dasharray="4 3"/>`);
  svg.push(`<text x="${x(threshold) + 4}" y="${h - 12}" font-size="12" fill="#b3261e">seuil B3</text></svg>`);
  const div = el("div"); div.innerHTML = svg.join(""); return div;
}
loaders.drift = async () => {
  try {
    const d = await api(`/drift?product=${encodeURIComponent(state.product)}&lighting=${encodeURIComponent(state.lighting)}`);
    const s = d.score_drift;
    const cls = s.status === "alarm" ? "alarm" : s.status === "ok" ? "ok" : "insufficient";
    const text = s.status === "alarm" ? `Alarme : les scores récents diffèrent des scores de calibration (Mann-Whitney p = ${fmt(s.p_value, 2)}). Vérification humaine requise ; aucune recalibration automatique.`
      : s.status === "ok" ? `Pas de dérive détectée (p = ${fmt(s.p_value, 2)}, ${s.recent} images récentes).`
        : `Pas assez d'images récentes (${s.recent} sur ${s.min_recent} nécessaires).`;
    $("#drift-alarm").replaceChildren(el("div", { class: `alarm ${cls}` }, text, " Dérive moyenne des caractéristiques : ", fmt(d.feature_drift.mean, 3), " σ."));
    $("#drift-channels").replaceChildren(barChart(d.feature_drift.per_channel));
    $("#drift-scores").replaceChildren(stripChart([{ label: "Calibration (B3)", values: d.calibration_scores, colour: "#1f6f5c" },
      { label: "Images récentes", values: d.recent_scores, colour: "#ff5c2a" }], d.threshold));
  } catch (e) {
    $("#drift-alarm").replaceChildren(el("div", { class: "alarm insufficient" }, e.message));
    $("#drift-channels").replaceChildren(); $("#drift-scores").replaceChildren();
  }
};

// ---------------------------------------------------------------- history and evaluation
loaders.history = async () => {
  const r = await api("/history?limit=100");
  const ls = (k) => (p) => (p.adapted ? p.adapted[k] : null);
  $("#history").replaceChildren(table(r.predictions, [["at", "Date", String], ["lighting", "Éclairage", String],
    [(p) => p.baseline.score, "Score référence"], [(p) => p.baseline.decision, "Décision référence", String],
    [ls("score"), "Score adapté"], [ls("decision"), "Décision adaptée", (v) => v ?? "—"],
    [(p) => (p.mock_model ? "factice" : "réel"), "Modèle", String], ["latency_ms", "Latence (ms)"]]));
};
loaders.evaluation = async () => {};
$("#eval-run").addEventListener("click", async () => {
  $("#eval-table").replaceChildren(el("p", { class: "hint" }, "Calcul en cours…"));
  try {
    const r = await api(`/evaluation/synthetic?lighting=${encodeURIComponent(state.lighting)}`);
    $("#eval-banner").textContent = r.banner;
    $("#eval-table").replaceChildren(table(r.rows, [["method", "Méthode", String], ["auroc", "AUROC"], ["fpr", "FPR", pct],
      ["recall", "Rappel", pct], ["threshold", "Seuil"], ["balanced_accuracy", "Exactitude équilibrée"]]));
  } catch (e) { $("#eval-table").replaceChildren(el("p", { class: "error" }, e.message)); }
});

// ---------------------------------------------------------------- start
(async () => {
  try {
    const c = await api("/conditions");
    const select = $("#lighting");
    for (const label of c.lighting_labels.concat(c.limit_labels)) select.append(el("option", { value: label }, label));
    select.value = state.lighting;
    select.addEventListener("change", () => { state.lighting = select.value; state.calImages = []; showCalImages();
      const current = document.querySelector('.tabs button[aria-selected="true"]').dataset.tab; showTab(current); });
    await loaders.dashboard();
    setInterval(() => { if (!$("#tab-dashboard").hidden) loaders.dashboard().catch(() => {}); }, 10000);
  } catch (e) { showError(e); }
})();

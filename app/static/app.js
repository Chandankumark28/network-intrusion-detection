/* NetGuard web interface: plain JavaScript, talks to the FastAPI endpoints. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const fmt = (n) => Number(n ?? 0).toLocaleString();

const CAT = {
  Normal:       { icon: "✅", color: "#22c55e", label: "Normal",        hint: "Everyday safe traffic" },
  DoS:          { icon: "💥", color: "#ef4444", label: "DoS",           hint: "Server flooding" },
  DDoS:         { icon: "🌊", color: "#f97316", label: "DDoS",          hint: "Many machines flooding" },
  PortScan:     { icon: "🔦", color: "#eab308", label: "Port scan",     hint: "Probing open ports" },
  BruteForce:   { icon: "🔑", color: "#a855f7", label: "Brute force",   hint: "Password guessing" },
  WebAttack:    { icon: "🕸️", color: "#ec4899", label: "Web attack",    hint: "SQL injection / XSS" },
  Botnet:       { icon: "🤖", color: "#06b6d4", label: "Botnet",        hint: "Infected machine" },
  Infiltration: { icon: "🕵️", color: "#64748b", label: "Infiltration",  hint: "Attacker inside" },
};
const SEV_COLOR = { Low: "#22c55e", Medium: "#eab308", High: "#f97316", Critical: "#ef4444" };
const PORTS = { 21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 80: "HTTP", 110: "POP3", 139: "NetBIOS", 143: "IMAP",
  443: "HTTPS", 445: "SMB", 3306: "MySQL", 3389: "RDP", 8080: "HTTP-alt", 8443: "HTTPS-alt", 444: "SNPP" };
const MODEL_NAME = { random_forest: "Random Forest", tf_dnn: "Neural Network" };

let INFO = null;
const charts = {};

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const isJson = (res.headers.get("content-type") || "").includes("json");
  const body = isJson ? await res.json() : await res.text();
  if (!res.ok) {
    const d = body && body.detail;
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((e) => e.msg).join("; ") : `Request failed (${res.status})`);
  }
  return body;
}
const postJSON = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

function toast(msg, ms = 2600) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  if (!$("#tab-" + name)) name = "check";
  $$(".panel").forEach((p) => (p.hidden = p.id !== "tab-" + name));
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name === "dashboard") loadDashboard();
  if (name === "models") loadModels();
}
$$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

/* ------------------------------------------------------------------ status */
async function checkHealth() {
  const el = $("#status");
  try {
    const h = await api("/health");
    el.className = "status ok";
    $("#status-text").textContent = `Online · ${h.models_loaded.length} models · PostgreSQL`;
  } catch {
    el.className = "status bad";
    $("#status-text").textContent = "Offline";
  }
}

/* ------------------------------------------------------------------ check traffic */
function buildExamples() {
  const box = $("#examples");
  const cats = Object.keys(INFO.categories);
  box.innerHTML =
    `<button class="example random" data-cat=""><span class="ico">🎲</span><b>Surprise me</b><small>Random real connection</small></button>` +
    cats.map((c) => {
      const m = CAT[c] || { icon: "❔", color: "#6d8bff", label: c, hint: "" };
      return `<button class="example" data-cat="${esc(c)}" style="--c:${m.color}"><span class="ico">${m.icon}</span><b>${esc(m.label)}</b><small>${esc(m.hint)}</small></button>`;
    }).join("");
  $$(".example", box).forEach((b) => b.addEventListener("click", () => analyse(b)));
}

function currentModel() {
  return ($("input[name=model]:checked") || {}).value || "random_forest";
}

async function analyse(btn) {
  btn.classList.add("loading");
  try {
    const cat = btn.dataset.cat;
    const sample = await api("/samples/random" + (cat ? "?category=" + encodeURIComponent(cat) : ""));
    const r = await postJSON("/predict", { features: sample.features, model: currentModel(), true_label: sample.true_label, source: "sample" });
    renderResult(r, sample);
  } catch (e) {
    toast("⚠️ " + e.message, 4000);
  } finally {
    btn.classList.remove("loading");
  }
}

function renderResult(r, sample) {
  $("#result-empty").hidden = true;
  const res = $("#result");
  res.hidden = false;
  res.style.animation = "none"; void res.offsetWidth; res.style.animation = "";

  const m = CAT[r.attack_category] || {};
  const kind = r.is_malicious ? "threat" : r.is_anomaly ? "unusual" : "safe";
  $("#verdict-card").className = "card verdict " + kind;
  $("#v-icon").textContent = r.is_malicious ? "🚨" : r.is_anomaly ? "⚠️" : "✅";
  $("#v-label").textContent = r.is_malicious ? "Attack detected!" : r.is_anomaly ? "Looks normal, but unusual" : "Safe traffic";
  $("#v-cat").textContent = `${m.icon || ""} ${m.label || r.attack_category}`;
  $("#v-desc").textContent = r.category_description;

  const s = r.threat_risk_score;
  $("#g-score").textContent = Math.round(s);
  $("#g-arc").setAttribute("stroke-dasharray", `${s} 100`);
  $("#g-needle").style.transform = `rotate(${s * 1.8 - 90}deg)`;
  $("#g-sev").textContent = r.severity;
  $("#g-sev").className = "sev-" + r.severity;

  $("#conf-bar").style.width = (r.confidence * 100).toFixed(1) + "%";
  $("#conf-num").textContent = pct(r.confidence);
  $("#conf-model").textContent = `· ${MODEL_NAME[r.model] || r.model}`;
  $("#action").textContent = r.recommended_action;

  const truthCat = sample.true_category;
  const tm = CAT[truthCat] || {};
  $("#truth").innerHTML = r.correct == null
    ? `<span class="muted">No known label for this connection.</span>`
    : (r.correct ? `<span class="good">✔ Yes, correct!</span>` : `<span class="bad">✘ No, it was wrong.</span>`) +
      `<br><span class="muted">The dataset says this was <b>${esc(tm.label || truthCat)}</b> (label “${esc(sample.true_label)}”).</span>`;

  const probs = Object.entries(r.class_probabilities).sort((a, b) => b[1] - a[1]);
  $("#probs").innerHTML = probs.map(([c, p], i) => {
    const cm = CAT[c] || { color: "#6d8bff", label: c, icon: "" };
    return `<div class="p ${i === 0 ? "top" : ""}"><span>${cm.icon} ${esc(cm.label)}</span>
      <div class="bar"><div style="width:${(p * 100).toFixed(1)}%;background:${cm.color}"></div></div><span class="v">${pct(p)}</span></div>`;
  }).join("");

  const port = sample.features["Destination Port"];
  $("#facts").innerHTML = [
    ["Destination port", port == null ? "–" : `${port}${PORTS[port] ? " (" + PORTS[port] + ")" : ""}`],
    ["Unusual pattern (anomaly)", r.is_anomaly ? "⚠️ Yes" : "No"],
    ["Behaviour group (K-Means cluster)", "#" + r.cluster_id],
    ["Saved in PostgreSQL as", "record #" + r.id],
    ["Time to analyse", (r.latency_ms ?? 0).toFixed(1) + " ms"],
  ].map(([k, v]) => `<li><span>${esc(k)}</span><b>${esc(v)}</b></li>`).join("");

  $("#features").innerHTML = Object.entries(sample.features)
    .map(([k, v]) => `<div><span>${esc(k)}</span><b>${v == null ? "null" : +Number(v).toFixed(3)}</b></div>`).join("");
  res.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ------------------------------------------------------------------ upload */
let chosenFile = null;
let lastUpload = null;
const drop = $("#drop");
function pickFile(f) {
  chosenFile = f || null;
  $("#file-name").textContent = f ? `Selected: ${f.name} (${(f.size / 1024).toFixed(1)} KB)` : "No file selected";
  $("#upload-btn").disabled = !f;
  $("#upload-error").hidden = true;
}
$("#file").addEventListener("change", (e) => pickFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => pickFile(e.dataTransfer.files[0]));

$("#upload-btn").addEventListener("click", async () => {
  if (!chosenFile) return;
  const btn = $("#upload-btn");
  btn.disabled = true;
  btn.textContent = "Analysing…";
  $("#upload-error").hidden = true;
  try {
    const fd = new FormData();
    fd.append("file", chosenFile);
    fd.append("model", $("#upload-model").value);
    lastUpload = await api("/predict/upload", { method: "POST", body: fd });
    renderUpload();
  } catch (e) {
    $("#upload-error").textContent = "⚠️ " + e.message;
    $("#upload-error").hidden = false;
    $("#upload-result").hidden = true;
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyse file";
  }
});
$("#only-attacks").addEventListener("change", () => lastUpload && renderUploadTable());

function renderUpload() {
  const u = lastUpload;
  $("#upload-result").hidden = false;
  $("#u-count").textContent = fmt(u.count);
  $("#u-mal").textContent = fmt(u.malicious);
  $("#u-norm").textContent = fmt(u.count - u.malicious);
  $("#u-acc").textContent = u.accuracy_vs_labels == null ? "no labels" : pct(u.accuracy_vs_labels);
  $("#u-time").textContent = u.latency_ms.toFixed(0) + " ms";
  renderUploadTable();
  const entries = Object.entries(u.by_category);
  drawChart("u-chart", "doughnut", entries.map(([c]) => (CAT[c] || {}).label || c),
    [{ data: entries.map(([, n]) => n), backgroundColor: entries.map(([c]) => (CAT[c] || {}).color || "#6d8bff"), borderWidth: 0 }]);
  $("#upload-result").scrollIntoView({ behavior: "smooth" });
}

function renderUploadTable() {
  const only = $("#only-attacks").checked;
  const rows = lastUpload.predictions.map((p, i) => ({ ...p, n: i + 1 })).filter((p) => !only || p.is_malicious);
  $("#u-table tbody").innerHTML = rows.map((p) => {
    const m = CAT[p.attack_category] || {};
    return `<tr><td>${p.n}</td>
      <td><span class="pill ${p.is_malicious ? "mal" : "norm"}">${p.is_malicious ? "Attack" : "Normal"}</span></td>
      <td>${m.icon || ""} ${esc(m.label || p.attack_category)}</td>
      <td><span class="pill ${p.severity}">${p.threat_risk_score.toFixed(0)} · ${p.severity}</span></td>
      <td>${pct(p.confidence)}</td>
      <td class="muted">${esc(p.true_label || "–")}</td>
      <td>${p.correct == null ? "–" : p.correct ? '<span class="good">✔</span>' : '<span class="bad">✘</span>'}</td></tr>`;
  }).join("") || `<tr><td colspan="7" class="muted">No rows.</td></tr>`;
}

/* ------------------------------------------------------------------ charts */
const GRID = "rgba(255,255,255,.06)";
function drawChart(id, type, labels, datasets, extra = {}) {
  if (!window.Chart) return;
  Chart.defaults.color = "#94a0c8";
  Chart.defaults.font.family = "Segoe UI, system-ui, sans-serif";
  if (charts[id]) charts[id].destroy();
  const round = type === "doughnut";
  charts[id] = new Chart($("#" + id), {
    type, data: { labels, datasets },
    options: Object.assign({
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: round || datasets.length > 1, position: round ? "right" : "top" } },
      scales: round ? {} : { x: { grid: { color: GRID } }, y: { beginAtZero: true, grid: { color: GRID }, ticks: { precision: 0 } } },
      cutout: round ? "62%" : undefined,
    }, extra),
  });
}

/* ------------------------------------------------------------------ dashboard */
async function loadDashboard() {
  try {
    const d = await api("/stats?hours=" + $("#window").value);
    const s = d.summary;
    $("#k-total").textContent = fmt(s.total);
    $("#k-mal").textContent = fmt(s.malicious);
    $("#k-norm").textContent = fmt(s.normal);
    $("#k-crit").textContent = fmt(s.critical);
    $("#k-risk").textContent = Number(s.avg_risk).toFixed(1);
    $("#k-anom").textContent = fmt(s.anomalies);
    $("#dash-empty").hidden = s.total > 0;

    drawChart("c-timeline", "bar", d.timeline.map((t) => t.period.slice(5)), [
      { label: "Attacks", data: d.timeline.map((t) => t.malicious), backgroundColor: "#ef4444", borderRadius: 6, maxBarThickness: 48 },
      { label: "Normal", data: d.timeline.map((t) => t.normal), backgroundColor: "#22c55e", borderRadius: 6, maxBarThickness: 48 },
    ], { scales: { x: { stacked: true, grid: { color: GRID } }, y: { stacked: true, beginAtZero: true, grid: { color: GRID }, ticks: { precision: 0 } } } });
    drawChart("c-cats", "doughnut", d.categories.map((c) => (CAT[c.category] || {}).label || c.category),
      [{ data: d.categories.map((c) => c.count), backgroundColor: d.categories.map((c) => (CAT[c.category] || {}).color || "#6d8bff"), borderWidth: 0 }]);
    drawChart("c-sev", "bar", d.severity.map((x) => x.severity),
      [{ label: "Connections", data: d.severity.map((x) => x.count), backgroundColor: d.severity.map((x) => SEV_COLOR[x.severity]), borderRadius: 8 }]);

    $("#ports tbody").innerHTML = d.top_ports.map((p) =>
      `<tr><td><b>${p.port}</b></td><td class="muted">${PORTS[p.port] || "–"}</td><td>${fmt(p.attacks)}</td><td class="muted">${esc(p.categories)}</td></tr>`).join("")
      || `<tr><td colspan="4" class="muted">No attacks recorded yet.</td></tr>`;
    $("#live-acc").innerHTML = d.live_accuracy.length
      ? d.live_accuracy.map((a) => `<div>${esc(MODEL_NAME[a.model] || a.model)}: <b class="good">${pct(a.accuracy)}</b> <span class="muted">(${fmt(a.correct)} of ${fmt(a.labelled)})</span></div>`).join("")
      : "No labelled predictions yet.";

    $("#alerts").innerHTML = d.recent.map((r) => {
      const m = CAT[r.attack_category] || {};
      const when = r.created_at ? new Date(r.created_at).toLocaleString() : "";
      return `<div class="alert" style="border-left-color:${m.color || "#ef4444"}"><span class="ico">${m.icon || "🚨"}</span>
        <div><b>${esc(m.label || r.attack_category)}</b> on port ${r.destination_port ?? "–"}${PORTS[r.destination_port] ? " (" + PORTS[r.destination_port] + ")" : ""}
        <small>${esc(r.recommended_action)}</small></div>
        <div style="text-align:right"><span class="pill ${r.severity}">${r.threat_risk_score.toFixed(0)} · ${r.severity}</span><small>${esc(when)} · ${esc(MODEL_NAME[r.model] || r.model)}</small></div></div>`;
    }).join("") || `<p class="muted">No attacks recorded yet. 🎉</p>`;
  } catch (e) {
    toast("⚠️ Could not load dashboard: " + e.message, 4000);
  }
}
$("#window").addEventListener("change", loadDashboard);
$("#refresh").addEventListener("click", loadDashboard);
$("#clear").addEventListener("click", async () => {
  if (!confirm("Delete all stored predictions from the database? This cannot be undone.")) return;
  const r = await api("/detections", { method: "DELETE" });
  toast(`🗑 Deleted ${fmt(r.deleted)} records`);
  loadDashboard();
});
$("#simulate").addEventListener("click", async () => {
  const btn = $("#simulate");
  btn.disabled = true;
  const cats = Object.keys(INFO.categories);
  const plan = Array.from({ length: 25 }, (_, i) => (i % 3 === 0 ? "Normal" : cats[Math.floor(Math.random() * cats.length)]));
  let done = 0;
  try {
    await Promise.all(plan.map(async (c) => {
      const s = await api("/samples/random?category=" + c);
      await postJSON("/predict", { features: s.features, model: currentModel(), true_label: s.true_label, source: "sample" });
      btn.textContent = `⚡ ${++done}/25…`;
    }));
    toast("⚡ 25 real test connections analysed and saved");
  } catch (e) {
    toast("⚠️ " + e.message, 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ Simulate 25 flows";
    loadDashboard();
  }
});

/* ------------------------------------------------------------------ models */
let modelsLoaded = false;
const FIGS = [
  ["model_comparison.png", "All models compared (test set)"],
  ["cm_random_forest.png", "Random Forest: confusion matrix"],
  ["cm_tf_dnn.png", "Neural Network: confusion matrix"],
  ["dl_tf_dnn_history.png", "Neural Network: training curves"],
  ["rf_feature_importance.png", "Most important features (Random Forest)"],
  ["02_category_distribution.png", "EDA: traffic per category"],
  ["01_label_distribution.png", "EDA: original labels"],
  ["04_correlation_heatmap.png", "EDA: feature correlations"],
  ["05_feature_boxplots.png", "EDA: features by category"],
  ["07_ports_by_category.png", "EDA: ports used by each attack"],
  ["08_pca_projection.png", "EDA: PCA view of the traffic"],
  ["kmeans_clusters.png", "K-Means behaviour groups"],
  ["risk_regression.png", "Threat risk score model"],
];

async function loadModels() {
  if (modelsLoaded) return;
  try {
    const m = await api("/metrics");
    const show = [["random_forest", "🌲", "Random Forest", "Scikit-learn", "150 decision trees vote on the answer. Fast, very accurate, and easy to explain (feature importance)."],
                  ["tf_dnn", "🧠", "Neural Network", "TensorFlow / Keras", "A deep neural network (256 → 128 → 64 neurons with dropout) that learns patterns between all features."]];
    const best = m.selection && m.selection.best_classifier && m.selection.best_classifier.name;
    $("#model-cards").innerHTML = show.filter(([k]) => m.models[k]).map(([k, ico, name, fw, desc]) => {
      const t = m.models[k].test, b = t.binary;
      return `<div class="card model-card"><h2>${ico} ${name} ${k === best ? '<span class="badge">★ Best · default</span>' : ""}</h2>
        <p class="sub">${fw} · ${desc}</p>
        <div class="stat-grid">
          <div class="stat"><b class="good">${pct(t.accuracy, 2)}</b><span>Accuracy: connections classified correctly</span></div>
          <div class="stat"><b>${pct(b.recall_detection_rate, 2)}</b><span>Detection rate: real attacks that were caught</span></div>
          <div class="stat"><b>${pct(b.precision, 2)}</b><span>Precision: alerts that were real attacks</span></div>
          <div class="stat"><b>${pct(t.f1_macro, 1)}</b><span>Macro F1: average over all 8 categories</span></div>
          <div class="stat"><b>${m.models[k].inference_ms_per_1k.toFixed(1)} ms</b><span>Time to check 1,000 connections</span></div>
          <div class="stat"><b>${m.models[k].train_seconds.toFixed(0)} s</b><span>Training time</span></div>
        </div></div>`;
    }).join("");
    const rf = m.models.random_forest.test.per_class;
    const total = Object.values(rf).reduce((a, c) => a + (c.support || 0), 0);
    $("#m-test-size").textContent = `${fmt(total)} held-out test flows`;
    const keys = show.map(([k]) => k).filter((k) => m.models[k]);
    $("#per-class thead").innerHTML = `<tr><th>Category</th><th>Test flows</th>${keys.map((k) => `<th>${MODEL_NAME[k]}</th>`).join("")}</tr>`;
    $("#per-class tbody").innerHTML = Object.keys(rf).map((c) => {
      const cm = CAT[c] || {};
      return `<tr><td>${cm.icon || ""} ${esc(cm.label || c)}</td><td class="muted">${fmt(rf[c].support)}</td>${keys.map((k) => {
        const f = m.models[k].test.per_class[c]["f1-score"];
        const col = f >= .95 ? "#4ade80" : f >= .8 ? "#facc15" : "#fb923c";
        return `<td><div class="row gap"><div class="meter" style="width:110px;margin:0"><div style="width:${f * 100}%;background:${col}"></div></div><b>${pct(f)}</b></div></td>`;
      }).join("")}</tr>`;
    }).join("");
    $("#gallery").innerHTML = FIGS.map(([f, cap]) =>
      `<figure data-cap="${esc(cap)}"><img src="/figures/${f}" alt="${esc(cap)}" loading="lazy" onerror="this.closest('figure').remove()"><figcaption>${esc(cap)}</figcaption></figure>`).join("");
    $$("#gallery figure").forEach((fig) => fig.addEventListener("click", () => {
      const lb = $("#lightbox");
      $("img", lb).src = $("img", fig).src;
      $("p", lb).textContent = fig.dataset.cap;
      lb.hidden = false;
    }));
    modelsLoaded = true;
  } catch (e) {
    toast("⚠️ Could not load model metrics: " + e.message, 4000);
  }
}
$("#lightbox").addEventListener("click", () => ($("#lightbox").hidden = true));
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });

/* ------------------------------------------------------------------ start */
async function init() {
  checkHealth();
  setInterval(checkHealth, 30000);
  try {
    INFO = await api("/model-info");
  } catch (e) {
    toast("⚠️ API not reachable: " + e.message, 6000);
    return;
  }
  buildExamples();
  $$("input[name=model]").forEach((r) => (r.disabled = !(r.value in INFO.models)));
  $$("#upload-model option").forEach((o) => (o.disabled = !(o.value in INFO.models)));
  $("#glossary").innerHTML = Object.entries(INFO.categories)
    .map(([c, d]) => `<li><b>${(CAT[c] || {}).icon || ""} ${esc((CAT[c] || {}).label || c)}</b>: ${esc(d.split(": ").slice(-1)[0])}</li>`).join("");
  showTab(location.hash.slice(1) || "check");
}
init();

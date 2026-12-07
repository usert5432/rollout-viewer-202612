"use strict";

// ---------- state ----------

const state = {
  meta: null,
  runs: [],            // [{name, steps}]
  summaries: {},       // run -> [{step, mean, ...}] for every training step
  prompts: {},         // run -> [prompt text]
  stepCache: new Map(),// "run/step" -> Promise<rollouts>
  run: null,
  stepIdx: 0,
  rollouts: [],
  current: -1,         // index into state.rollouts
  filter: "all",
};

const SERIES_VAR = { good: "--series-good", bad: "--series-bad" };
const SMOOTH_WINDOW = 25;

const CHARTS = [
  { key: "mean", title: "Mean score", fmt: (v) => v.toFixed(2) },
  { key: "pass_rate", title: "Pass rate", fmt: pct, domain: [0, 1] },
  { key: "error_rate", title: "Error rate", fmt: pct, domain: [0, 1] },
  { key: "mean_len", title: "Response length (chars, log scale)", fmt: (v) => Math.round(v).toLocaleString(), log: true },
];

const $ = (id) => document.getElementById(id);

function pct(v) { return `${Math.round(v * 100)}%`; }

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function runColor(run) {
  return cssVar(SERIES_VAR[state.meta.runs[run]?.tier] || "--accent");
}

function runLabel(run) {
  return state.meta.runs[run]?.label || run;
}

async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
}

// ---------- rollout helpers ----------

function statusOf(r) {
  if (r.eval?.status === "pass") return "pass";
  if (r.eval?.status === "requirements_failed") return "fail";
  return "error";
}

const STATUS_LABEL = { pass: "✓ pass", fail: "△ fail", error: "✕ error" };

function statusChip(s) {
  return el("span", { class: `status ${s}`, text: STATUS_LABEL[s] });
}

function circuitName(prompt) {
  const m = /\nName:\s*(\S+)/.exec(prompt || "");
  return m ? m[1] : "?";
}

function splitPrompt(prompt) {
  // Prompts are chat-formatted as "system\n...\nuser\n...\nassistant\n<think>\n".
  const parts = [];
  const re = /(?:^|\n)(system|user|assistant)\n/g;
  const marks = [...prompt.matchAll(re)];
  if (!marks.length) return [{ role: "prompt", text: prompt }];
  marks.forEach((m, i) => {
    const start = m.index + m[0].length;
    const end = i + 1 < marks.length ? marks[i + 1].index : prompt.length;
    parts.push({ role: m[1], text: prompt.slice(start, end).trim() });
  });
  return parts.filter((p) => p.text);
}

function groupKey(r) {
  return r.uid.split("_")[0];
}

// ---------- URL hash ----------

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { run: p.get("run"), step: Number(p.get("step")), r: Number(p.get("r")) };
}

function writeHash() {
  const p = new URLSearchParams({ run: state.run, step: currentStep() });
  if (state.current >= 0) p.set("r", state.current);
  history.replaceState(null, "", `#${p}`);
}

function currentSteps() {
  return state.runs.find((r) => r.name === state.run).steps;
}

function currentStep() {
  return currentSteps()[state.stepIdx];
}

function nearestStepIdx(steps, step) {
  let best = 0;
  steps.forEach((s, i) => { if (Math.abs(s - step) < Math.abs(steps[best] - step)) best = i; });
  return best;
}

// ---------- run tabs ----------

function renderTabs() {
  const nav = $("run-tabs");
  nav.replaceChildren();
  nav.setAttribute("role", "tablist");
  for (const run of state.runs) {
    const info = state.meta.runs[run.name] || {};
    nav.append(el("button", {
      class: "run-tab", role: "tab",
      "aria-selected": String(run.name === state.run),
      title: info.source || run.name,
      onclick: () => selectRun(run.name),
    },
      el("i", { class: "key", style: `background:${runColor(run.name)}` }),
      el("span", { text: runLabel(run.name) }),
      el("span", { class: "src", text: info.source || run.name }),
    ));
  }
}

function renderLegend() {
  const lg = $("legend");
  lg.replaceChildren(...state.runs.map((r) =>
    el("span", {}, el("i", { style: `background:${runColor(r.name)}` }), document.createTextNode(runLabel(r.name)))));
  lg.append(el("span", { class: "muted", text: `lines smoothed over ${SMOOTH_WINDOW} steps; faint = raw` }));
}

// ---------- charts ----------

function smooth(values, w) {
  const out = new Array(values.length);
  const half = Math.floor(w / 2);
  for (let i = 0; i < values.length; i++) {
    let sum = 0, n = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(values.length - 1, i + half); j++) { sum += values[j]; n++; }
    out[i] = sum / n;
  }
  return out;
}

const chartViews = [];

function renderCharts() {
  const host = $("charts");
  host.replaceChildren();
  chartViews.length = 0;
  const maxStep = Math.max(...Object.values(state.summaries).flatMap((s) => s.map((d) => d.step)));
  for (const spec of CHARTS) {
    const wrap = el("div", { class: "chart" }, el("h3", { text: spec.title }));
    host.append(wrap);
    const svg = svgEl("svg", { role: "img", "aria-label": `${spec.title} by training step` });
    wrap.append(svg);
    chartViews.push(drawChart(svg, spec, maxStep));
  }
  updateSelectedMarker();
}

function drawChart(svg, spec, maxStep) {
  const W = svg.clientWidth || 600, H = 130;
  const m = { l: 44, r: 8, t: 8, b: 20 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const all = Object.values(state.summaries).flatMap((s) => s.map((d) => d[spec.key]));
  let [lo, hi] = spec.domain || [Math.min(...all), Math.max(...all)];
  const tf = spec.log ? (v) => Math.log10(Math.max(v, 1)) : (v) => v;
  if (spec.log) { lo = Math.floor(tf(lo)); hi = Math.ceil(tf(hi)); }
  if (hi === lo) hi = lo + 1;
  const x = (s) => m.l + ((s - 1) / Math.max(maxStep - 1, 1)) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - (tf(v) - lo) / (hi - lo)) * (H - m.t - m.b);
  const xInv = (px) => 1 + ((px - m.l) / (W - m.l - m.r)) * (maxStep - 1);

  // grid + y labels
  const grid = svgEl("g", { class: "grid" }), axis = svgEl("g", { class: "axis" });
  const ticks = spec.log
    ? Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i))
    : niceTicks(lo, hi, 4);
  for (const t of ticks) {
    const yy = y(t);
    grid.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy }));
    const label = svgEl("text", { x: m.l - 6, y: yy + 3.5, "text-anchor": "end" });
    label.textContent = spec.log ? compact(t) : spec.domain ? pct(t) : compact(t);
    axis.append(label);
  }
  for (const s of niceTicks(1, maxStep, 6)) {
    const label = svgEl("text", { x: x(s), y: H - 5, "text-anchor": "middle" });
    label.textContent = s;
    axis.append(label);
  }
  svg.append(grid, axis);

  // series: faint raw line + smoothed line
  for (const run of state.runs) {
    const data = state.summaries[run.name];
    const color = runColor(run.name);
    const raw = data.map((d) => d[spec.key]);
    const sm = smooth(raw, SMOOTH_WINDOW);
    const path = (vals) => vals.map((v, i) => `${i ? "L" : "M"}${x(data[i].step).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(svgEl("path", { class: "raw", d: path(raw), stroke: color }));
    svg.append(svgEl("path", { class: "smooth", d: path(sm), stroke: color }));
  }

  const selected = svgEl("line", { class: "selected", y1: m.t, y2: H - m.b });
  const cursor = svgEl("line", { class: "cursor", y1: m.t, y2: H - m.b, visibility: "hidden" });
  svg.append(selected, cursor);

  const stepAt = (evt) => {
    const rect = svg.getBoundingClientRect();
    const px = ((evt.clientX - rect.left) / rect.width) * W;
    return Math.round(Math.min(maxStep, Math.max(1, xInv(px))));
  };
  svg.addEventListener("pointermove", (evt) => {
    const step = stepAt(evt);
    for (const v of chartViews) v.showCursor(step);
    showTooltip(evt, step);
  });
  svg.addEventListener("pointerleave", () => {
    for (const v of chartViews) v.hideCursor();
    $("tooltip").hidden = true;
  });
  svg.addEventListener("click", (evt) => {
    const steps = currentSteps();
    selectStepIdx(nearestStepIdx(steps, stepAt(evt)));
  });

  return {
    showCursor(step) { cursor.setAttribute("x1", x(step)); cursor.setAttribute("x2", x(step)); cursor.setAttribute("visibility", "visible"); },
    hideCursor() { cursor.setAttribute("visibility", "hidden"); },
    select(step) { selected.setAttribute("x1", x(step)); selected.setAttribute("x2", x(step)); },
  };
}

function niceTicks(lo, hi, count) {
  const span = hi - lo;
  if (span <= 0) return [lo];
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => span / s <= count) || raw;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

function compact(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return `${+(v / 1e6).toFixed(1)}M`;
  if (a >= 1e3) return `${+(v / 1e3).toFixed(1)}k`;
  return `${+v.toFixed(2)}`;
}

function showTooltip(evt, step) {
  const tt = $("tooltip");
  tt.replaceChildren(el("div", { class: "tt-head", text: `Step ${step}` }));
  for (const run of state.runs) {
    const d = state.summaries[run.name].find((s) => s.step === step);
    tt.append(el("div", { class: "tt-row" },
      el("i", { style: `background:${runColor(run.name)}` }),
      el("span", { text: runLabel(run.name) })));
    if (!d) { tt.append(el("div", { class: "tt-row" }, el("span", { text: "no data" }))); continue; }
    for (const spec of CHARTS) {
      tt.append(el("div", { class: "tt-row" },
        el("span", { text: spec.title.replace(/ \(.*/, "") }),
        el("strong", { text: spec.fmt(d[spec.key]) })));
    }
  }
  tt.hidden = false;
  const pad = 14, r = tt.getBoundingClientRect();
  let left = evt.clientX + pad, top = evt.clientY + pad;
  if (left + r.width > innerWidth - 8) left = evt.clientX - r.width - pad;
  if (top + r.height > innerHeight - 8) top = evt.clientY - r.height - pad;
  tt.style.left = `${Math.max(8, left)}px`;
  tt.style.top = `${Math.max(8, top)}px`;
}

function updateSelectedMarker() {
  for (const v of chartViews) v.select(currentStep());
}

// ---------- step navigation ----------

function loadStep(run, step) {
  const key = `${run}/${step}`;
  if (!state.stepCache.has(key)) {
    state.stepCache.set(key, getJSON(`data/${run}/steps/${step}.json`).catch((e) => {
      state.stepCache.delete(key);
      throw e;
    }));
  }
  return state.stepCache.get(key);
}

async function selectRun(run, stepHint, rolloutHint) {
  // Switching runs keeps the same training step (nearest one available).
  const prevStep = state.rollouts.length ? currentStep() : null;
  state.run = run;
  if (!state.prompts[run]) state.prompts[run] = await getJSON(`data/${run}/prompts.json`);
  renderTabs();
  const steps = currentSteps();
  $("step-slider").max = steps.length - 1;
  const want = Number.isFinite(stepHint) && stepHint > 0 ? stepHint : prevStep ?? steps[0];
  await selectStepIdx(nearestStepIdx(steps, want), rolloutHint);
}

async function selectStepIdx(idx, rolloutHint) {
  const steps = currentSteps();
  state.stepIdx = Math.max(0, Math.min(steps.length - 1, idx));
  const step = steps[state.stepIdx];
  $("step-slider").value = state.stepIdx;
  $("step-num").textContent = step;
  $("step-of").textContent = `of ${state.summaries[state.run]?.at(-1)?.step ?? steps.at(-1)} · showing every 10th`;
  updateSelectedMarker();

  $("rollout-list").replaceChildren(el("div", { class: "loading", text: "Loading…" }));
  const run = state.run;
  let rollouts;
  try {
    rollouts = await loadStep(run, step);
  } catch (e) {
    $("rollout-list").replaceChildren(el("div", { class: "loading", text: `Could not load step: ${e.message}` }));
    return;
  }
  if (run !== state.run || step !== currentStep()) return; // a newer selection won
  state.rollouts = rollouts;
  const keep = Number.isFinite(rolloutHint) && rolloutHint >= 0 && rolloutHint < rollouts.length ? rolloutHint : -1;
  state.current = keep >= 0 ? keep : state.current >= 0 && state.current < rollouts.length ? state.current : 0;
  renderStepStats();
  renderList();
  renderDetail();
  writeHash();
  // warm the neighbours so arrow keys feel instant
  for (const n of [state.stepIdx - 1, state.stepIdx + 1]) if (steps[n] != null) loadStep(run, steps[n]).catch(() => {});
}

function renderStepStats() {
  const counts = { pass: 0, fail: 0, error: 0 };
  for (const r of state.rollouts) counts[statusOf(r)]++;
  const mean = state.rollouts.reduce((a, r) => a + r.score, 0) / (state.rollouts.length || 1);
  $("step-stats").replaceChildren(
    el("span", { class: "stat-pill", text: `mean ${mean.toFixed(2)}` }),
    el("span", { class: "status pass", text: `✓ ${counts.pass}` }),
    el("span", { class: "status fail", text: `△ ${counts.fail}` }),
    el("span", { class: "status error", text: `✕ ${counts.error}` }),
  );
}

// ---------- rollout list ----------

function visibleIndices() {
  return state.rollouts.map((r, i) => i).filter((i) => state.filter === "all" || statusOf(state.rollouts[i]) === state.filter);
}

function renderList() {
  const list = $("rollout-list");
  list.replaceChildren();
  const prompts = state.prompts[state.run];
  const groups = new Map();
  for (const i of visibleIndices()) {
    const k = groupKey(state.rollouts[i]);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(i);
  }
  if (!groups.size) { list.append(el("div", { class: "loading", text: "No rollouts match this filter." })); return; }
  let g = 0;
  for (const idxs of groups.values()) {
    g++;
    const first = state.rollouts[idxs[0]];
    const mean = idxs.reduce((a, i) => a + state.rollouts[i].score, 0) / idxs.length;
    const box = el("div", { class: "group" },
      el("div", { class: "group-head" },
        el("span", {}, el("strong", { text: circuitName(prompts[first.prompt]) }), document.createTextNode(` · group ${g}`)),
        el("span", { text: `mean ${mean.toFixed(2)}` })));
    for (const i of idxs) {
      const r = state.rollouts[i];
      const s = statusOf(r);
      box.append(el("button", {
        class: "row", "data-idx": i, "aria-current": String(i === state.current),
        onclick: () => selectRollout(i),
      },
        el("span", { class: "score", text: r.score.toFixed(2) }),
        statusChip(s),
        el("span", { class: "why", text: r.error || (s === "pass" ? "meets all requirements" : "") })));
    }
    list.append(box);
  }
}

function selectRollout(i) {
  state.current = i;
  for (const row of $("rollout-list").querySelectorAll(".row")) {
    const on = Number(row.dataset.idx) === i;
    row.setAttribute("aria-current", String(on));
    if (on) row.scrollIntoView({ block: "nearest" });
  }
  renderDetail();
  writeHash();
}

function moveRollout(delta) {
  const vis = visibleIndices();
  if (!vis.length) return;
  const pos = vis.indexOf(state.current);
  const next = pos < 0 ? 0 : Math.max(0, Math.min(vis.length - 1, pos + delta));
  selectRollout(vis[next]);
}

// ---------- rollout detail ----------

function kvTable(title, obj, fmt = (v) => (v == null ? "—" : typeof v === "number" ? +v.toPrecision(6) : JSON.stringify(v))) {
  const entries = Object.entries(obj || {});
  if (!entries.length) return null;
  const table = el("table", { class: "kv" });
  for (const [k, v] of entries) table.append(el("tr", {}, el("th", { text: k }), el("td", { text: String(fmt(v)) })));
  return el("div", {}, el("h3", { text: title }), table);
}

function textBlock(title, text, { open = true, className = "" } = {}) {
  return el("details", { class: "block", ...(open ? { open: "" } : {}) },
    el("summary", { text: title }),
    el("pre", { class: `text ${className}`, text }));
}

function renderDetail() {
  const box = $("detail");
  const r = state.rollouts[state.current];
  if (!r) { box.replaceChildren(el("p", { class: "muted", text: "Pick a rollout." })); return; }
  const s = statusOf(r);
  const prompt = state.prompts[state.run][r.prompt] || "";

  const head = el("div", { class: "detail-head" },
    el("span", { class: "big", text: r.score.toFixed(3) }),
    statusChip(s),
    el("span", { text: `${circuitName(prompt)} · step ${r.step}` }),
    el("span", { class: "uid", text: r.uid }),
    el("span", { class: "detail-nav" },
      el("button", { class: "btn", title: "Previous rollout (↑ or k)", onclick: () => moveRollout(-1), text: "↑" }),
      el("button", { class: "btn", title: "Next rollout (↓ or j)", onclick: () => moveRollout(1), text: "↓" })));

  const tables = el("div", { class: "tables" });
  const t1 = kvTable("Reward terms", r.terms);
  if (t1) tables.append(t1);
  for (const [name, t] of Object.entries(r.eval?.tests || {})) {
    const t2 = kvTable(`${name} (${t.status})`, t.measurements);
    if (t2) tables.append(t2);
  }
  for (const k of ["missing", "unknown", "bad"]) {
    if (r.eval?.[k]?.length) tables.append(el("div", {}, el("h3", { text: k }), el("code", { text: r.eval[k].join(", ") })));
  }

  const parts = [head];
  if (r.error) parts.push(textBlock("Error", r.error, { className: "error-box" }));
  if (tables.childNodes.length) parts.push(el("div", { class: "block" }, tables));
  if (r.reasoning) {
    parts.push(textBlock(`Answer (${r.answer.length.toLocaleString()} chars)`, r.answer || "(empty)"));
    parts.push(textBlock(`Reasoning (${r.reasoning.length.toLocaleString()} chars)`, r.reasoning));
  } else {
    parts.push(textBlock(`Output (${r.answer.length.toLocaleString()} chars, no </think>)`, r.answer || "(empty)"));
  }
  for (const p of splitPrompt(prompt)) {
    parts.push(textBlock(`Prompt · ${p.role} (${p.text.length.toLocaleString()} chars)`, p.text, { open: false }));
  }
  box.replaceChildren(...parts);
}

// ---------- wiring ----------

function wire() {
  $("prev-step").addEventListener("click", () => selectStepIdx(state.stepIdx - 1));
  $("next-step").addEventListener("click", () => selectStepIdx(state.stepIdx + 1));
  $("step-slider").addEventListener("input", (e) => {
    const steps = currentSteps();
    $("step-num").textContent = steps[Number(e.target.value)];
  });
  $("step-slider").addEventListener("change", (e) => selectStepIdx(Number(e.target.value)));
  for (const b of document.querySelectorAll("[data-filter]")) {
    b.addEventListener("click", () => {
      state.filter = b.dataset.filter;
      for (const o of document.querySelectorAll("[data-filter]")) o.setAttribute("aria-pressed", String(o === b));
      const vis = visibleIndices();
      if (!vis.includes(state.current)) state.current = vis[0] ?? -1;
      renderList();
      renderDetail();
      writeHash();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowLeft") { selectStepIdx(state.stepIdx - 1); e.preventDefault(); }
    else if (e.key === "ArrowRight") { selectStepIdx(state.stepIdx + 1); e.preventDefault(); }
    else if (e.key === "ArrowDown" || e.key === "j") { moveRollout(1); e.preventDefault(); }
    else if (e.key === "ArrowUp" || e.key === "k") { moveRollout(-1); e.preventDefault(); }
  });
  let resizeTimer;
  addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderCharts, 150); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { renderTabs(); renderLegend(); renderCharts(); });
}

async function init() {
  try {
    [state.meta, state.runs] = await Promise.all([getJSON("data/meta.json"), getJSON("data/runs.json")]);
    // good runs first
    const tierOrder = { good: 0, bad: 1 };
    state.runs.sort((a, b) => (tierOrder[state.meta.runs[a.name]?.tier] ?? 9) - (tierOrder[state.meta.runs[b.name]?.tier] ?? 9));
    const sums = await Promise.all(state.runs.map((r) => getJSON(`data/${r.name}/summary.json`)));
    state.runs.forEach((r, i) => { state.summaries[r.name] = sums[i]; });
  } catch (e) {
    $("detail").replaceChildren(el("p", { text: `Failed to load data: ${e.message}` }));
    return;
  }
  if (state.meta.title) { $("title").textContent = state.meta.title; document.title = state.meta.title; }
  wire();
  renderLegend();
  const h = readHash();
  state.run = state.runs.some((r) => r.name === h.run) ? h.run : state.runs[0].name;
  renderTabs();
  renderCharts();
  await selectRun(state.run, h.step, h.r);
}

init();

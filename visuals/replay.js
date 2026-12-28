"use strict";
const $ = (id) => document.getElementById(id);
const cases = JSON.parse($("examples").textContent);
const state = { index: 0, tick: 0, duration: 0, active: false };
const names = {
  stopped: "Stopped", timeout: "Time limit", collision_lead: "Collision",
  collision_background: "Scenery collision", off_route: "Left route", complete: "Route complete"
};
const n2 = (v) => v.toFixed(2);
const leadX = 991;
const scale = 14.6;
const arms = ["observer", "layer"];
const mobile = matchMedia("(max-width:740px)");
function layout() {
  $("replay").setAttribute("viewBox", mobile.matches ? "0 0 760 862" : "0 0 1200 648");
}
mobile.addEventListener("change", layout);
layout();
function drawLane(arm, record, tick) {
  const el = (field) => $(arm).querySelector('[data-k="' + field + '"]');
  const label = (field, text) => { el(field).textContent = text; };
  const display = (field, visible) => { el(field).style.display = visible ? "" : "none"; };
  const last = record.v.length - 1, k = Math.min(tick, last);
  const speed = record.v[k], gap = record.g[k], x = leadX - gap * scale;
  const onset = record.report, seen = onset !== null && k >= onset;
  const hit = k === last && record.outcome === "collision_lead";
  const goal = $("weather").dataset.target;
  label("state", k === last ? names[record.outcome] + " at " + (last / 10).toFixed(1) + " s"
    : seen ? "First report at " + (onset / 10).toFixed(1) + " s"
    : (arm === "layer" ? "Target speed  " + goal + " m/s" : "Awaiting first report"));
  el("state").setAttribute("fill", hit ? "#ff9373" : "#f6fbff");
  el("vehicle").setAttribute("transform", "translate(" + x.toFixed(2) + " 60)");
  el("trail").setAttribute("d", "M0 60 H" + Math.max(0, x - 82).toFixed(1));
  display("impact", hit);
  display("brakes", k > 0 && record.v[k - 1] - speed > 0.025);
  display("measure", gap > 0.6);
  el("measure").setAttribute("d", "M" + x + " 86v10m0 -5H991m0 -5v10");
  label("speed", n2(speed) + " m/s");
  label("gap", n2(gap) + " m");
  if (seen) {
    label("metric", "At first report  ·  " + n2(record.v[onset]) + " m/s");
    const required = record.v[onset] ** 2 / 6;
    label("braking", n2(required) + " m to brake  " + (required > record.g[onset] ? ">" : "≤")
      + "  " + n2(record.g[onset]) + " m gap");
  } else {
    label("metric", "Braking distance at 3 m/s²");
    label("braking", n2(speed * speed / 6) + " m");
  }
  const sx = (i) => (233 * i / state.duration).toFixed(1);
  const sy = (v) => (54 - 4.8 * v).toFixed(1);
  const path = record.v.slice(0, k + 1).map((v, i) => sx(i) + " " + sy(v)).join("L");
  el("series").setAttribute("d", "M" + path);
  el("tip").setAttribute("cx", sx(k));
  el("tip").setAttribute("cy", sy(speed));
}
function draw(tick) {
  const item = cases[state.index];
  state.tick = Math.max(0, Math.min(state.duration, Math.round(tick)));
  $("time").textContent = (state.tick / 10).toFixed(1) + " s";
  $("progress").setAttribute("width", 1120 * state.tick / state.duration);
  for (const arm of arms) drawLane(arm, item[arm], state.tick);
  $("timeline").value = state.tick;
  $("timeline").setAttribute("aria-valuetext", $("time").textContent);
}
function pause() {
  state.active = false;
  $("play").textContent = "Play";
  cancelAnimationFrame(state.request);
}
function start() {
  if (state.tick >= state.duration) draw(0);
  state.active = true;
  $("play").textContent = "Pause";
  const offset = state.tick;
  const t0 = performance.now();
  function frame(now) {
    if (!state.active) return;
    const tick = offset + Math.floor((now - t0) / 100);
    if (tick !== state.tick) draw(tick);
    if (state.tick >= state.duration) pause();
    else state.request = requestAnimationFrame(frame);
  }
  state.request = requestAnimationFrame(frame);
}
function choose(index) {
  pause();
  state.index = Number(index);
  const item = cases[state.index];
  state.duration = Math.max(...arms.map(a => item[a].v.length)) - 1;
  $("weather").textContent = item.visibility + " m visibility  ·  " + item.weather;
  $("weather").dataset.target = n2(item.target);
  $("timeline").max = state.duration;
  $("case").value = state.index;
  $("record").textContent = "Run IDs " + item.observer.id + " and " + item.layer.id +
    "   ·   Pair " + (state.index + 1) + " of " + cases.length;
  for (const arm of arms) {
    $(arm + "-jump").disabled = item[arm].report === null;
  }
  $("summary").textContent = arms.map(arm => {
    const r = item[arm];
    return (arm === "layer" ? "Safety layer" : "Policy + observer") + " · " +
      names[r.outcome] + " at " + ((r.v.length - 1) / 10).toFixed(1) + " s";
  }).join("    /    ");
  draw(0);
}
cases.forEach((item, i) => {
  $("case").add(new Option(item.street + " · " + item.weather + " · " + item.visibility +
    " m · seed " + item.seed, i));
});
function fromLink() {
  const run = location.hash.slice(1);
  const ix = cases.findIndex(item => arms.some(arm => item[arm].id === run));
  choose(Math.max(0, ix));
}
window.addEventListener("hashchange", fromLink);
$("case").onchange = (e) => {
  choose(e.target.value);
  if (location.protocol !== "file:") history.replaceState(null, "", "#" + cases[state.index].layer.id);
};
$("play").onclick = () => state.active ? pause() : start();
$("restart").onclick = () => { pause(); draw(0); };
$("timeline").oninput = (e) => { pause(); draw(Number(e.target.value)); };
for (const arm of arms) {
  $(arm + "-jump").onclick = () => {
    const k = cases[state.index][arm].report;
    pause();
    if (k !== null) draw(k);
  };
}
fromLink();

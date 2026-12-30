"use strict";
const data = JSON.parse($("measurements").textContent);
const palette = {
  original: "#96c1fa", layer: "#51e5c6", amber: "#ffb678",
  grid: "#345266", title: "#ffffff", axis: "#c2d9e1"
};
const speedArms = ["original", "layer"];

function element(parent, type, attrs, text) {
  const child = document.createElementNS("http://www.w3.org/2000/svg", type);
  for (const [key, value] of Object.entries(attrs)) child.setAttribute(key, value);
  if (text !== undefined) child.textContent = text;
  parent.appendChild(child);
  return child;
}
function graph(id, height) {
  const node = $(id);
  const width = Math.max(290, node.clientWidth);
  node.setAttribute("viewBox", "0 0 " + width + " " + height);
  node.replaceChildren();
  function line(x1, y1, x2, y2, stroke = palette.grid, props = {}) {
    element(node, "line", { x1, y1, x2, y2, stroke, ...props });
  }
  function text(x, y, str, color = palette.axis, anchor = "middle", size = mobile.matches ? 12 : 15) {
    element(node, "text", { x, y, "text-anchor": anchor, fill: color, "font-size": size }, str);
  }
  return { node, width, line, text };
}
function card(container, title, color, fields) {
  const box = document.createElement("div");
  box.className = "result";
  const heading = document.createElement("strong");
  heading.textContent = title;
  heading.style.color = color;
  box.appendChild(heading);
  for (const [key, value] of fields) {
    const row = document.createElement("div");
    const number = document.createElement("b");
    number.textContent = value;
    row.append(key, number);
    box.appendChild(row);
  }
  $(container).appendChild(box);
}

for (const name of Object.keys(data.empty.LF20).sort()) $("street").add(new Option(name, name));
$("street").value = "scene-0051 · seed J";

function emptyRoad() {
  const fog = $("fog").value;
  const street = $("street").value;
  const rows = data.empty[fog];
  const limit = data.limits[fog];
  const step = Number($("cursor").value);
  const {node, width, line, text} = graph("curves", mobile.matches ? 247 : 350);
  const left = mobile.matches ? 26 : 42, bottom = mobile.matches ? 205 : 306;
  const x = t => left + t / 12 * (width - left - 13);
  const y = v => bottom - v * (bottom - 38) / 11;
  $("limit").textContent = "Safe speed " + n2(limit) + " m/s";
  $("second").textContent = (step / 10).toFixed(1) + " s";
  element(node, "rect", {x:x(4), y:y(11), width:x(8)-x(4), height:bottom-y(11), fill:"#203e4d"});
  text(x(0), 23, "Speed (m/s)", palette.axis, "start");
  for (let v=0; v<=10; v+=2) {
    line(x(0), y(v), x(12), y(v));
    text(left-8, y(v)+5, v, palette.axis, "end");
  }
  for (let t=0; t<=12; t+=2) text(x(t), bottom+20, t);
  text(x(6), bottom+40, "Time (s)");
  line(x(0), y(limit), x(12), y(limit), palette.amber, {"stroke-dasharray":"5 4","stroke-width":2});
  line(x(step/10), y(11), x(step/10), bottom, "#c9e2ec", {"stroke-dasharray":"3 4"});
  function trace(run, arm, active) {
    const points = run.v.map((v,i) => x(i / 10).toFixed(2) + "," + y(v).toFixed(2)).join(" ");
    element(node, "polyline", {
      points, fill:"none", stroke:palette[arm], opacity:active ? 1 : .16,
      "stroke-linejoin":"round", "stroke-linecap":"round", "stroke-width":active ? 3 : 1.4
    });
  }
  for(const [name, pair] of Object.entries(rows)) {
    if(name !== street) for(const arm of speedArms) trace(pair[arm], arm, false);
  }
  $("readout").replaceChildren();
  $("counts").replaceChildren();
  for (const arm of speedArms) {
    const run = rows[street][arm];
    trace(run, arm, true);
    if (step < run.v.length) element(node, "circle", {
      cx:x(step / 10), cy:y(run.v[step]), r:5, fill:palette[arm], stroke:"#061926", "stroke-width":2
    });
    const value = document.createElement("span");
    value.className = arm;
    value.textContent = "#" + run.id + " · " + (step < run.v.length
      ? n2(run.v[step]) + " m/s" : names[run.outcome]);
    $("readout").appendChild(value);
    const values = Object.values(rows).map(pair => pair[arm].result);
    const count = key => values.filter(v => v[key]).length + "/" + values.filter(v => key in v).length;
    card("counts", arm === "original" ? "Original policy" : "Safety layer",
         arm === "original" ? "#436288" : "#087c6d",
         [["Needless stop", count("stop")], ["Too fast", count("fast")], ["Lateral failure", count("lateral")]]);
  }
}
$("fog").onchange = $("street").onchange = $("cursor").oninput = emptyRoad;

const observerNames = {
  cosmosr2_see: "Cosmos-Reason2-8B", qwen3vl8b_see: "Qwen3-VL-8B", internvl3_see: "InternVL3-8B",
  llava16_see: "LLaVA-1.6", A2_say: "Alpamayo 2 Super", ft_see: "Fine-tuned · 40–150 m",
  ftd_see: "Fine-tuned · 10–150 m"
};
for (const light of new Set(data.chamber.map(r => r.lighting))) $("light").add(new Option(light, light));

function chamberPlot() {
  const rows = data.chamber.filter(r => r.lighting === $("light").value);
  const small = mobile.matches;
  const gap = small ? 53 : 51;
  const height = gap * rows.length;
  const {node, width, line, text} = graph("ratios", height + 60);
  const left = small ? 12 : 209, right = width - (small ? 8 : 160);
  const x = r => left + Math.log(r / 0.25) / Math.log(2.38 / 0.25) * (right - left);
  element(node,"rect",{x:x(.8), y:15, width:x(1.25)-x(.8), height:height+3, fill:"#275354"});
  for (const v of [.3, .5, 1, 2]) {
    line(x(v),15,x(v),height+18,v===1 ? "#bddde1" : palette.grid,{"stroke-dasharray":"3 3"});
    text(x(v), height+39, v);
  }
  rows.forEach((row,i) => {
    const y = gap*i + (small ? 52 : 42);
    const a = Number(row.conventional), b = Number(row.calibrated);
    const upper = row.calibrated_upper_bound === "1";
    const labelY = small ? y - 17 : y + 5;
    text(2, labelY, observerNames[row.observer], palette.title, "start", small ? 12 : 16);
    text(width-(small ? 61 : 81), labelY, n2(a), palette.amber, "end");
    text(width-3, labelY, (upper ? "≤" : "") + n2(b), palette.layer, "end");
    line(x(a),y,x(b),y,"#9fbcc7",{"stroke-width":2});
    element(node, "rect", { x:x(a)-6, y:y-6, width:12, height:12, rx:1, fill:palette.amber });
    element(node, "circle", { cx:x(b), cy:y, r:6, fill:palette.layer });
    if(upper) element(node, "path", {
      d:"M"+x(b)+" "+y+"h-19l6 -5m-6 5l6 5", stroke:palette.layer, fill:"none", "stroke-width":2
    });
  });
  $("overall").replaceChildren();
  for (const key of ["conventional","calibrated"]) {
    const [err,n,total] = data.summary[key];
    card("overall", key==="conventional" ? "Conventional fog" : "Calibrated fog",
      key==="conventional" ? "#a24d1e" : "#087c6d",
      [["Median error", Math.round(err*100)+"%"], ["Inside band", n+"/"+total]]);
  }
}
$("light").onchange = chamberPlot;

function activeView() {
  const key = location.hash.slice(1);
  if (!key || key === "overview") return "overview";
  if (key === "timing" || key === "lead") return "traffic";
  return ["speed","calibration","traffic","advice","limits"].includes(key) ? key : "braking";
}
function renderActive() {
  const active = activeView();
  if(active==="speed") emptyRoad();
  if(active==="traffic") renderTraffic();
  if(active==="advice") renderAdvice();
  if(active==="limits") renderLimits();
  if(active==="calibration") chamberPlot();
}
function selectView() {
  const active = activeView();
  for(const [key, id] of [["overview","overview-view"],["braking","paired-view"],["speed","speed-view"],["calibration","fog-view"],["traffic","traffic-view"],["advice","advice-view"],["limits","limits-view"]]) {
    $(id).hidden = active !== key;
    const tab = document.querySelector('nav a[href="#'+key+'"]');
    if (active===key) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  if (location.hash==="#timing" || location.hash==="#lead") {
    const isLead = location.hash==="#lead";
    if (isLead) leadTick = -60;
    $("traffic-fog").value = "all";
    $("queue-all").checked = true;
    $("alert-time").value = 0;
    document.querySelector('#traffic-tabs [data-section="advice"]').click();
    requestAnimationFrame(() => {
      const panel = $(isLead ? "lead-panel" : "alert-panel");
      panel.scrollIntoView({block: "start"});
    });
  } else {
    renderActive();
    window.scrollTo(0, 0);
  }
}
window.addEventListener("hashchange", selectView);
window.addEventListener("resize", renderActive);
selectView();

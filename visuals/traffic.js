"use strict";
const trafficData = JSON.parse($("traffic-records").textContent);
const groups = {
  when: ["Immediate", "After 1 s", "After 2 s", "After 3 s"],
  how: ["Original policy", "Observer alone", "Immediate", "Real time", "Braking limit"],
  bias: ["20% below", "Immediate", "20% above", "40% above"],
  advice: ["No advice","Single driver","Fixed speed","Ten drivers"]
};
const descriptions = {
  when: "The policy drives without the layer until it receives visibility. Select a row to inspect the stops and the response of the first follower.",
  how: "The layer adjusts speed before detection. The real-time observer uses one camera at 2 Hz with a 0.7 s delay. The last row keeps that observer and limits travel along the path during braking.",
  advice: "The vehicle uses the real-time observer and the waypoint limit. Only the desired speeds of the ten followers vary across rows.",
  bias: "The layer receives an estimate above or below the actual visibility. The fog on the road stays the same."
};
const display = (key, mode) => key !== "Immediate" ?
  ({"Single driver":"One-driver rule","Ten drivers":"Ten-driver rule","Fixed speed":"Fixed speed"})[key] || key :
  ({when:"Immediate", how:"Safety layer", bias:"Accurate"})[mode];
let trafficMode = "when";
let treatment = "After 2 s";
const trafficPolicy = $("traffic-policy");
for (const name of Object.keys(trafficData)) trafficPolicy.add(new Option(name, name));
const fmtN = n => n.toLocaleString("en-US");
const rateText = (a, n) => (Math.round(a * 1000 / n) / 10).toFixed(1) + "%";

const followerData = JSON.parse($("follower-records").textContent);
let followerPosition = 0;
const rearHelp = {
  baseline: "Each driver responds after the vehicle directly ahead comes within sight. Select a position to compare conflict rates.",
  immediate: "Drivers respond as soon as the vehicle ahead comes into view. Fog still limits how far they can see.",
  continuous: "Every driver can track the vehicle ahead at any distance and react immediately. The starting gaps stay the same.",
  unsettled: "Drivers start at their desired gaps. They retain their original visual ranges and reaction times."
};
function plotSpeedChange(trace,seconds) {
  $("paired-speed").hidden = !trace;
  if (!trace) return;
  const bound = Math.max(.5, Math.ceil(Math.max(...trace.v.map(Math.abs))*2)/2);
  const delta = trace.v[trace.v.length-1];
  const signed = (delta<-.004999 ? "−" : delta>.004999 ? "+" : "") + Math.abs(delta).toFixed(2);
  $("difference-at").textContent = signed+" m/s at "+seconds+" s";
  const ties = trace.n-trace.higher-trace.lower;
  $("difference-sign").textContent = trace.higher+" faster · "+trace.lower+" slower"+(ties ? " · "+ties+" tied" : "");
  $("difference-top").textContent = "+"+bound;
  $("difference-bottom").textContent = "−"+bound;
  $("difference-end").textContent = seconds+" s";
  const points = trace.v.map((v,i)=> (400*i/(trace.v.length-1))+","+(43-43*v/bound));
  $("difference-line").setAttribute("points",points.join(" "));
}
function renderFollowers() {
  const when = trafficMode === "when";
  $("follower-view").hidden = !when;
  if (!when) return;
  const seconds = ({"After 1 s":1,"After 2 s":2,"After 3 s":3})[treatment] || 2;
  const model = trafficPolicy.value;
  const item = followerData[model][seconds][$("traffic-fog").value];
  const picker = $("rear-mode");
  picker.hidden = seconds !== 2 || item.pairs === 0;
  const mode = seconds === 2 ? picker.value : "baseline";
  const count = item.pairs;
  const cars = count * 200;
  const title = model + " · Immediate vs " + seconds + " s late. ";
  $("rear-eligibility").textContent = title + (count === 0 ?
    "No paired approach met the stopping criteria under both timings." :
    "The test vehicle stopped successfully under both timings in " + count +
    (count === 1 ? " pair. " : " pairs. ") + "Each position compares " + fmtN(cars) + " simulated followers.");
  $("rear-data").hidden = !count;
  const bins = $("rear-bars");
  bins.replaceChildren();
  plotSpeedChange(item.difference,seconds);
  if (!count) return;
  $("rear-late").textContent = seconds + " s late";
  $("rear-explanation").textContent = rearHelp[mode];
  const [a,b] = item.counts[mode];
  const percent = k => (k * 100 / cars).toFixed(2) + "%";
  function setActive(i) {
    followerPosition = i;
    for (const [j,button] of Array.from(bins.children).entries())
      button.setAttribute("aria-pressed",i===j);
    const gap = b[i]-a[i];
    const effect = gap === 0 ? "No change" :
      (gap < 0 ? "−" : "+") + (Math.abs(gap)*100/cars).toFixed(2) + " percentage points";
    $("rear-diff").textContent = "Follower " + (i+1) + " · " + percent(a[i]) + " → " + percent(b[i]) + " · " + effect;
  }
  for (let i=0; i<10; i++) {
    const button = document.createElement("button");
    const bars = document.createElement("span");
    const index = document.createElement("b");
    index.textContent = i+1;
    for (const v of [a[i],b[i]]) {
      const bar = document.createElement("i");
      bar.style.height = (100*v/cars) + "%";
      bars.append(bar);
    }
    const label = "Follower " + (i+1) + ", immediate " + percent(a[i]) + ", late " + percent(b[i]);
    button.title = label;
    button.setAttribute("aria-label",label);
    button.append(bars,index);
    button.onclick = () => setActive(i);
    bins.append(button);
  }
  setActive(followerPosition);
}
$("rear-mode").onchange = () => renderFollowers();
const adviceNotes = {
  "No advice": "Drivers keep their original desired speeds.",
  "Single driver": "All ten drivers use the speed calculated for one driver at the current visibility.",
  "Fixed speed": "Each driver uses the same desired speed in every fog condition. It equals that driver's average under the ten-driver rule.",
  "Ten drivers": "All ten drivers use the same limit. It sets a lower speed to account for the risk that any one of them may need more room to stop than they can see."
};
function renderBraking(values) {
  $("brake-pairs").hidden = trafficMode !== "advice";
  if (trafficMode !== "advice") return;
  const [pairs, before, after] = values.slice(5);
  const n = 200 * pairs;
  $("brake-pair-count").textContent = pairs ?
    pairs + (pairs === 1 ? " paired approach" : " paired approaches") + " with a qualifying stop. Each bar counts how often the immediate follower meets a conflict criterion in " + fmtN(n) + " replays." :
    "No paired approach met the stopping criteria under both braking rules.";
  $("brake-definition").textContent = adviceNotes[treatment];
  const chart = $("brake-dots");
  chart.replaceChildren();
  if (!pairs) return;
  for (const [label,k] of [["Without waypoint limit",before],["With waypoint limit",after]]) {
    const row=document.createElement("div");
    const track=document.createElement("span");
    const fill=document.createElement("i"), value=document.createElement("b");
    fill.style.width=(k*100/n)+"%";
    track.append(fill);
    value.textContent=rateText(k,n);
    row.append(label,track,value);
    chart.append(row);
  }
}
const queueData = JSON.parse($("queue-records").textContent);
function renderAlert(data) {
  const z = data.timing, times = z.tick;
  const t = Math.round(Number($("alert-time").value)*20);
  const svg = $("alert-curve");
  const width = Math.max(255,Math.round(svg.getBoundingClientRect().width));
  const h = width<520 ? 226 : 262;
  const left = 47, right = width-14, top = 14, base = h-46;
  const last = z.report_time.at(-1), early = z.start.at(-1);
  const ceiling = Math.max(4,Math.ceil(25*Math.max(last,early)/z.n)*4);
  const focused = $("alert-focus").checked;
  const startTick = Math.round(20*Number($("alert-time").min));
  const endTick = Math.round(20*Number($("alert-time").max));
  const x = tick => left+(right-left)*(tick-startTick)/(endTick-startTick);
  const y = count => base-(base-top)*(100*count/z.n)/ceiling;
  const timeText = t ? (t<0 ? "−":"+") + (Math.abs(t)/20).toFixed(2) + " s" : "0 s";
  $("alert-seconds").textContent=timeText;
  $("alert-sample").textContent="For the "+fmtN(z.n)+" replays of successful stops, the curves show the share with at least one contact. The camera captured the image 0.7 s before the first report.";
  for(const button of $("alert-events").querySelectorAll("button")){
    button.setAttribute("aria-pressed",String(Number(button.dataset.t)===t));
  }
  svg.replaceChildren();
  svg.setAttribute("viewBox","0 0 "+width+" "+h);
  function add(tag,attrs,label) {
    const el = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    if(label!==undefined) el.textContent=label;
    svg.append(el);
  }
  function label(x,y,text,anchor="middle") {
    add("text",{x,y,"text-anchor":anchor,"font-size":14,fill:"#41596b"},text);
  }
  for(let j=0;j<=4;j++){
    const level = base-(base-top)*j/4;
    add("line",{x1:left,x2:right,y1:level,y2:level,stroke:"#d1e0e4"});
    label(left-8,level+5,ceiling*j/4+"%","end");
  }
  const scale = focused ? [-5,-2,0,2,5] : (width<520 ? [0,30,60,90] : [-10,0,15,30,45,60,75,90]);
  for(const s of scale){
    label(x(s*20),base+19,String(s).replace("-","−"));
  }
  label((left+right)/2,base+40,"Time from first report (s)");
  add("line",{x1:x(0),x2:x(0),y1:top,y2:base,stroke:"#536878","stroke-dasharray":"3 4"});
  if(focused) add("line",{x1:x(-14),x2:x(-14),y1:top,y2:base,stroke:"#536878","stroke-dasharray":"3 4"});
  if(t) add("line",{x1:x(t),x2:x(t),y1:top,y2:base,stroke:"#244350"});
  for (const [key,color,id] of [["report_time","#b45321","report"],["start","#087c6d","start"]]) {
    let prior=0, v=0, d="";
    for(const [i,tick] of times.entries()){
      if(tick>endTick) break;
      if(tick<=t) v=z[key][i];
      if(tick<=startTick) prior=z[key][i];
      else d+=" H"+x(tick).toFixed(2)+" V"+y(z[key][i]).toFixed(2);
    }
    d="M"+left+" "+y(prior).toFixed(2)+d;
    add("path",{d:d+" H"+right,stroke:color,"stroke-width":3,fill:"none"});
    add("circle",{cx:x(t),cy:y(v),r:5,fill:color,stroke:"white","stroke-width":1});
    $("alert-"+id).textContent=rateText(v,z.n);
    $("alert-"+id).parentElement.dataset.count=fmtN(v);
  }
  const events = times.filter(k => k <= t).length;
  const contacted = events ? z.report_time[events-1] : 0;
  const remaining = z.n - contacted;
  const point = t === -14 ? "image capture" : t === 0 ? "the first report" : "this time";
  const when = t <= 0 ? "If drivers wait until " + point : "With advice at the first report";
  $("possible-rate").textContent = rateText(remaining,data.n);
  $("possible-pairs").textContent = when + ", at most " + fmtN(remaining) + " of " + fmtN(data.n) +
    " pairs can still succeed. This upper bound assumes drivers prevent every subsequent contact.";
  $("alert-reading").textContent="Over 120 s, the share of successful stops without contact across all "+fmtN(data.n)+" pairs was "+
    rateText(z.n-last,data.n)+" with advice at the first report and "+rateText(z.n-early,data.n)+" with advice at the start.";
  const [zero,front,...rear] = z.earlier_by_place;
  const inside=rear.slice(0,9).reduce((a,b)=>a+b,0);
  if(zero || rear[9] || z.opposite) throw new Error("New contact order needs a separate breakdown");
  let paired="With either start time, each platoon had the same contact outcome.";
  if(z.avoided) {
    paired="Early advice prevented contact in "+fmtN(z.avoided)+" paired replays.";
    if(front+inside) {
      paired+=" By the first report, the immediate follower had hit the test vehicle in "+fmtN(front)+
        " of these replays and two followers had made contact in "+fmtN(inside)+" others.";
    } else paired+=" All these contacts occurred after the first report.";
  }
  $("alert-pair").textContent=paired;
  for (const [id,n] of [
    ["sync-report",z.n-last],["sync-start",z.n-early],
    ["mean-report",z.delays.mean_report],["mean-start",z.delays.mean_start],
    ["individual-report",z.delays.individual_report],["individual-start",z.delays.individual_start]
  ]) {
    const cell=$(id);
    cell.textContent=rateText(n,data.n);
    cell.style.setProperty("--rate",cell.textContent);
    cell.title=fmtN(n)+" / "+fmtN(data.n);
  }
}
for(const event of $("alert-events").querySelectorAll("button")){
  event.onclick=()=>{
    const slider=$("alert-time");
    slider.value=Number(event.dataset.t)/20;
    slider.dispatchEvent(new Event("input"));
  };
}
$("alert-focus").onchange = () => {
  const slider=$("alert-time");
  const narrow=$("alert-focus").checked;
  const value=Number(slider.value);
  slider.min=narrow ? -5 : -12;
  slider.max=narrow ? 5 : 90;
  slider.value=narrow && Math.abs(value)>5 ? 0 : value;
  slider.dispatchEvent(new Event("input"));
};
$("alert-time").oninput = () => {
  const model = $("queue-all").checked ? "All policies" : trafficPolicy.value;
  const selected = queueData[model][$("traffic-fog").value];
  if(selected.stops) renderAlert(selected);
};
let queuePosition = 1;
let reached = 5;
const reachOptions = Array.from($("reach-options").querySelectorAll("button"));
for (const option of reachOptions) {
  option.onclick = () => {
    reached=Number(option.dataset.k);
    renderQueue();
  };
}
function renderReach(dataset) {
  const active=dataset.coverage[reached];
  const values=active.positions;
  const peak=Math.max(1,...Object.values(dataset.coverage).flatMap(x=>x.positions.slice(1,11)));
  for(const option of reachOptions) option.setAttribute("aria-pressed",Number(option.dataset.k)===reached);
  $("reach-front").textContent=rateText(active.near,dataset.n);
  $("reach-platoon").textContent=rateText(values[0],dataset.n);
  const plot=$("reach-plot");
  plot.replaceChildren();
  function select(i){
    Array.from(plot.children).forEach((el,j)=>el.setAttribute("aria-pressed",i===j+1));
    const next=i===1?"the test vehicle":"follower "+(i-1);
    $("reach-value").textContent="Follower "+i+" strikes "+next+" first in "+
      fmtN(values[i])+" of "+fmtN(dataset.stops*200)+" replays with a successful stop. "+
      (values[11]?fmtN(values[11])+" simultaneous events are separate. ":"")+
      "Green numbers mark drivers following the advice.";
  }
  for(let i=1;i<=10;i++){
    const button=document.createElement("button");
    const track=document.createElement("span"),bar=document.createElement("i");
    button.classList.toggle("receives",i<=reached);
    button.setAttribute("aria-label","Follower "+i+(i<=reached?", following advice":", original desired speed")+
      ", "+values[i]+" first contacts");
    bar.style.height=(100*values[i]/peak)+"%";
    track.append(bar);
    button.append(track,String(i));
    button.onclick=()=>select(i);
    plot.append(button);
  }
  select(reached===10?1:reached+1);
}
let leadTick = -60;
function renderLead(dataset) {
  const q = dataset.lead;
  const ticks = q.tick;
  const slider = $("lead-time");
  const index = ticks.indexOf(leadTick);
  const time = (leadTick < 0 ? "−" : leadTick ? "+" : "") + Math.abs(leadTick / 20) + " s";
  slider.max = ticks.length - 1;
  slider.value = index;
  slider.setAttribute("aria-valuetext", time + " from image capture");
  $("lead-seconds").textContent = time;
  $("lead-sample").textContent = "Success requires a stop with enough clearance and no contact among the eleven vehicles. The rates include all " +
      fmtN(dataset.n) + " pairs of approaches and platoons, including failed stops.";
  function select(tick) {
    leadTick = tick;
    renderLead(dataset);
  }
  slider.oninput = () => select(ticks[Number(slider.value)]);
  for(const event of $("lead-events").querySelectorAll("button")) {
    event.setAttribute("aria-pressed", String(Number(event.dataset.t) === leadTick));
    event.onclick = () => select(Number(event.dataset.t));
  }
  const svg = $("lead-curve");
  const width = Math.max(232, Math.round(svg.getBoundingClientRect().width));
  const left = width<480 ? 46 : 54, right = width-16, top = 32, base = 204;
  const minimum = 100*Math.min(...q.ten,...q.standard)/dataset.n;
  const maximum = 100*Math.max(...q.ten,...q.standard)/dataset.n;
  const step = Math.max(5,5*Math.ceil((maximum-minimum)/25));
  const low = Math.max(0,step*Math.floor(minimum/step)-step);
  const high = Math.min(100,step*Math.ceil(maximum/step)+step);
  const x = t => left+(right-left)*(t-ticks[0])/(ticks.at(-1)-ticks[0]);
  const y = pct => base-(base-top)*(pct-low)/(high-low);
  svg.setAttribute("viewBox","0 0 "+width+" 253");
  svg.replaceChildren();
  svg.onclick = ev => {
    const p = (ev.clientX-svg.getBoundingClientRect().left)*width/svg.getBoundingClientRect().width;
    select(ticks.reduce((a,b) => Math.abs(x(a)-p) <= Math.abs(x(b)-p) ? a : b));
  };
  const draw = (name,attrs,label) => {
    const child=document.createElementNS("http://www.w3.org/2000/svg",name);
    for (const [k,v] of Object.entries(attrs)) child.setAttribute(k,v);
    if(label!==undefined) child.textContent=label;
    svg.append(child);
  };
  const label = (a,b,word,anchor="middle") => draw("text",{x:a,y:b,"text-anchor":anchor,"font-size":14,fill:"#365268"},word);
  label(left,18,"Platoon success","start");
  for (let pct=low;pct<=high;pct+=step) {
    draw("line",{x1:left,x2:right,y1:y(pct),y2:y(pct),stroke:"#d1e0e4"});
    label(left-7,y(pct)+5,pct+"%","end");
  }
  const grid = width<445 ? [-15,-10,-5,0,2] : [-15,-12,-9,-6,-3,0,2];
  for(const s of grid) label(x(s*20),base+21,String(s).replace("-","−"));
  label((left+right)/2,base+44,"Time from capture (s)");
  for (const t of [0,14]) draw("line",{x1:x(t),x2:x(t),y1:top,y2:base,stroke:"#798e9f","stroke-dasharray":"3 4"});
  draw("line",{x1:x(leadTick),x2:x(leadTick),y1:top,y2:base,stroke:"#163949","stroke-width":1.5});
  const series = [["standard","#436288","6 4"],["ten","#087c6d","none"]];
  for (const [key,color,dash] of series) {
    const points = ticks.map((t,i)=>x(t).toFixed(2)+","+y(100*q[key][i]/dataset.n).toFixed(2)).join(" ");
    draw("polyline",{points,fill:"none",stroke:color,"stroke-width":3,"stroke-dasharray":dash,"stroke-linejoin":"round"});
    const count = q[key][index];
    $("lead-"+key).textContent = rateText(count,dataset.n);
    $("lead-"+key).parentElement.dataset.count = fmtN(count);
  }
  for (const [key,color] of series) {
    draw("circle",{cx:x(leadTick),cy:y(100*q[key][index]/dataset.n),r:key==="standard"?6:4,fill:color,stroke:"white","stroke-width":1.4});
  }
  const delta=q.ten[index]-q.ten[ticks.indexOf(14)];
  const g = delta===0 ? "matches the " + fmtN(q.ten[index]) + " successes" :
            "gives "+fmtN(Math.abs(delta))+(delta>0?" more":" fewer")+" successful pairs than";
  const clamped=q.clipped[index];
  const start = clamped ? " In " + clamped + " of "+dataset.stops+" qualifying stops the requested time falls before the approach, so drivers act at the start." : "";
  $("lead-reading").textContent = (leadTick===14 ? "At the first report, FogSpeed gives "+fmtN(q.ten[index])+" successes." :
    "At "+time+", FogSpeed "+g+(delta===0 ? " at the first report." : " waiting for the first report.")) + start;
}

function renderQueue() {
  const visible = trafficMode === "advice";
  $("queue-view").hidden = !visible;
  if (!visible) return;
  const model = $("queue-all").checked ? "All policies" : trafficPolicy.value;
  const fog = $("traffic-fog").value;
  const dataset = queueData[model][fog];
  const time = Number($("queue-time").value);
  const region = $("queue-plot");
  $("queue-main").hidden = dataset.stops === 0;
  const header = model + " · " + $("traffic-fog").selectedOptions[0].text + ". ";
  $("queue-sample").textContent = header + (dataset.stops ?
    "Rates show how often the vehicle stops and all ten followers avoid contact in " +
    fmtN(dataset.n) + " pairs. The bars count first contacts by position." :
    "No approach met the stopping criteria, so there are no platoons to replay.");
  $("queue-seconds").textContent = time + " s";
  if (!dataset.stops) return;
  renderLead(dataset);
  renderAlert(dataset);
  renderReach(dataset);
  const fixed = dataset.fixed[time];
  const ten = dataset.ten[time];
  const ceiling = Math.max(1,...dataset.fixed[120],...dataset.ten[120]);
  for (const rule of ["fixed","ten"]) {
    const hits = dataset[rule][time].reduce((a,b) => a+b,0);
    $("queue-"+rule).textContent = rateText(dataset.stops*200-hits,dataset.n);
  }
  const choose = i => {
    queuePosition = i;
    Array.from(region.children).forEach((el,j) => el.setAttribute("aria-pressed",i===j));
    $("queue-value").textContent = "By " + time + " s, the follower at position " + (i+1) +
      " has struck the vehicle ahead first in " + fmtN(fixed[i]) + " replays at fixed speeds and " +
      fmtN(ten[i]) + " under the ten-driver rule.";
  };
  region.replaceChildren();
  for (let i=0;i<10;i++) {
    const button = document.createElement("button");
    const bars = document.createElement("span");
    button.setAttribute("aria-label","Position "+(i+1)+", first contacts at fixed speeds "+fixed[i]+
                         ", under the ten-driver rule "+ten[i]);
    for (const n of [fixed[i],ten[i]]) {
      const bar = document.createElement("i");
      bar.style.height = (100*n/ceiling)+"%";
      bars.append(bar);
    }
    button.append(bars,String(i+1));
    button.onclick = () => choose(i);
    region.append(button);
  }
  choose(queuePosition);
}
$("queue-all").onchange = renderQueue;
$("queue-time").oninput = renderQueue;
function renderTraffic(restoreFocus = false) {
  renderQueue();
  renderFollowers();
  const section = trafficData[trafficPolicy.value];
  const fog = $("traffic-fog").value;
  const arms = groups[trafficMode];
  const panel = $("traffic-bars");
  panel.replaceChildren();
  const drives = fog === "all" ? 80 : 20;
  const n = 200 * drives;
  $("traffic-count").textContent = drives + " approaches × 200 platoons each. Green shows a stop with no follower conflict.";
  $("traffic-question").textContent = descriptions[trafficMode];
  for (const key of arms) {
    const row = section[key][fog];
    const pick = document.createElement("button");
    pick.setAttribute("aria-pressed", key === treatment);
    const label = document.createElement("span");
    label.className = "treatment";
    label.textContent = display(key, trafficMode);
    const bar = document.createElement("span");
    bar.className = "bar";
    const percent = document.createElement("strong");
    percent.textContent = rateText(row[0], n);
    pick.setAttribute("aria-label", label.textContent + ", " + percent.textContent + " stop with no follower conflict");
    const category = ["free", "risk", "other", "crash"];
    const outcomes = ["Stop, no conflict", "Stop, conflict", "Other outcome", "Collision ahead"];
    for (const [i, cls] of category.entries()) {
      const part = document.createElement("span");
      part.className = cls;
      part.style.width = row[i] / n * 100 + "%";
      part.title = outcomes[i] + " · " + fmtN(row[i]) + " / " + fmtN(n);
      bar.append(part);
    }
    pick.append(label, bar, percent);
    pick.onclick = () => { treatment = key; renderTraffic(true); };
    panel.append(pick);
    if (restoreFocus && key === treatment) pick.focus({preventScroll:true});
  }
  renderBraking(section[treatment][fog]);
  const [free, risk, other, crash, lateral] = section[treatment][fog];
  const stops = (free + risk) / 200;
  const fraction = k => k + " / " + drives;
  $("traffic-stop").textContent = fraction(stops);
  $("traffic-free").textContent = fmtN(free) + " / " + fmtN(n);
  $("traffic-crash").textContent = fraction(crash / 200);
  $("traffic-lateral").textContent = fraction(lateral);
  const title = trafficPolicy.value + " · " + display(treatment, trafficMode);
  $("traffic-reading").textContent = title + ". " + (stops === 0 ?
    "The vehicle did not stop behind the car with a gap of at least 0.5 m and stay on the road in any approach." :
    "In the " + stops + (stops === 1 ? " approach" : " approaches") + " with a qualifying stop, the first follower avoided a conflict in " +
    rateText(free, free + risk) + " of platoons.");
}
for (const tab of $("traffic-tabs").querySelectorAll("button")) {
  tab.onclick = () => {
    trafficMode = tab.dataset.section;
    if (!groups[trafficMode].includes(treatment)) treatment = trafficMode==="advice"?"No advice":"Immediate";
    for (const node of $("traffic-tabs").querySelectorAll("button"))
      node.setAttribute("aria-pressed", node === tab);
    renderTraffic();
  };
}
trafficPolicy.onchange = () => renderTraffic();
$("traffic-fog").onchange = () => renderTraffic();

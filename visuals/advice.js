const adviceData = JSON.parse($("advice-records").textContent);
const advicePolicy = $("advice-policy"), roadSource = $("advice-dataset");
const adviceChoices = [
  ["reference","Reference","#b9ccdc"],
  ["single","One driver","#ffc28a"],
  ["fixed","Fixed","#ecdfb5"],
  ["platoon","Ten drivers","#5ae4c6"]
];
for (const source of Object.keys(adviceData)) roadSource.add(new Option(source,source));
for (const policy of Object.keys(adviceData[roadSource.value])) advicePolicy.add(new Option(policy,policy));
let adviceVis = "all", adviceOutcome = "contact";
function adviceValue(value,label) {
  const box = document.createElement("div");
  box.className = "advice-bar";
  const outer = document.createElement("span"), fill = document.createElement("i");
  fill.style.width = (100*value)+"%";
  outer.append(fill);
  const b = document.createElement("b");
  b.textContent=label;
  box.append(outer,b);
  return box;
}
function renderAdvice() {
  const table = adviceData[roadSource.value][advicePolicy.value];
  const entry = table[adviceVis], n=entry.cases*200;
  $("advice-question").textContent="How often does the vehicle stop while all ten followers avoid "+(adviceOutcome==="contact"?"contact":"conflicts")+"?";
  $("advice-label").textContent="Stop and no "+adviceOutcome;
  const area=$("advice-rows");
  area.replaceChildren();
  for(const [name,label,ink] of adviceChoices) {
    const row = document.createElement("div");
    row.className="advice-row";
    row.style.setProperty("--ink",ink);
    const title=document.createElement("strong");
    title.textContent=label;
    const data=entry.rules[name], rate=data[adviceOutcome]/n;
    row.append(title,adviceValue(data.desired/10,data.desired.toFixed(2)+" m/s"),
                     adviceValue(rate,rateText(data[adviceOutcome],n)));
    row.setAttribute("aria-label",label+": "+fmtN(data[adviceOutcome])+" of "+fmtN(n));
    area.append(row);
  }
  $("advice-count").textContent=entry.stops+" of "+entry.cases+" approaches ended in a qualifying stop. Each rate uses all "+fmtN(n)+" cases across 200 simulated platoons.";
  const panel=$("advice-deltas");
  panel.replaceChildren();
  for(const v of ["10","20","40"]) {
    const g=table[v], r=g.rules;
    const diff=r.platoon[adviceOutcome]-r.fixed[adviceOutcome];
    const delta=(Math.round(Math.abs(diff)*1000/(200*g.cases))/10).toFixed(1);
    const tile=document.createElement("button");
    tile.type="button";
    tile.setAttribute("aria-pressed",String(adviceVis===v));
    const condition=document.createElement("span");
    condition.textContent=v+" m visibility";
    const value=document.createElement("strong");
    value.textContent=(diff>0?"+":diff<0?"−":"")+delta;
    if(diff<0)value.className="drop";
    const tag=document.createElement("span");
    tag.textContent=g.cases+" drives";
    tile.append(condition,value,tag);
    tile.onclick=()=>{adviceVis=v;renderAdvice();$("advice-visibility").querySelector('[data-v="'+v+'"]').focus()};
    panel.append(tile);
  }
  $("advice-units").textContent="The numbers give the change in percentage points from the fixed rule to the ten-driver rule. Select a visibility to compare all four rules.";
  for (const node of $("advice-visibility").children) node.setAttribute("aria-pressed",String(node.dataset.v===adviceVis));
  for (const node of $("advice-outcome").children) node.setAttribute("aria-pressed",String(node.dataset.event===adviceOutcome));
}
for (const node of $("advice-visibility").children) node.onclick=()=>{adviceVis=node.dataset.v;renderAdvice()};
for (const node of $("advice-outcome").children) node.onclick=()=>{adviceOutcome=node.dataset.event;renderAdvice()};
advicePolicy.addEventListener("change",renderAdvice);
roadSource.addEventListener("change",renderAdvice);

const limitsData = JSON.parse($("limits-records").textContent);
const limitsRules = [
  ["wait", "Wait for detection", "None → Matched", "#ffc18e"],
  ["constant", "Keep one limit", "3.65 → 3.65 m/s", "#c0d0de"],
  ["preset", "Tighten the limit", "3.65 → 1.96 m/s", "#c0d0de"],
  ["update", "Update at the report", "3.65 m/s → Matched", "#8fcef5"],
  ["start", "Match from the start", "Matched → Matched", "#58e1c3"]
];
for (const key of Object.keys(limitsData)) $("limits-policy").add(new Option(key,key));
function renderLimits() {
  const model = $("limits-policy").value, condition = $("limits-fog").value;
  const sample = limitsData[model][condition];
  const num = n => n.toLocaleString("en-US");
  const pct = (a,b) => (100*a/b+1e-10).toFixed(1)+"%";
  const node = (tag,txt) => {
    const n = document.createElement(tag);
    if(txt !== undefined) n.textContent=txt;
    return n;
  };
  const totals=$("limits-totals"), rows=$("limits-rows");
  totals.replaceChildren();
  rows.replaceChildren();
  for(const [value,label] of [[sample.approaches,"approaches"],[sample.stops,"qualifying stops"],
    [sample.pairs,"pairs"],[sample.replays,"replays"]]){
    const container=node("span");
    container.append(node("b",num(value)),label);
    totals.append(container);
  }
  const measure=(title,text,quantity,ratio)=>{
    const box = node("div"), stats = node("div");
    box.className="limits-measure";
    box.dataset.unit=title;
    box.setAttribute("aria-label",title);
    stats.append(node("b",text));
    if(quantity!==null) stats.append(node("span",num(quantity)));
    box.append(stats);
    if(ratio!==null){
      const bar=node("i"), fill=node("i");
      bar.setAttribute("aria-hidden","true");
      fill.style.width=(100*ratio)+"%";
      bar.append(fill);
      box.append(bar);
    }
    return box;
  };
  for(const [arm,label,rule,tone] of limitsRules){
    const value=sample[arm], row=node("article"), name=node("div");
    row.dataset.rule=arm;
    row.className="limits-grid";
    row.style.setProperty("--tone",tone);
    const order=node("span",rule);
    order.className="limits-rule";
    name.append(node("strong",label),order);
    row.append(name,
      measure("Success",pct(value.successes,sample.pairs),value.successes,value.successes/sample.pairs),
      sample.replays ? measure("Contact",pct(value.contacts,sample.replays),value.contacts,value.contacts/sample.replays)
                     : measure("Contact","No replays",null,null),
      sample.replays ? measure("Travel in 8 s",value.meters.toFixed(2)+" m",null,value.meters/100)
                     : measure("Travel in 8 s","No replays",null,null)
    );
    rows.append(row);
  }
  const extra = sample.start.successes - sample.wait.successes;
  const delta = sample.replays ? sample.start.meters-sample.update.meters : null;
  const note = sample.replays
    ? (extra===0 ? "Matching from the start and waiting for detection each give "+num(sample.start.successes)+" successes."
                 : "Matching from the start gives "+num(Math.abs(extra))+(extra>0?" more":" fewer")+" successful pairs than waiting for detection.")+
      (Math.abs(delta)<0.005 ? " Travel matches the 3.65 m/s rule with an update."
         : " Compared with an initial limit of 3.65 m/s and an update at the report, drivers travel "+
           Math.abs(delta).toFixed(2)+" m "+(delta>0?"farther":"less")+" on average in eight seconds.")
    : "No approach ends in a qualifying stop. All "+num(sample.pairs)+" pairs count as failures. There is no follower replay for this selection.";
  $("limits-summary").textContent=note;
}
$("limits-policy").addEventListener("change",renderLimits);
$("limits-fog").addEventListener("change",renderLimits);

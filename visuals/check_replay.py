"""Check the offline page against the released traces in Chromium."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright
from replay import comparisons, samples

from visuals.advice_panel import panel as advice
from visuals.calibrated_panel import panel as calibrated
from visuals.follower_panel import panel as positions
from visuals.queue_panel import panel as queue_sample
from visuals.traffic_panel import panel

DOC = Path(__file__).resolve().parents[1] / "docs/index.html"

# Test the event handlers, all snapshots at the decision times, and the narrow layout.
CHECK = """
() => {
  const issues = [];
  if (document.documentElement.scrollWidth > innerWidth) issues.push("page wider than viewport");
  const box = $("replay").getBoundingClientRect();
  const overlaps = (a, b) => a.x < b.right && a.right > b.x && a.y < b.bottom && a.bottom > b.y;
  const clampStep = (item, arm) => Math.min(state.tick, item[arm].v.length - 1);
  for(let i = 0; i < cases.length; i++){
    const item = cases[i];
    $("case").selectedIndex = i;
    $("case").dispatchEvent(new Event("change"));
    if (state.index !== i || state.tick !== 0) issues.push([i,"selection"]);
    if ($("summary").textContent.includes("undefined")) issues.push([i,"outcome"]);
    for (const arm of arms) {
      const key = $(arm + "-jump");
      if (key.disabled !== (item[arm].report === null)) issues.push([i,arm,"report state"]);
      if (!key.disabled) {
        key.click();
        if(state.tick !== item[arm].report) issues.push([i,arm,"report link"]);
      }
    }
    const ticks = [0, state.duration, ...arms.map(a => item[a].report).filter(t => t !== null)];
    for(const t of ticks) {
      $("timeline").value = t;
      $("timeline").dispatchEvent(new Event("input"));
      if (state.tick !== t) issues.push([i,t,"scrub"]);
      for (const arm of arms) {
        const k = clampStep(item, arm);
        const read = (key) => $(arm).querySelector('[data-k="' + key + '"]').textContent;
        if (read("speed") !== item[arm].v[k].toFixed(2) + " m/s") issues.push([i,t,arm,"speed"]);
        if (read("gap") !== item[arm].g[k].toFixed(2) + " m") issues.push([i,t,arm,"gap"]);
        const first = item[arm].report;
        if(first !== null && t >= first) {
          const d = item[arm].v[first] ** 2 / 6, g = item[arm].g[first];
          const label = read("braking");
          if(!label.startsWith(d.toFixed(2) + " m") || !label.endsWith(g.toFixed(2) + " m gap")
             || !label.includes(d > g ? ">" : "≤")) issues.push([i,t,arm,"braking"]);
        }
      }
      const texts = Array.from($("replay").querySelectorAll("text"))
        .map(e => [e.textContent,e.getBoundingClientRect()]).filter(([s,r]) => s && r.width);
      texts.forEach(([s,r], j) => {
        if (r.left < box.left || r.top < box.top || r.right > box.right || r.bottom > box.bottom)
          issues.push([i,t,s,"clipped"]);
        texts.slice(j+1).forEach(([u,q]) => {
          if(overlaps(r,q)) issues.push([i,t,s,u,"text overlap"]);
        });
      });
    }
    $("restart").click();
    if (state.active || state.tick !== 0) issues.push([i,"reset"]);
  }
  return issues;
}
"""


CHECK_MORE = """
() => {
  const issues = [];
  function chart(id) {
    const node = $(id), rect = node.getBoundingClientRect();
    if(document.documentElement.scrollWidth > innerWidth) issues.push([id,"page too wide"]);
    const labels = Array.from(node.querySelectorAll("text"));
    for (let [i, el] of labels.entries()) {
      let r = el.getBoundingClientRect();
      if(r.left < rect.left-1 || r.right>rect.right+1 || r.top < rect.top-1 || r.bottom > rect.bottom+2)
        issues.push([id,"label clipped",el.textContent]);
      for(const other of labels.slice(i+1)) {
        const q = other.getBoundingClientRect();
        if(r.left<q.right && q.left<r.right && r.top<q.bottom && q.top<r.bottom)
          issues.push([id,"overlap",el.textContent,other.textContent]);
      }
    }
  }
  if(activeView()==="speed"){
    let total = 0;
    for(const fog of Object.keys(data.empty)) {
      $("fog").value = fog;
      $("fog").dispatchEvent(new Event("change"));
      chart("curves");
      for (const [street, rows] of Object.entries(data.empty[fog])) {
        $("street").value = street;
        $("street").dispatchEvent(new Event("change"));
        const lines = $("curves").querySelectorAll("polyline");
        if (lines.length!==36) issues.push([fog,"trace count"]);
        for(const [i,arm] of speedArms.entries()){
          const r = rows[arm];
          if (lines[34+i].points.length!==r.v.length) issues.push([r.id,"length"]);
          $("cursor").value = Math.min(r.v.length-1, 65);
          $("cursor").dispatchEvent(new Event("input"));
          const shown = $("readout").children[i].textContent;
          if(!shown.includes(r.id) || !shown.includes(n2(r.v[$("cursor").value]))) issues.push([r.id,"reading"]);
        }
        total++;
      }
    }
    if(total!==90) issues.push(["speed pairs",total]);
  } else {
    let count=0;
    for(let option of $("light").options) {
      $("light").value = option.value;
      $("light").dispatchEvent(new Event("change"));
      chart("ratios");
      count += $("ratios").querySelectorAll("circle").length;
    }
    if(count!==17) issues.push(["ratio count",count]);
  }
  return issues;
}
"""


CHECK_TRAFFIC = """
() => {
  const issues = [];
  const local = n => n.toLocaleString("en-US");
  const displayed = ($node) => $node.innerText.trim();
  const select = (key, opt) => {
    $(key).value = opt;
    $(key).dispatchEvent(new Event("change"));
  };
  if (activeView() !== "traffic") return ["traffic view missing"];
  let checked = 0;
  for (const model of Object.keys(trafficData)) {
    select("traffic-policy", model);
    for (const fog of ["all","LF20","LF40","S10","S20"]) {
      select("traffic-fog", fog);
      const drives = fog === "all" ? 80 : 20;
      const total = drives * 200;
      for (const tab of $("traffic-tabs").querySelectorAll("button")) {
        tab.click();
        const keys = groups[tab.dataset.section];
        if ($("traffic-bars").children.length !== keys.length) issues.push(["row count"]);
        keys.forEach((key,i) => {
          const raw = trafficData[model][key][fog];
          const [safe, risk, other, crash, lateral] = raw;
          const card = $("traffic-bars");
          card.children[i].click();
          const button = card.children[i];
          if(button.getAttribute("aria-pressed") !== "true" ||
              card.querySelectorAll('[aria-pressed="true"]').length !== 1) issues.push(["row selection"]);
          if(document.activeElement !== button) issues.push(["row focus"]);
          const labels = {
             "traffic-stop": (safe+risk)/200+" / "+drives,
             "traffic-crash": crash/200+" / "+drives,
             "traffic-lateral": lateral+" / "+drives,
             "traffic-free": local(safe)+" / "+local(total)
          };
          for (const [name,value] of Object.entries(labels)) {
            if(displayed($(name))!==value) issues.push([name,model,key,fog,value]);
          }
          const pct = (Math.floor(safe*1000/total+.5)/10).toFixed(1)+"%";
          if(displayed(button.querySelector("strong"))!==pct) issues.push(["percentage",model,key,fog,pct]);
          const bars = button.querySelectorAll(".bar span");
          if (bars.length !== 4 || safe+risk+other+crash!==total) issues.push(["segments",model,key,fog]);
          for (const [k,part] of bars.entries()) {
            if(Math.abs(parseFloat(part.style.width)*.01*total-raw[k])>.1) issues.push(["width",model,fog,key,k]);
          }
          if (tab.dataset.section === "advice") {
            const [pairs,before,after] = raw.slice(5);
            const valueRows = [...$("brake-dots").children];
            if ($("brake-pairs").hidden || valueRows.length!==(pairs?2:0))
              issues.push(["braking subset",model,key,fog]);
            if (pairs) for (const [j,item] of valueRows.entries()) {
              const frac = [before,after][j]/(pairs*200);
              if (Math.abs(parseFloat(item.querySelector("i").style.width)-frac*100)>.001 ||
                  displayed(item.querySelector("b")) !== rateText([before,after][j],pairs*200))
                issues.push(["conditional rate",model,key,fog,j]);
            }
          } else if (!$("brake-pairs").hidden) issues.push(["braking panel on other test"]);
          if (tab.dataset.section === "when") {
            const sec = ({"After 1 s":1,"After 2 s":2,"After 3 s":3})[key] || 2;
            const rec = followerData[model][sec][fog];
            if ($("follower-view").hidden || $("rear-data").hidden !== !rec.pairs)
              issues.push(["rear section",model,key,fog]);
            if ($("rear-mode").hidden !== (sec!==2 || !rec.pairs))
              issues.push(["sensing selector",model,key,fog]);
            const motion = rec.difference;
            if ($("paired-speed").hidden !== !motion)
              issues.push(["speed panel",model,key,fog]);
            if (motion) {
              const points=$("difference-line").points;
              const change=motion.v[10*sec];
              const span=parseFloat($("difference-top").textContent);
              if (motion.n!==rec.pairs || points.numberOfItems!==10*sec+1 ||
                  !$("difference-at").textContent.includes(Math.abs(change).toFixed(2)+" m/s at "+sec+" s") ||
                  !$("difference-sign").textContent.includes(motion.higher+" faster · "+motion.lower+" slower"))
                issues.push(["speed at receipt",model,key,fog]);
              for(let step=0;step<points.numberOfItems;step++) {
                const point=points.getItem(step);
                if(Math.abs(point.x-40*step/sec)>.001 || Math.abs((43-point.y)*span/43-motion.v[step])>.0001 ||
                   point.y<0 || point.y>86) issues.push(["paired speed curve",model,key,fog,step]);
              }
            }
            if (rec.pairs) for(const [mode, arms] of Object.entries(rec.counts)) {
              select("rear-mode",mode);
              const cars = rec.pairs*200;
              const plot = $("rear-bars");
              if (plot.children.length!==10) issues.push(["position count",model,key,fog]);
              for (const [pos,col] of Array.from(plot.children).entries()) {
                col.click();
                if (col.getAttribute("aria-pressed")!=="true") issues.push(["position pick",pos]);
                const percents = arms.map(a=>a[pos]*100/cars);
                const heights = Array.from(col.querySelectorAll("i")).map(z=>parseFloat(z.style.height));
                if (heights.length!==2 || heights.some((z,j)=>Math.abs(z-percents[j])>.001))
                  issues.push(["rear rates",model,key,fog,pos,mode]);
                for (const percent of percents)
                  if (!$("rear-diff").textContent.includes(percent.toFixed(2)+"%")) issues.push(["rear label",mode,pos]);
              }
            }
          } else if (!$("follower-view").hidden) issues.push(["rear panel on other test"]);
          if (trafficMode==="advice" && key==="Ten drivers") {
            if ($("queue-view").hidden) issues.push(["queue view hidden"]);
            for(const combine of [false,true]) {
              $("queue-all").checked=combine;
              $("queue-all").dispatchEvent(new Event("change"));
              const q=queueData[combine?"All policies":model][fog];
              if($("queue-main").hidden!==!q.stops)issues.push(["missing stops",model,fog]);
              if (!q.stops) continue;
              const lead=q.lead;
              if(!lead || lead.tick.length!==71 || lead.tick.at(-1)!==40 || lead.tick[0]!==-300){
                issues.push(["offset coverage",model,fog]);continue;
              }
              const verifyLead = i => {
                if (Number($("lead-time").value)!==i || $("lead-curve").querySelectorAll("polyline").length!==2)
                  issues.push(["missing lead plot",model,fog,i]);
                for(const rule of ["ten","standard"]) {
                  const el=$("lead-"+rule);
                  if(el.textContent!==rateText(lead[rule][i],q.n) ||
                     el.parentElement.dataset.count!==local(lead[rule][i]))
                    issues.push(["wrong lead count",model,fog,i,rule]);
                }
              };
              for(const button of $("lead-events").querySelectorAll("button")){
                button.click();
                verifyLead(lead.tick.indexOf(Number(button.dataset.t)));
              }
              const slide = $("lead-time");
              for(const i of [0,1,16,32,55,61,62,63,64,65,70]){
                slide.value = i;
                slide.dispatchEvent(new Event("input"));
                verifyLead(i);
              }
              const zoom = $("alert-focus");
              for (const narrow of [true,false]) {
                if (zoom.checked!==narrow) zoom.click();
                const ele = $("alert-time");
                if (ele.min!==(narrow?"-5":"-12") || ele.max!==(narrow?"5":"90"))
                  issues.push(["time axis",model,fog,narrow]);
                for (const event of $("alert-events").querySelectorAll("button")) {
                  event.click();
                  const t=Number(event.dataset.t);
                  const i=q.timing.tick.filter(tick=>tick<=t).length-1;
                  const value=i<0 ? 0 : q.timing.report_time[i];
                  if(event.getAttribute("aria-pressed")!=="true" || Math.round(Number(ele.value)*20)!==t ||
                    $("alert-report").parentElement.dataset.count!==local(value))
                    issues.push(["report event",model,fog,t,narrow]);
                  const svg=$("alert-curve");
                  for (const series of svg.querySelectorAll("path")) {
                    const x=series.getBBox();
                    if (x.x<46.9 || x.x+x.width>svg.viewBox.baseVal.width-13.9)
                      issues.push(["curve extent",model,fog,t,narrow]);
                  }
                }
              }
              for(const tick of [-240,-100,-14,0,40,1800]){
                const control=$("alert-time");
                control.value=tick/20;
                control.dispatchEvent(new Event("input"));
                for(const [k,id] of [["start","start"],["report_time","report"]]){
                  const j=q.timing.tick.filter(t=>t<=tick).length-1;
                  const value=j<0?0:q.timing[k][j];
                  if($("alert-"+id).textContent!==rateText(value,q.stops*200))
                    issues.push(["report timing",model,fog,tick,k]);
                  if(k==="report_time"){
                    const possible=q.stops*200-value;
                    if($("possible-rate").textContent!==rateText(possible,q.n) ||
                       !$("possible-pairs").textContent.includes(local(possible)+" of "+local(q.n)) ||
                       $("alert-bound").scrollWidth>$("alert-bound").clientWidth+1)
                      issues.push(["upper bound",model,fog,tick,k]);
                  }
                }
                if($("alert-curve").querySelectorAll("path").length!==2 ||
                   !$("alert-reading").textContent.includes(rateText(q.stops*200-q.timing.start.at(-1),q.n)))
                  issues.push(["contact curve",model,fog]);
              }
              $("alert-delays").open=true;
              for(const cell of $("alert-delays").querySelectorAll("td")){
                const bar=getComputedStyle(cell,"::after");
                if(bar.content==="none" || !bar.backgroundImage.includes("linear-gradient") ||
                  parseFloat(bar.height)<4 || bar.getPropertyValue("--rate").trim()!==cell.textContent)
                  issues.push(["response bar",model,fog,cell.id]);
              }
              for(const [id,v] of Object.entries(q.timing.delays)){
                const cell=$(id.replace("_","-"));
                if (cell.textContent!==rateText(v,q.n) || cell.scrollWidth>cell.offsetWidth+1)
                  issues.push(["staggered responses",model,fog,id]);
              }
              if($("alert-delays").scrollWidth>$("alert-delays").offsetWidth+1)
                issues.push(["response table",model,fog]);
              for(const th of $("alert-delays").querySelectorAll("th")){
                if(th.scrollWidth>th.offsetWidth+1) issues.push(["response header",model,fog,th.textContent]);
              }
              $("alert-delays").open=false;
              for (const option of $("reach-options").querySelectorAll("button")) {
                option.click();
                const v=q.coverage[option.dataset.k];
                if (option.getAttribute("aria-pressed")!=="true" ||
                    $("reach-front").textContent!==rateText(v.near,q.n) ||
                    $("reach-platoon").textContent!==rateText(v.positions[0],q.n))
                  issues.push(["reach outcomes",model,fog,option.dataset.k]);
                const positions=$("reach-plot").children;
                if(positions.length!==10)issues.push(["reach count",model,fog]);
                for(let i=0;i<10;i++) {
                  const slot=positions[i];
                  slot.click();
                  if(!slot.matches('[aria-pressed="true"]') ||
                     slot.classList.contains("receives")!==(i<Number(option.dataset.k)) ||
                     !$("reach-value").textContent.includes(local(v.positions[i+1])+" of "+local(200*q.stops)))
                    issues.push(["reach position",model,fog,option.dataset.k,i]);
                }
              }
              $("reach-options").querySelector('[data-k="5"]').click();
              for (const t of [0,11,30,60,120]) {
                $("queue-time").value=t;
                $("queue-time").dispatchEvent(new Event("input"));
                const bars=$("queue-plot").children;
                if(bars.length!==10)issues.push(["queue positions",model,fog]);
                for (const mode of ["fixed","ten"]) {
                  const k=q.stops*200-q[mode][t].reduce((a,b)=>a+b,0);
                  if($("queue-"+mode).textContent!==rateText(k,q.n))
                    issues.push(["contact-free stops",mode,fog,t]);
                }
                for(const i of [0,1,9]) {
                  bars[i].click();
                  if(!bars[i].matches('[aria-pressed="true"]') ||
                      !$("queue-value").textContent.includes(local(q.fixed[t][i])) ||
                      !$("queue-value").textContent.includes(local(q.ten[t][i])))
                    issues.push(["wrong queue contact",model,i,t]);
                }
              }
            }
          } else if (trafficMode!=="advice" && !$("queue-view").hidden)
            issues.push(["queue on wrong tab"]);
          if (document.documentElement.scrollWidth > innerWidth+1) issues.push(["page overflow",model,key,fog]);
          checked++;
        });
      }
    }
  }
  if(checked !== Object.keys(trafficData).length*5*17) issues.push(["checks",checked]);
  return issues;
}
"""


CHECK_ADVICE = r"""
() => {
 const issues=[];
 const selected=(id,key)=>{const s=$(id);s.value=key;s.dispatchEvent(new Event("change"))};
 if (activeView()!=="advice") return ["missing advice"];
 for(const [source,policies] of Object.entries(adviceData)) {
  selected("advice-dataset",source);
  for(const [policy,all] of Object.entries(policies)){
   selected("advice-policy",policy);
   for(const v of ["all","10","20","40"]) {
    $("advice-visibility").querySelector('[data-v="'+v+'"]').click();
    const item=all[v];
    for(const event of ["contact","conflict"]) {
     $("advice-outcome").querySelector('[data-event="'+event+'"]').click();
     const elements=[...$("advice-rows").children];
     if(elements.length!==4) issues.push(["amount"]);
     for(const [i,key] of ["reference","single","fixed","platoon"].entries()){
      const pair=elements[i].querySelectorAll("b"), z=item.rules[key];
      const text=(Math.round(1000*z[event]/(item.cases*200))/10).toFixed(1)+"%";
      if(pair[0].textContent!==z.desired.toFixed(2)+" m/s" || pair[1].textContent!==text)
        issues.push(["wrong value",source,policy,v,event,key]);
     }
     for(const [i,vis] of ["10","20","40"].entries()){
       const block=$("advice-deltas").children[i];
       const row=all[vis];
       const n=row.rules.platoon[event]-row.rules.fixed[event];
       const sign=n>0?"+":n<0?"−":"";
       const val=(Math.round(Math.abs(n)*5/row.cases)/10).toFixed(1);
       if(block.querySelector("strong").textContent!==sign+val)
        issues.push(["wrong points",source,policy,v,event,vis]);
     }
     if(document.body.scrollWidth>innerWidth+1) issues.push(["page overflow"]);
     for (const el of document.querySelectorAll("#advice-view button,#advice-rows b,#advice-view .board"))
        if(el.scrollWidth>el.clientWidth+1) issues.push(["overflow",el.textContent]);
    }
   }
  }
 }
 $("advice-deltas").children[0].click();
 if(!$("advice-visibility").querySelector('[data-v="10"][aria-pressed="true"]'))issues.push(["shortcut"]);
 return issues;
}
"""


CHECK_LIMITS = r"""
() => {
 const misses=[];
 if(activeView()!=="limits")return ["wrong panel"];
 const select=(s,v)=>{s.value=v;s.dispatchEvent(new Event("change"))};
 const pct=(n,m)=>(100*n/m+1e-10).toFixed(1)+"%";
 for(const [policy,groups] of Object.entries(limitsData)){
   select($("limits-policy"),policy);
   for(const [fog,t] of Object.entries(groups)){
     select($("limits-fog"),fog);
     const totals=Array.from($("limits-totals").querySelectorAll("b"),b=>Number(b.textContent.replaceAll(",","")));
     if(totals.join(",")!==[t.approaches,t.stops,t.pairs,t.replays].join(","))misses.push([policy,fog,"counts"]);
     for(const k of ["start","wait","constant","update","preset"]){
       const row=$("limits-rows").querySelector('[data-rule="'+k+'"]'), q=t[k];
       if(!row){misses.push([policy,fog,k]);continue}
       const values=[...row.querySelectorAll("b")].map(el=>el.textContent);
       const counts=[...row.querySelectorAll(".limits-measure span")].map(s=>Number(s.textContent.replaceAll(",","")));
       const labels=[pct(q.successes,t.pairs),t.replays?pct(q.contacts,t.replays):"No replays",t.replays?q.meters.toFixed(2)+" m":"No replays"];
       if(values.join("/")!==labels.join("/")||counts[0]!==q.successes||counts[1]!== (t.replays?q.contacts:undefined))misses.push([policy,fog,k,values,counts]);
       const widths=[...row.querySelectorAll("i>i")].map(x=>parseFloat(x.style.width));
       const expected=t.replays?[100*q.successes/t.pairs,100*q.contacts/t.replays,q.meters]:[0];
       if(widths.length!==expected.length||widths.some((x,i)=>x>100||x<0||Math.abs(expected[i]-x)>.001))misses.push([policy,fog,k,widths]);
     }
     if(document.body.scrollWidth>innerWidth+1)misses.push(["page overflow",innerWidth]);
     for(const el of document.querySelectorAll("#limits-view article,#limits-view .limits-measure,#limits-view .board,#limits-view #limits-summary")){
       if(el.scrollWidth>el.clientWidth+1)misses.push(["overflow",policy,fog,el.className]);
     }
   }
 }
 select($("limits-policy"),"All policies");
 select($("limits-fog"),"all");
 return misses;
}
"""


def check_overview(page):
    from visuals.overview_panel import panel as landing

    page.wait_for_selector('nav a[aria-current][href="#overview"]')
    assert page.locator("#ten-followers use").count() == 10
    assert page.locator("#overview-drives").inner_text() == "16,784"
    data = json.loads(page.locator("#overview-records").text_content())
    assert data == landing()
    for width in (1200, 768, 390, 320):
        page.set_viewport_size({"width": width, "height": 900})
        for group, policies in data["cases"].items():
            page.select_option("#outcome-group", group)
            for name, stats in policies.items():
                page.select_option("#outcome-policy", name)
                for mode in ("capture", "standard", "image", "early"):
                    button = page.locator(f'#outcome-actions button[data-mode="{mode}"]')
                    button.evaluate("(el) => el.click()")
                    assert button.get_attribute("aria-pressed") == "true"
                    cards, fits = page.evaluate("""() => [
                      Array.from(document.querySelectorAll(".outcome-card"), el => el.innerText),
                      document.documentElement.scrollWidth <= innerWidth &&
                      [...document.querySelectorAll(".outcome-card")].every(el => el.scrollWidth <= el.clientWidth)
                    ]""")
                    assert fits, (group, name, width, mode)
                    for text, field, denominator in zip(cards, ("contact", "safe"), ("replays", "pairs")):
                        n = stats[denominator]
                        if not n:
                            assert "undefined" in text and "%" not in text
                            continue
                        assert f"{n:,}" in text
                        for choice in ("report", mode):
                            events = stats[choice][field]
                            assert f"{events:,}" in text
                            assert f"{100 * events / n:.1f}%" in text, (group, name, mode, text)
    page.select_option("#outcome-policy", "All four policies")
    page.select_option("#outcome-group", "main")
    page.set_viewport_size({"width": 1200, "height": 900})
    print("Overview: 2 fog sets x 5 policy views x 4 interventions x 4 widths")


def check(url):
    expected = samples()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page()
        problems = []
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.on("requestfailed", lambda r: problems.append(r.url))
        page.goto(url)
        check_overview(page)
        page.goto(url + "#lead")
        page.wait_for_selector("#lead-panel", state="visible")
        assert page.locator("#lead-ten").text_content() == "52.5%"
        for tick, value, standard in [
            (-300, "57.3%", "48.7%"),
            (-120, "55.9%", "47.9%"),
            (-60, "52.5%", "45.8%"),
            (0, "48.8%", "42.6%"),
            (14, "47.6%", "41.8%"),
        ]:
            page.locator(f'#lead-events button[data-t="{tick}"]').click()
            assert page.locator("#lead-ten").text_content() == value
            assert page.locator("#lead-standard").text_content() == standard
        page.goto(url + "#timing")
        page.wait_for_selector("#alert-panel", state="visible")
        assert page.locator("#alert-time").input_value() == "0"
        assert page.locator("#alert-report").text_content() == "13.2%"
        assert page.locator("#possible-rate").text_content() == "50.2%"
        assert "32,118 of 64,000" in page.locator("#possible-pairs").text_content()
        assert page.locator("#alert-legend span").first.get_attribute("data-count") == "4,882"
        page.locator("#alert-focus").check()
        page.locator("#alert-events button").first.click()
        assert page.locator("#alert-legend span").first.get_attribute("data-count") == "4,364"
        assert page.locator("#possible-rate").text_content() == "51.0%"
        assert "32,636 of 64,000" in page.locator("#possible-pairs").text_content()
        page.locator("#alert-focus").uncheck()
        page.goto(url + "#0732")
        page.wait_for_selector("#case", state="visible")
        assert page.locator("#case option").count() == len(expected)
        assert page.evaluate("cases") == expected
        assert page.evaluate("trafficData") == panel()
        assert page.evaluate("queueData") == queue_sample()
        assert page.evaluate("followerData") == json.loads(json.dumps(positions()))
        assert page.evaluate("adviceData") == json.loads(json.dumps(advice()))
        assert page.evaluate("limitsData") == json.loads(json.dumps(calibrated()))
        assert page.evaluate("data") == json.loads(json.dumps(comparisons()))
        for width in (1200, 768, 390, 320):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_function(
                '() => $("replay").viewBox.baseVal.width === (innerWidth>740?1200:760)'
            )
            issues = page.evaluate(CHECK)
            if issues:
                raise AssertionError((width, len(issues), issues[:4]))
            print(f"{width}px · checked {len(expected)} pairs")
        page.locator("#play").click()
        page.wait_for_function("() => state.tick > 0")
        page.locator("#play").click()
        assert page.evaluate("!state.active && state.tick > 0")
        for view in ["traffic", "advice", "limits", "speed", "calibration"]:
            page.locator(f'nav a[href="#{view}"]').click()
            page.wait_for_selector(f'nav a[aria-current][href="#{view}"]')
            for width in (1200, 768, 390, 320):
                page.set_viewport_size({"width": width, "height": 900})
                issues = page.evaluate(
                    {"traffic": CHECK_TRAFFIC, "advice": CHECK_ADVICE, "limits": CHECK_LIMITS}.get(
                        view, CHECK_MORE
                    )
                )
                if issues:
                    raise AssertionError((view, width, len(issues), issues[:4]))
            print(f"{view} · all conditions checked at four widths")
        browser.close()
        if problems:
            raise RuntimeError(problems)
    print("Replay matches the released traces.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DOC.as_uri())
    check(parser.parse_args().url)

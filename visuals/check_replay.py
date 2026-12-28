"""Check the offline page against the released traces in Chromium."""

import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright
from replay import samples, comparisons
import json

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


def check(url):
    expected = samples()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        problems = []
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.on("requestfailed", lambda r: problems.append(r.url))
        page.goto(url + "#0732")
        assert page.locator("#case option").count() == len(expected)
        assert page.evaluate("cases") == expected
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
        for view in ["speed", "calibration"]:
            page.locator(f'nav a[href="#{view}"]').click()
            page.wait_for_selector(f'nav a[aria-current][href="#{view}"]')
            for width in (1200, 768, 390, 320):
                page.set_viewport_size({"width": width, "height": 900})
                issues = page.evaluate(CHECK_MORE)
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

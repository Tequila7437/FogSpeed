(() => {
  const study = JSON.parse($("overview-records").textContent);
  const group = $("outcome-group");
  const policy = $("outcome-policy");
  const buttons = [...$("outcome-actions").querySelectorAll("button")];
  const count = value => value.toLocaleString("en-US");
  const methods = {
    early: "At fog entry, ten drivers adopt a common speed that accounts for differences in sight distance and reaction time.",
    capture: "Drivers adopt the same speed when the camera takes the first image that leads to a detection, 0.7 s before the report.",
    standard: "At fog entry, drivers use a standard stopping rule with a 2.5 s reaction time and braking at 3.4 m/s².",
    image: "Drivers use visibility estimated from the first image. If the estimate is missing, they adopt 3.65 m/s."
  };
  const names = {early: "Fog entry", capture: "Image capture", standard: "Standard rule", image: "Camera estimate"};
  let active = "early";

  function row(label, n, total) {
    const pct = 100 * n / total;
    return '<div class="outcome-row"><div class="outcome-value">' + label +
      '<b><span>' + count(n) + '</span> ' + pct.toFixed(1) + '%</b></div>' +
      '<div class="outcome-bar" aria-hidden="true"><i style="width:' + pct + '%"></i></div></div>';
  }

  function card(data, title, field, total, unit) {
    const content = total ? '<p>Out of ' + count(total) + ' ' + unit + '</p>' +
      row("First report", data.report[field], total) + row(names[active], data[active][field], total) :
      '<p>No qualifying stops. The contact rate is undefined because there are no platoons to replay.</p>';
    return '<div class="outcome-card"><h3>' + title + '</h3>' + content + '</div>';
  }

  function render() {
    const data = study.cases[group.value][policy.value];
    buttons.forEach(btn => btn.setAttribute("aria-pressed", String(btn.dataset.mode === active)));
    $("outcome-scope").textContent = "The automated vehicle stopped safely in " + count(data.replays / study.platoons) +
      " of " + count(data.pairs / study.platoons) + " approaches. Compare each strategy with waiting for the first detection report, 0.7 s after image capture.";
    $("outcome-method").textContent = methods[active];
    $("outcome-cards").innerHTML =
      card(data, "Replays with contact", "contact", data.replays, "replays after qualifying stops") +
      card(data, "Safe platoon stops", "safe", data.pairs, "approach and platoon pairs");
    $("outcome-note").textContent = data.replays ?
      "In the first 8 s, drivers averaged " + data.report.meters.toFixed(1) +
      " m when waiting for the report and " + data[active].meters.toFixed(1) + " m with the selected strategy." :
      "All approach and platoon pairs count as failures when the automated vehicle never makes a qualifying stop.";
  }

  for (let i = 0; i < 10; i++) {
    const car = document.createElementNS("http://www.w3.org/2000/svg", "use");
    car.setAttribute("href", "#car");
    car.setAttribute("transform", "translate(" + (47 + 39 * i) + " 71) scale(.38)");
    $("ten-followers").appendChild(car);
  }
  $("overview-drives").textContent = count(study.drives);
  for (const name of Object.keys(study.cases.main)) policy.add(new Option(name, name));
  group.addEventListener("change", render);
  policy.addEventListener("change", render);
  for (const btn of buttons) btn.addEventListener("click", () => {
    active = btn.dataset.mode;
    render();
  });
  render();
})();

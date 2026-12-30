"""Pair the same qualifying stops and driver populations for the landing page."""

from fogspeed import camera_advice, inventory, timing_curve
from visuals.traffic_panel import NAMES


def count(safe, meters, replays):
    if not 0 <= safe <= replays:
        raise ValueError("Inconsistent number of safe platoon stops")
    return {"safe": safe, "contact": replays - safe, "meters": meters if replays else None}


def panel():
    rows = timing_curve.a.read()
    curves = timing_curve.report(rows)
    camera = camera_advice.report(camera_advice.read())
    case = {}
    for group in ("main", "calibrated"):
        case[group] = {}
        for policy, label in [("all", "All four policies"), *NAMES.items()]:
            name = group if policy == "all" else f"{group}_{policy}"
            data, image = curves[name], camera[name]
            pairs, replays = data["pairs"], data["replays"]
            if (pairs, replays) != (image["pairs"], image["replays"]):
                raise ValueError(f"Different samples for {name}")
            if data["at_start"][0] * timing_curve.N != replays:
                raise ValueError("The timing window omits a qualifying approach")
            item = {"pairs": pairs, "replays": replays}
            for key, rule, tick in (
                ("report", "ten", timing_curve.INDEX[14]),
                ("capture", "ten", timing_curve.INDEX[0]),
                ("early", "ten", 0),
                ("standard", "standard", 0),
            ):
                arm = data[rule]
                distance = arm["distance"][tick] if replays else None
                item[key] = count(arm["success"][tick], distance, replays)
                if item[key]["contact"] != arm["contact"][tick]:
                    raise ValueError(f"Contact counts differ for {key}")
            estimate = image["linear"]
            item["image"] = count(estimate["success"], estimate.get("meters"), replays)
            if item["image"]["contact"] != estimate["contact"]:
                raise ValueError("Missing image estimates must stay in the sample")
            case[group][label] = item
        total = case[group]["All four policies"]
        for arm in ("report", "capture", "early", "standard", "image"):
            if total[arm]["safe"] != sum(case[group][p][arm]["safe"] for p in NAMES.values()):
                raise ValueError(f"Wrong pooled count for {group}/{arm}")
    return {"cases": case, "drives": inventory.counts()["all_drives"], "platoons": timing_curve.N}

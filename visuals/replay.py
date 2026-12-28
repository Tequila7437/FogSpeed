"""Build the offline replay and optionally capture a GIF with Chromium."""

import argparse
import io
import json
import shutil
import subprocess
import sys
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from fogspeed.control import target_speed, safe_speed
from fogspeed.metrics import calibration, events
from fogspeed.records import runs, chamber

ART = ROOT / "assets"
PAGE = ROOT / "docs" / "index.html"


def samples():
    pairs = {}
    for r in runs():
        if r.suite != "held" or r.kind != "st" or r.arm not in ("observer", "layer"):
            continue
        item = pairs.setdefault(
            r.pair,
            {
                "street": r.street,
                "seed": r.seed,
                "visibility": r.visibility,
                "target": target_speed(r.visibility),
                "weather": "Calibrated fog" if r.fog.startswith("L") else "Conventional fog",
            },
        )
        if r.arm in item:
            raise ValueError("Duplicate paired run")
        item[r.arm] = {
            "id": r.id,
            "outcome": r.outcome,
            "report": r.first_report,
            "v": [round(x, 7) for x in chain(r.speed, r.end[:1])],
            "g": [round(x, 7) for x in chain(r.gap, r.end[1:])],
        }
    if len(pairs) != 80 or any(not {"layer", "observer"} <= p.keys() for p in pairs.values()):
        raise ValueError("Expected 80 complete pairs")
    example = pairs.pop(("scene-0051", "st", "LF20", "J"))
    return [example] + [pairs[k] for k in sorted(pairs)]


def comparisons():
    pairs = {}
    for r in runs():
        if r.suite != "held" or not r.empty or r.arm not in {"original", "layer"}:
            continue
        name = f"{r.street} · seed {r.seed}"
        item = pairs.setdefault(r.fog, {}).setdefault(name, {})
        if r.arm in item:
            raise ValueError("Repeated empty-street run")
        item[r.arm] = dict(
            id=r.id, result=events(r), outcome=r.outcome, v=[round(v, 6) for v in r.speed]
        )
    if len(pairs) != 5 or any(len(p) != 18 for p in pairs.values()):
        raise ValueError("Expected 90 paired empty-street tests")
    for p in pairs.values():
        if not all(set(r) == {"original", "layer"} for r in p.values()):
            raise ValueError("Missing comparison")
    rows = list(chamber())
    return {
        "empty": pairs,
        "limits": {fog: safe_speed(int(fog.lstrip("LSF"))) for fog in pairs},
        "chamber": rows,
        "summary": {k: calibration(rows, k) for k in ("conventional", "calibrated")},
    }


def build():
    PAGE.parent.mkdir(exist_ok=True)
    template = (HERE / "panel.svg").read_text(encoding="utf8")
    lanes = ""
    for side, label, offset, color in (
        ("observer", "Policy + observer", 114, "#ffb678"),
        ("layer", "Safety layer", 388, "#51e5c6"),
    ):
        lanes += (
            template.replace("SIDE", side)
            .replace("ARM", label)
            .replace("OFFSET", str(offset))
            .replace("COLOR", color)
        )
    code = (HERE / "track.svg").read_text(encoding="utf8").replace("<!--PANELS-->", lanes)
    js = (HERE / "replay.js").read_text(encoding="utf8")
    body = (HERE / "page.html").read_text(encoding="utf8")
    for key, file in [
        ("/*LABCSS*/", "explore.css"),
        ("<!--LAB-->", "explore.html"),
        ("/*LABJS*/", "explore.js"),
    ]:
        body = body.replace(key, (HERE / file).read_text(encoding="utf8"))
    body = body.replace("<!--DATA-->", json.dumps(comparisons(), separators=(",", ":"), allow_nan=False))
    data = json.dumps(samples(), separators=(",", ":"), allow_nan=False)
    body = body.replace("<!--REPLAY-->", code).replace("/*SCRIPT*/", js).replace("<!--RECORDS-->", data)
    PAGE.write_text(body, encoding="utf8")


def capture():
    from PIL import Image
    from playwright.sync_api import sync_playwright

    ART.mkdir(exist_ok=True)
    frames, durations = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 648})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(PAGE.as_uri())
        page.add_style_tag(
            content="main{max-width:none;padding:0} nav,header,.toolbar,.actions,"
            "details,p,a{display:none}body{background:white} #replay{width:1200px}"
        )
        end = page.evaluate("state.duration")
        assert page.locator("#case option").count() == 80
        for tick in range(end + 1):
            page.evaluate("t => draw(t)", tick)
            image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            frames.append(image)
            durations.append(650 if tick in (0, 56, 84) else 2000 if tick == end else 70)
        browser.close()
        if errors:
            raise RuntimeError(errors)
    # Keep one colour palette across frames, so gradients stay stable.
    palette_source = Image.new("RGB", (1200, 648 * 5))
    for i, tick in enumerate((0, 56, 73, 84, end)):
        palette_source.paste(frames[tick], (0, 648 * i))
    optimize = bool(shutil.which("gifsicle"))
    palette = palette_source.quantize(colors=256 if optimize else 255)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    images[0].save(
        ART / "replay.gif",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=not optimize,
    )
    if optimize:
        subprocess.run(["gifsicle", "-O3", "--batch", str(ART / "replay.gif")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gif", action="store_true")
    opts = parser.parse_args()
    build()
    if opts.gif:
        capture()

import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from wP_p17_check import Q0, Q2

STF = Path(str(_ROOT / "data/SeeingThroughFog/extracted"))
SPL = ROOT / "outputs/stf_splits"
OUTI = ROOT / "data/stf_rgb"
KNEES = np.array([[0, 0], [1023, 1023], [2559, 4095], [3455, 32767], [3967, 65535]], np.float64)
VEH = ("PassengerCar", "LargeVehicle", "RidableVehicle")
SPLITS = ("dense_fog_day", "dense_fog_night", "light_fog_day", "light_fog_night")
CLEAR = ("val_clear_day", "val_clear_night")
N_CLEAR = 300


def to_rgb(name):
    import cv2
    from PIL import Image

    out = OUTI / f"{name}.jpg"
    if out.exists():
        return name
    raw = np.asarray(Image.open(STF / "cam_stereo_left" / f"{name}.tiff"), np.float64)
    lin = np.interp(raw, KNEES[:, 0], KNEES[:, 1]).astype(np.uint16)
    rgb = cv2.cvtColor(lin, cv2.COLOR_BayerRG2RGB).astype(np.float64)
    m = np.median(rgb.reshape(-1, 3), axis=0)
    rgb = rgb * (m.mean() / np.maximum(m, 1e-06))
    s = np.percentile(rgb, 99.0)
    img = np.clip(rgb / s, 0, 1) ** (1 / 2.2)
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(out, quality=95)
    return name


def labels(name):
    p = STF / "gt_labels/cam_left_labels_TMP" / f"{name}.txt"
    inl = []
    near = False
    if not p.exists():
        return None
    for line in open(p):
        f = line.split()
        if len(f) < 14 or f[0] not in VEH:
            continue
        x, z = (float(f[11]), float(f[13]))
        if abs(x) <= 5.0 and 0.0 < z <= 150.0:
            near = True
        if abs(x) <= 1.8 and 3.0 < z <= 150.0:
            inl.append(z)
    return {"D": min(inl) if inl else None, "empty": not near}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    have = {q.stem for q in (STF / "cam_stereo_left").glob("*.tiff")}
    sel = []
    for sp in SPLITS:
        sel += [
            (sp, n)
            for n in (l.strip().replace(",", "_") for l in open(SPL / f"{sp}.txt") if l.strip())
            if n in have
        ]
    for sp in CLEAR:
        ns = sorted(
            (
                n
                for n in (l.strip().replace(",", "_") for l in open(SPL / f"{sp}.txt") if l.strip())
                if n in have
            )
        )
        step = max(1, len(ns) // N_CLEAR)
        sel += [(sp, n) for n in ns[::step][:N_CLEAR]]
    OUTI.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        done = pool.map(to_rgb, [n for _, n in sel], chunksize=8)
    assert len(done) == len(sel)
    items = []
    skip = 0
    for sp, n in sel:
        L = labels(n)
        if L is None or (L["D"] is None and (not L["empty"])):
            skip += 1
            continue
        items.append(
            {
                "img": str((OUTI / f"{n}.jpg").relative_to(ROOT)),
                "cond": sp,
                "tag": n,
                "rec": n.rsplit("_", 1)[0],
                "D": L["D"],
                "empty": L["empty"],
                "day": sp.endswith("_day"),
                "qs": ["Q0", "Q2"],
            }
        )
    assert len({i["tag"] for i in items}) == len(items)
    plan = {"questions": {"Q0": Q0, "Q2": Q2}, "items": items, "greedy_tokens": 0}
    out = ROOT / "outputs/p22_prep/plans/stf_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False))
    print(
        f"{len(sel)} frames, {len(items)} eligible, {skip} excluded for ambiguous lane occupancy | plan MD5 {hashlib.md5(out.read_bytes()).hexdigest()[:16]}"
    )
    for sp in SPLITS + CLEAR:
        g = [i for i in items if i["cond"] == sp]
        d = [i["D"] for i in g if i["D"] is not None]
        print(
            f"  {sp} | {len(g)} frames, {len(d)} with a car in the lane (median distance {(np.median(d) if d else float('nan')):.1f} m, {sum((x > 40 for x in d))} beyond 40 m), {sum((i['empty'] for i in g))} empty, {len({i['rec'] for i in g})} recordings"
        )


if __name__ == "__main__":
    main()

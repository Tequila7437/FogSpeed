import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from wR_transmission import PAIRS, DATAROOT, build_index, lidar_depth

PAIRS = Path(os.environ.get("WR_PAIRS", str(PAIRS)))
MASKS = PAIRS / "_seg" / "masks"
SKY_ID = 10
AIRLIGHT = np.array([0.81, 0.8, 0.83])
D_MIN, D_MAX = (2.0, 400.0)
QC = {"n": 0, "fallback": 0}


def load_depth_model():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    name = "depth-anything/Depth-Anything-V2-Small-hf"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForDepthEstimation.from_pretrained(name).to("cuda").eval()
    return (proc, model)


@torch.no_grad()
def relative_disparity(proc, model, img):
    x = proc(images=img, return_tensors="pt").to("cuda")
    out = model(**x).predicted_depth
    out = torch.nn.functional.interpolate(
        out[:, None], size=(img.height, img.width), mode="bicubic", align_corners=False
    )
    return out[0, 0].float().cpu().numpy()


def to_metric(disp, uv, dep, sky):
    d_obs = disp[uv[1], uv[0]]
    inv = 1.0 / np.clip(dep, D_MIN, D_MAX)
    A = np.stack([d_obs, np.ones_like(d_obs)], 1)
    coef, *_ = np.linalg.lstsq(A, inv, rcond=None)
    res = A @ coef - inv
    keep = np.abs(res) < 3 * np.median(np.abs(res - np.median(res))) + 1e-09
    if keep.sum() > 50:
        coef, *_ = np.linalg.lstsq(A[keep], inv[keep], rcond=None)
    if coef[0] <= 0:
        low = uv[1] > disp.shape[0] // 2
        if low.sum() > 50:
            coef, *_ = np.linalg.lstsq(A[low], inv[low], rcond=None)
        if coef[0] <= 0:
            coef = np.array([float(np.sum(d_obs * inv) / max(np.sum(d_obs * d_obs), 1e-09)), 0.0])
        QC["fallback"] += 1
    QC["n"] += 1
    inv_map = coef[0] * disp + coef[1]
    d = 1.0 / np.clip(inv_map, 1.0 / D_MAX, 1.0 / D_MIN)
    d[sky] = D_MAX
    pred = 1.0 / np.clip(coef[0] * d_obs + coef[1], 1.0 / D_MAX, 1.0 / D_MIN)
    rel = float(np.median(np.abs(pred - dep) / dep))
    return (d, rel)


def main():
    vis_list = [float(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "50,100,200").split(",")]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 360
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-trainval", dataroot=DATAROOT, verbose=False)
    idx = build_index(nusc)
    meta = json.loads((PAIRS / "metadata.json").read_text())
    proc, model = load_depth_model()
    save_depth = os.environ.get("WR_SAVE_DEPTH", "") == "1"
    if os.environ.get("WR_DEPTH_ONLY") == "1":
        save_depth = True
        vis_list = []
    if save_depth:
        (PAIRS / "depth_m").mkdir(exist_ok=True)
    outs = {}
    for v in vis_list:
        for tag in (f"synth_fog_v{int(v)}", f"synth_veil_v{int(v)}"):
            (PAIRS / tag).mkdir(exist_ok=True)
            outs[tag] = 0
    names = [k for k in sorted(meta) if not k.startswith("__")][:limit]
    rels, tbars, done = ([], {int(v): [] for v in vis_list}, 0)
    for n in names:
        mp = MASKS / n
        b = os.path.basename(meta[n]["src"])
        if not mp.exists() or b not in idx:
            continue
        if (
            save_depth
            and os.environ.get("WR_ONLY_MISSING") == "1"
            and (PAIRS / "depth_m" / n.replace(".jpg", ".png")).exists()
        ):
            continue
        uv, dep = lidar_depth(nusc, idx[b])
        if len(dep) < int(os.environ.get("WR_MIN_PTS", "500")):
            continue
        img = Image.open(PAIRS / "clear" / n).convert("RGB")
        J = np.asarray(img, dtype=np.float64) / 255
        sky = np.asarray(Image.open(mp).convert("L").resize(img.size, Image.NEAREST)) == SKY_ID
        d, rel = to_metric(relative_disparity(proc, model, img), uv, dep, sky)
        rels.append(rel)
        if save_depth:
            dm = np.clip(d * 100.0, 0, 65535).astype(np.uint16)
            Image.fromarray(dm).save(PAIRS / "depth_m" / n.replace(".jpg", ".png"))
        for v in vis_list:
            beta = 3.912 / v
            t = np.exp(-beta * d)[:, :, None]
            fog = np.clip(J * t + AIRLIGHT * (1 - t), 0, 1)
            Image.fromarray((fog * 255).astype(np.uint8)).save(PAIRS / f"synth_fog_v{int(v)}" / n)
            tb = float(t.mean())
            tbars[int(v)].append(tb)
            veil = np.clip(J * tb + AIRLIGHT * (1 - tb), 0, 1)
            Image.fromarray((veil * 255).astype(np.uint8)).save(PAIRS / f"synth_veil_v{int(v)}" / n)
        done += 1
        if done % 60 == 0:
            print(f"  Processed {done} frames, median relative depth residual {np.median(rels):.3f}", flush=True)
    if not done:
        print("No eligible frames. Check camera inputs, sky masks and LiDAR coverage.")
        return
    print(
        f"Frames {done}, median relative depth error {np.median(rels):.3f}, "
        f"fallback fits {QC['fallback']}/{QC['n']}"
    )
    for v in vis_list:
        print(
            f"  Visibility {int(v):>3} m, mean transmittance {np.mean(tbars[int(v)]):.3f} (also used for the constant-transmittance control)"
        )


if __name__ == "__main__":
    main()

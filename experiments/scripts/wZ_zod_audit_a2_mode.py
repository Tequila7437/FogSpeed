import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "patches"))
sys.path.insert(0, str(ROOT / "scripts"))
from wZ_zod_common import HIST_N, FUT_N

SEEDS = [42, 43, 44, 45, 46, 47]
CAM_ID = 1
WX = re.compile(
    "\\b(rain(y|ing|fall)?|wet|fog(gy)?|mist(y)?|visibility|visible|slippery|weather|snow(y)?)\\b", re.I
)


def traj_metrics(traj_xy, gt_xy):
    n = min(len(traj_xy), len(gt_xy))
    t, g = (traj_xy[:n], gt_xy[:n])
    ade = float(np.linalg.norm(t - g, axis=1).mean())
    arc = float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum())
    gt_arc = float(np.linalg.norm(np.diff(gt_xy, axis=0), axis=1).sum())
    return (ade, arc, gt_arc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", required=True)
    ap.add_argument("--mode", choices=["single1", "single4"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--cond", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frames-dir", default="frames")
    a = ap.parse_args()
    from PIL import Image
    from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
    from alpamayo2_super import helper

    court = Path(a.court)
    cj = json.load(open(court / "court.json"))
    ego = json.load(open(court / "ego_cache.json"))
    ego_by = {e["clip_id"]: e for e in ego["ego"]}
    ids = [f for f, m in cj["frames"].items() if a.cond == "all" or m["cond"] == a.cond]
    if a.frames:
        keep = set(Path(a.frames).read_text().split())
        ids = [f for f in ids if f in keep]
    ids = sorted(ids)[: a.limit or None]
    out = court / f"audit_a2_{a.tag}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["frame"] for l in out.read_text().splitlines() if l.strip()}
    ids = [f for f in ids if f not in done]
    print(
        f"Suite {court.name}, 34B, protocol {a.mode}, condition directory {a.frames_dir}, {len(ids)} frames pending ({len(done)} complete)",
        flush=True,
    )
    ckpt = os.environ.get("A2_CKPT", "nvidia/Alpamayo2-Super")
    model = Alpamayo2Super.from_pretrained(ckpt, dtype=torch.bfloat16).to("cuda").eval()
    tok = model.tokenizer
    nfr = 1 if a.mode == "single1" else 4
    t_start = time.time()
    for k, fid in enumerate(ids):
        e = ego_by[fid]
        t0 = int(e["t0_us"])
        ip = court / a.frames_dir / f"{fid}.jpg"
        if not ip.exists():
            print(f"Skipping missing image {ip}", flush=True)
            continue
        img = torch.from_numpy(np.asarray(Image.open(ip).convert("RGB")).copy()).permute(2, 0, 1)
        img_t = t0 + (np.arange(-(nfr - 1), 1) * 100000).astype(np.int64)
        abs_ts = np.stack([img_t // 1000])
        data = {
            "image_frames": img[None, None].repeat(1, nfr, 1, 1, 1),
            "camera_indices": torch.tensor([CAM_ID]),
            "camera_names": ["front_wide"],
            "absolute_timestamps": torch.from_numpy(abs_ts.astype(np.int64)),
            "relative_timestamps": torch.from_numpy(
                ((abs_ts - abs_ts.min()) * 1e-06).astype(np.float32)
            ),
            "ego_t0": torch.tensor([t0]),
            "ego_history_xyz": torch.tensor(e["ego_history_xyz"], dtype=torch.float32)[None, None],
            "ego_history_rot": torch.tensor(e["ego_history_rot"], dtype=torch.float32)[None, None],
            "ego_future_xyz": torch.tensor(e["ego_future_xyz"], dtype=torch.float32)[None, None],
            "ego_future_rot": torch.tensor(e["ego_future_rot"], dtype=torch.float32)[None, None],
        }
        gt_xy = np.asarray(e["ego_future_xyz"], np.float64)[:, :2]
        mi = helper.to_device(helper.prepare_model_inputs(data, model.config, tok), "cuda")
        rolls = []
        for s in SEEDS:
            torch.manual_seed(s)
            torch.cuda.manual_seed_all(s)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred, _, _, extra = model.sample_trajectories_from_data(
                    data=mi,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    max_generation_length=256,
                    return_extra=True,
                )
            xy = (
                pred.cpu().float().numpy()[0, 0, :, :2]
                if pred.ndim == 4
                else pred.cpu().float().numpy().reshape(-1, pred.shape[-1])[:, :2]
            )
            coc = (
                str(np.asarray(extra["cot"]).flatten()[0])
                if isinstance(extra, dict) and "cot" in extra
                else ""
            )
            ade, arc, gt_arc = traj_metrics(xy, gt_xy)
            rolls.append(
                {
                    "seed": s,
                    "ade": ade,
                    "arc": arc,
                    "gt_arc": gt_arc,
                    "n_wp": int(len(xy)),
                    "traj_xy": np.round(xy, 3).tolist(),
                    "coc": coc,
                    "wx": bool(WX.search(coc)),
                }
            )
        rec = {
            "frame": fid,
            "cond": cj["frames"][fid]["cond"],
            "frames_dir": a.frames_dir,
            "pair": cj["frames"][fid]["pair"],
            "mode": a.mode,
            "policy": "34B",
            "mean_ade": float(np.mean([r["ade"] for r in rolls])),
            "min_ade": min((r["ade"] for r in rolls)),
            "mean_arc": float(np.mean([r["arc"] for r in rolls])),
            "gt_arc": rolls[0]["gt_arc"],
            "wx_mentions": sum((r["wx"] for r in rolls)),
            "gt_xy": np.round(gt_xy, 3).tolist(),
            "rolls": rolls,
        }
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[{k + 1}/{len(ids)}] {fid} {rec['cond']} made {rec['mean_ade']:.2f} wp {rolls[0]['n_wp']} wx {rec['wx_mentions']}/6  {time.time() - t_start:.0f}s",
            flush=True,
        )
    print("→", out)


if __name__ == "__main__":
    main()

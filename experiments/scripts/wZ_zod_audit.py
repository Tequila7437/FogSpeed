import argparse
import json
import re
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wZ_zod_common import CAM_INDEX

SEEDS = [42, 43, 44, 45, 46, 47]
WX = re.compile(
    "\\b(rain(y|ing|fall)?|wet|fog(gy)?|mist(y)?|visibility|visible|slippery|weather|snow(y)?)\\b", re.I
)


def traj_metrics(traj_xy, gt_xy):
    ade = float(np.linalg.norm(traj_xy - gt_xy, axis=1).mean())
    arc = float(np.linalg.norm(np.diff(traj_xy, axis=0), axis=1).sum())
    gt_arc = float(np.linalg.norm(np.diff(gt_xy, axis=0), axis=1).sum())
    return (ade, arc, gt_arc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["single1", "single4"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--cond", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--frames-dir", default="frames", help="Frames dir")
    ap.add_argument("--nav-text", default="", help="Nav text")
    a = ap.parse_args()
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    court = Path(a.court)
    cj = json.load(open(court / "court.json"))
    ego = json.load(open(court / "ego_cache.json"))
    ego_by = {e["clip_id"]: e for e in ego["ego"]}
    ids = [f for f, m in cj["frames"].items() if a.cond == "all" or m["cond"] == a.cond]
    if a.frames:
        keep = set(Path(a.frames).read_text().split())
        ids = [f for f in ids if f in keep]
    ids = sorted(ids)[: a.limit or None]
    out = court / f"audit_{a.tag}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["frame"] for l in out.read_text().splitlines() if l.strip()}
    ids = [f for f in ids if f not in done]
    print(f"Suite {court.name}, protocol {a.mode}, {len(ids)} frames pending ({len(done)} complete)", flush=True)
    model = (
        Alpamayo1_5.from_pretrained(
            a.ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        .to("cuda")
        .eval()
    )
    processor = helper.get_processor(model.tokenizer)
    nfr = 1 if a.mode == "single1" else 4
    cam_idx = torch.tensor([CAM_INDEX], dtype=torch.int64)
    t_start = time.time()
    for k, fid in enumerate(ids):
        e = ego_by[fid]
        hist_xyz = torch.tensor(e["ego_history_xyz"], dtype=torch.float32)[None, None]
        hist_rot = torch.tensor(e["ego_history_rot"], dtype=torch.float32)[None, None]
        gt_xy = np.asarray(e["ego_future_xyz"], np.float64)[:, :2]
        ip = court / a.frames_dir / f"{fid}.jpg"
        if not ip.exists():
            print(f"Skipping missing image {ip}", flush=True)
            continue
        img = torch.from_numpy(np.array(Image.open(ip).convert("RGB"))).permute(2, 0, 1)
        frames = img[None].repeat(nfr, 1, 1, 1)
        messages = helper.create_message(
            frames=frames, camera_indices=cam_idx, num_frames_per_camera=nfr, nav_text=a.nav_text or None
        )
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            continue_final_message=True,
            return_dict=True,
            return_tensors="pt",
        )
        mi = helper.to_device(
            {"tokenized_data": inputs, "ego_history_xyz": hist_xyz, "ego_history_rot": hist_rot}, "cuda"
        )
        rolls = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=mi,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    max_generation_length=256,
                    return_extra=True,
                )
            traj = pred_xyz.cpu().numpy()[0, 0, 0, :, :2]
            coc = str(np.asarray(extra["cot"]).flatten()[0])
            ade, arc, gt_arc = traj_metrics(traj, gt_xy)
            rolls.append(
                {
                    "seed": seed,
                    "ade": ade,
                    "arc": arc,
                    "gt_arc": gt_arc,
                    "traj_xy": np.round(traj, 3).tolist(),
                    "coc": coc,
                    "wx": bool(WX.search(coc)),
                }
            )
        rec = {
            "frame": fid,
            "cond": cj["frames"][fid]["cond"],
            "frames_dir": a.frames_dir,
            "nav_text": a.nav_text,
            "pair": cj["frames"][fid]["pair"],
            "mode": a.mode,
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
            f"[{k + 1}/{len(ids)}] {fid} {rec['cond']} made {rec['mean_ade']:.2f} wx {rec['wx_mentions']}/6  {time.time() - t_start:.0f}s",
            flush=True,
        )
    print("→", out)


if __name__ == "__main__":
    main()

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_replay7 as RP
from wP_re_emul import Frames

_spec = importlib.util.spec_from_file_location(
    "srv3", str(ROOT / "cluster_hugsim/clients/alpamayo_srv3.py")
)
SRV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SRV)


def hist_of(h, cache):
    if h["src"] == "bins":
        hx, hR, _ = RP.hist_bins([int(q) for q in h["bins"]])
        return (np.asarray(hx, float), np.asarray(hR, float))
    p = h["path"]
    if p not in cache:
        raw = open(ROOT / p, "rb").read()
        md5 = hashlib.md5(raw).hexdigest()
        if md5 != h["md5"]:
            raise SystemExit(f"MD5 mismatch for {p}, got {md5} and expected {h['md5']}")
        cache[p] = json.loads(raw)["log"]
    L = cache[p]
    k = int(h["k"])
    poses = [(r["t"], r["x"], r["y"], r["yaw"]) for r in L[: k + 1]]
    return SRV.history(poses, L[k]["t"], L[0]["v"])


def frames_of(f, a, FR):
    if f["src"] == "rpy":
        return [
            np.load(Path(a.rpy_root) / f["run"] / "frames" / f"f_{int(k):04d}.npz")["x"]
            for k in f["steps"]
        ]
    if "clre" not in FR:
        FR["clre"] = Frames(Path(a.clre_dir) / "scene-0138_nl_S40_fr")
    return [FR["clre"].get(float(s))[0] for s in f["arcs"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--rpy-root", required=True)
    ap.add_argument("--clre-dir", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="nvidia/Alpamayo-1.5-10B")
    a = ap.parse_args()
    S = json.load(open(a.items))
    if a.ids:
        i0, i1 = (int(q) for q in a.ids.split("-"))
        S = [s for s in S if i0 <= s["id"] <= i1]
    jl = Path(a.out)
    done = set()
    if jl.exists():
        for q in open(jl):
            if q.strip():
                r = json.loads(q)
                done.add((r["id"], r["seed"]))
    import torch
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    t0 = time.time()
    model = Alpamayo1_5.from_pretrained(
        a.ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to("cuda")
    model.eval()
    host = os.environ.get("FOGSPEED_NODE_LABEL") or "unspecified"
    gpu = torch.cuda.get_device_name(0)
    processor = helper.get_processor(model.tokenizer)
    cam_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    print(
        f"Model loaded in {time.time() - t0:.0f} s | node label {host}, GPU {gpu} | {len(S)} entries, {len(done)} complete",
        flush=True,
    )
    f = open(jl, "a")
    FR = {}
    HC = {}
    n_new = 0
    for i, s in enumerate(S):
        todo = [int(q) for q in s["seeds"] if (s["id"], int(q)) not in done]
        if not todo:
            continue
        got = frames_of(s["fr"], a, FR)
        x = torch.from_numpy(np.stack(got)).permute(1, 0, 4, 2, 3).contiguous()
        hx, hR = hist_of(s["hist"], HC)
        messages = helper.create_message(
            frames=x.flatten(0, 1), camera_indices=cam_idx, nav_text="Continue straight"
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
            {
                "tokenized_data": inputs,
                "ego_history_xyz": torch.from_numpy(np.asarray(hx)).float()[None, None],
                "ego_history_rot": torch.from_numpy(np.asarray(hR)).float()[None, None],
            },
            "cuda",
        )
        for sd in todo:
            torch.manual_seed(sd)
            torch.cuda.manual_seed_all(sd)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=mi,
                    top_p=0.98,
                    temperature=0.6,
                    num_traj_samples=1,
                    max_generation_length=256,
                    return_extra=True,
                )
            tr = pred_xyz.float().cpu().numpy()[0, 0, 0, :, :2]
            f.write(
                json.dumps(
                    {
                        "id": s["id"],
                        "seed": sd,
                        "traj": np.round(tr, 3).tolist(),
                        "ap": round(RP.acc(tr, float(s["v"])), 4),
                        "coc": str(np.asarray(extra["cot"]).flatten()[0]),
                        "host": host,
                        "gpu": gpu,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            n_new += 1
        print(
            f"[{i + 1}/{len(S)}] entry {s['id']} ({s['kind']}) | {n_new} new queries in {time.time() - t0:.0f} s",
            flush=True,
        )
    f.close()
    print(f"RPY_PROBE_DONE {n_new} new queries saved to {jl}", flush=True)


if __name__ == "__main__":
    main()

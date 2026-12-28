import argparse
import json
import time
from pathlib import Path
import numpy as np

NH = 16
DT = 0.1
W = 8.0 / 999


def center(k):
    return k * W - 4.0


def bins_of(var):
    if var.startswith("P:"):
        b = []
        for seg in var[2:].split("+"):
            k, n = seg.split("x")
            b += [int(k)] * int(n)
    elif var[0] == "U":
        b = [int(var[1:])] * 15
    elif var[0] == "D":
        k, j = (int(q) for q in var[1:].split("_"))
        b = [k + 1] * (15 - j) + [k] * j
    elif var[0] == "R":
        k, j = (int(q) for q in var[1:].split("_"))
        b = [k - 1] * (15 - j) + [k] * j
    elif var[0] == "E":
        k, m, j = (int(q) for q in var[1:].split("_"))
        b = [k + 2] * (15 - m - j) + [k + 1] * m + [k] * j
    else:
        raise SystemExit(f"Unknown history type {var}")
    if len(b) != 15:
        raise SystemExit(f"Expected 15 steps for {var}")
    return b


def hist_bins(b):
    d = np.array([center(k) for k in b])
    x = np.concatenate([[0.0], np.cumsum(d)])
    x = x - x[-1]
    chk = [
        int(round((float(np.float32(x[i + 1]) - np.float32(x[i])) + 4.0) / 8.0 * 999)) for i in range(15)
    ]
    if chk != list(b):
        raise SystemExit(f"Single-precision level mismatch: {b} vs. {chk}")
    return (
        np.stack([x, np.zeros(NH), np.zeros(NH)], 1),
        np.tile(np.eye(3), (NH, 1, 1)),
        float(d[-1] / DT),
    )


def acc(traj, v, H=1.5):
    P = np.vstack([[0.0, 0.0], np.asarray(traj)])
    n = int(round(10 * H))
    s = float(np.linalg.norm(np.diff(P[: n + 1], axis=0), axis=1).sum())
    return 2 * (s - H * v) / (H * H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="outputs/w2/hugsim/clrp")
    ap.add_argument("--plans", default="0")
    ap.add_argument("--seeds", default="400-423")
    ap.add_argument("--variants", default="U623,D623_1,D623_2")
    ap.add_argument("--runs", default="")
    ap.add_argument("--out", default="outputs/w2/tq1.json")
    ap.add_argument("--nav", default="Continue straight")
    ap.add_argument("--ckpt", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--limit-runs", type=int, default=0)
    ap.add_argument("--plan-map", default="")
    a = ap.parse_args()
    lo, hi = (int(q) for q in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    plans = [int(q) for q in a.plans.split(",")]
    variants = a.variants.split(",")
    import torch
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    t0 = time.time()
    model = Alpamayo1_5.from_pretrained(
        a.ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    cam_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    print(f"Model loaded in {time.time() - t0:.0f} s", flush=True)
    runs = sorted((p for p in Path(a.runs_dir).iterdir() if (p / "dump").is_dir()))
    if a.runs:
        import re

        runs = [p for p in runs if re.search(a.runs, p.name)]
    if a.limit_runs:
        runs = runs[: a.limit_runs]
    out = Path(a.out)
    jl = out.with_suffix(".jsonl")
    done = set()
    recs = []
    if jl.exists():
        for q in open(jl):
            if q.strip():
                r = json.loads(q)
                recs.append(r)
                done.add((r["run"], r["plan"], r["variant"], r["seed"]))
        print(f"Resuming with {len(recs)} records", flush=True)
    f = open(jl, "a")
    n_new = 0
    PM = json.load(open(a.plan_map)) if a.plan_map else {}
    if PM:
        runs = [p for p in runs if p.name in PM]
    for p in runs:
        for i in PM.get(p.name, plans) if PM else plans:
            g = p / "dump" / f"plan_{i:02d}.npz"
            if not g.exists():
                print("missing", g, flush=True)
                continue
            D = np.load(g)
            x = torch.from_numpy(D["x"])
            v = float(D["v"])
            hx0, hR0 = (D["hx"], D["hR"])
            cl_seed = int(D["seed"])
            messages = helper.create_message(
                frames=x.flatten(0, 1), camera_indices=cam_idx, nav_text=a.nav or None
            )
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            for var in variants:
                bb = bins_of(var)
                hx, hR, vh = hist_bins(bb)
                mi = helper.to_device(
                    {
                        "tokenized_data": inputs,
                        "ego_history_xyz": torch.from_numpy(np.asarray(hx)).float()[None, None],
                        "ego_history_rot": torch.from_numpy(np.asarray(hR)).float()[None, None],
                    },
                    "cuda",
                )
                todo = [(s, "s") for s in seeds]
                for s, kind in todo:
                    key = (p.name, i, var if kind == "s" else "real_cl", s)
                    if key in done:
                        continue
                    torch.manual_seed(s)
                    torch.cuda.manual_seed_all(s)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                            data=mi,
                            top_p=0.98,
                            temperature=0.6,
                            num_traj_samples=1,
                            max_generation_length=256,
                            return_extra=True,
                        )
                    traj = pred_xyz.float().cpu().numpy()[0, 0, 0, :, :2]
                    r = {
                        "run": p.name,
                        "plan": i,
                        "variant": key[2],
                        "seed": s,
                        "v": v,
                        "v_hist": vh,
                        "bins": bb,
                        "t": float(D["t"]),
                        "ap": acc(traj, vh),
                        "coc": str(np.asarray(extra["cot"]).flatten()[0]),
                        "traj": np.round(traj[:30], 3).tolist(),
                    }
                    recs.append(r)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    n_new += 1
            x = [r["ap"] for r in recs if r["run"] == p.name and r["plan"] == i]
            print(
                f"[{p.name} plan {i}] v {v:.2f} | "
                + " | ".join(
                    (
                        f"{var} {np.mean([r['ap'] for r in recs if r['run'] == p.name and r['plan'] == i and (r['variant'] == var)]):+.2f}"
                        for var in variants
                    )
                )
                + f" | {len(recs)} records in {time.time() - t0:.0f} s",
                flush=True,
            )
    f.close()
    out.write_text(json.dumps({"n": len(recs), "records": recs}, ensure_ascii=False))
    print(f"REPLAY_DONE {n_new} new samples, {len(recs)} total | {out}", flush=True)


if __name__ == "__main__":
    main()

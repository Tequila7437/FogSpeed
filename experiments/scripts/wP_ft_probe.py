import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_pr_emul as E
import wP_replay5 as R5

PATS = {
    "u": [623] * 15,
    "s12": [657, 654, 652, 649, 647, 645, 642, 640, 637, 635, 633, 630, 628, 625, 623],
    "o5": [628] * 10 + [627, 626, 625, 624, 623],
    "up": list(range(609, 624)),
}
VF = 9.88989


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--fog", required=True)
    ap.add_argument("--seeds", default="424-439")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--pos", default="")
    a = ap.parse_args()
    for k, b in PATS.items():
        assert len(b) == 15 and b[-1] == 623, k
    lo, hi = (int(q) for q in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    POSF = json.load(open(ROOT / "outputs/w2/pt3_positions.json"))
    fogv = None if a.fog == "clear" else float(a.fog[1:])
    sel = "fixed" if a.pos else "sel"
    import torch
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    t0 = time.time()
    model = Alpamayo1_5.from_pretrained(
        a.ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    cam_idx = torch.tensor(E.CAM_IDX, dtype=torch.int64)
    jl = Path(a.out)
    done = set()
    if jl.exists():
        for q in open(jl):
            if q.strip():
                r = json.loads(q)
                done.add((r["clip"], r["fog"], r["sel"], r["pos"], r["cond"], r["seed"]))
    f = open(jl, "a")
    n = 0
    for cl in a.clips.split(","):
        if a.pos:
            xs = [float(q) for q in a.pos.split(",")]
        elif fogv is None:
            xs = sorted({float(x) for fg in ("S40", "S20") for x in POSF.get(f"{fg}|{cl}", [])})
        else:
            xs = [float(x) for x in POSF.get(f"{a.fog}|{cl}", [])]
        if not xs:
            continue
        cams = [E.Cam(Path(a.frames_dir) / cl, c, fogv) for c in E.CAMS]
        for x in xs:
            arcs = [max(x - j * VF * 0.1, 0.0) for j in (3, 2, 1, 0)]
            xx = (
                torch.from_numpy(np.stack([np.stack([cm.get(s)[0] for s in arcs]) for cm in cams]))
                .permute(0, 1, 4, 2, 3)
                .contiguous()
            )
            messages = helper.create_message(
                frames=xx.flatten(0, 1), camera_indices=cam_idx, nav_text="Continue straight"
            )
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            for cond, bins in PATS.items():
                todo = [s for s in seeds if (cl, a.fog, sel, x, cond, s) not in done]
                if not todo:
                    continue
                hx, hR, vh = R5.hist_bins(bins)
                mi = helper.to_device(
                    {
                        "tokenized_data": inputs,
                        "ego_history_xyz": torch.from_numpy(np.asarray(hx)).float()[None, None],
                        "ego_history_rot": torch.from_numpy(np.asarray(hR)).float()[None, None],
                    },
                    "cuda",
                )
                for s in todo:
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
                    f.write(
                        json.dumps(
                            {
                                "clip": cl,
                                "fog": a.fog,
                                "sel": sel,
                                "pos": x,
                                "cond": cond,
                                "seed": s,
                                "bins": bins,
                                "ap": R5.acc(pred_xyz.float().cpu().numpy()[0, 0, 0, :, :2], vh),
                                "coc": str(np.asarray(extra["cot"]).flatten()[0]),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f.flush()
                    n += 1
        print(
            f"[{a.fog} {sel} {cl[:8]}] {len(xs)} positions complete, {n} new samples in {time.time() - t0:.0f} s",
            flush=True,
        )
    f.close()
    print("FT_DONE", flush=True)


if __name__ == "__main__":
    main()

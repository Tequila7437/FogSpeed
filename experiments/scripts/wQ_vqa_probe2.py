import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

YES = ("Yes", "yes", " Yes", " yes", "YES")
NO = ("No", "no", " No", " no", "NO")


def load_frames(pd, cond, si):
    imgs = [
        torch.from_numpy(
            np.array(Image.open(pd / cond / f"{si:02d}{ci}{fi}_0.jpg").convert("RGB"))
        ).permute(2, 0, 1)
        for ci in range(3)
        for fi in range(4)
    ]
    x = torch.stack(imgs)
    return x.view(3, 4, *x.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--ckpt", default="nvidia/Alpamayo-1.5-10B")
    a = ap.parse_args()
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    root = Path(__file__).resolve().parent.parent
    plan = json.load(open(a.plan))
    Q = plan["questions"]
    items = plan["items"]
    stop = len(items) if a.count is None else min(len(items), a.start + a.count)
    g_tok = int(plan.get("greedy_tokens", 48))
    model = Alpamayo1_5.from_pretrained(
        a.ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to("cuda")
    model.eval()
    tok = model.tokenizer
    processor = helper.get_processor(tok)

    def first_id(s):
        ids = tok.encode(s, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    yes_ids = sorted({i for i in map(first_id, plan.get("yes_words") or YES) if i is not None})
    no_ids = sorted({i for i in map(first_id, plan.get("no_words") or NO) if i is not None})
    print(
        "Yes tokens",
        [(i, tok.decode([i])) for i in yes_ids],
        "No tokens",
        [(i, tok.decode([i])) for i in no_ids],
        flush=True,
    )
    gc = copy.deepcopy(model.vlm.generation_config)
    gc.do_sample = False
    gc.top_p = None
    gc.top_k = None
    gc.temperature = None
    gc.num_return_sequences = 1
    gc.output_logits = True
    gc.return_dict_in_generate = True
    gc.pad_token_id = tok.pad_token_id
    cam_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    out_f = open(a.out, "w")
    t0 = time.time()
    n_fwd = 0
    for n, it in enumerate(items[a.start : stop]):
        if "img" in it:
            img = torch.from_numpy(np.array(Image.open(root / it["img"]).convert("RGB"))).permute(
                2, 0, 1
            )
            fr = img[None].repeat(4, 1, 1, 1)
            cidx = torch.tensor([1], dtype=torch.int64)
        else:
            fr = load_frames(root / it["pairs_dir"], it["cond"], it["si"]).flatten(0, 1)
            cidx = cam_idx
        if it.get("xf"):
            g_, off_ = it["xf"]
            fr = (fr.float() * float(g_) + float(off_)).round().clamp(0, 255).to(torch.uint8)
        if it.get("xfm"):
            m_ = it["xfm"]
            x0_, y0_, x1_, y1_ = [float(v) for v in m_["box"]]
            pad_ = float(m_.get("pad", 0.5))
            fe_ = float(m_.get("feather", 12.0))
            H_, W_ = fr.shape[-2:]
            xa_, xb_, ya_, yb_ = (
                x0_ - pad_ * (x1_ - x0_),
                x1_ + pad_ * (x1_ - x0_),
                y0_ - pad_ * (y1_ - y0_),
                y1_ + pad_ * (y1_ - y0_),
            )
            xs_ = torch.arange(W_, dtype=torch.float32)
            ys_ = torch.arange(H_, dtype=torch.float32)
            M_ = (torch.minimum(ys_ - ya_, yb_ - ys_) / fe_ + 0.5).clamp(0, 1)[:, None] * (
                torch.minimum(xs_ - xa_, xb_ - xs_) / fe_ + 0.5
            ).clamp(0, 1)[None, :]
            w_ = M_ if m_.get("inside", True) else 1.0 - M_
            f_ = fr.float()
            fr = (
                (f_ + w_ * (f_ * float(m_["g"]) + float(m_["off"]) - f_))
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        rec = dict(it)
        rec["q"] = {}
        for qn in it.get("qs") or list(Q):
            qtext = Q[qn]
            messages = helper.create_vqa_message(fr, question=qtext, camera_indices=cidx)
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            td = helper.to_device({"tokenized_data": inputs}, "cuda")["tokenized_data"]
            td = dict(td)
            input_ids = td.pop("input_ids")
            g = copy.deepcopy(gc)
            want_text = bool(it.get("text"))
            g.max_new_tokens = g_tok if want_text else 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = model.vlm.generate(input_ids=input_ids, **td, generation_config=g)
            lg = o.logits[0][0].float()
            lp = torch.log_softmax(lg, -1)
            ly = torch.logsumexp(lp[yes_ids], 0).item()
            ln = torch.logsumexp(lp[no_ids], 0).item()
            top = torch.topk(lp, 8)
            r = {
                "score": ly - ln,
                "lp_yes": ly,
                "lp_no": ln,
                "mass": float(np.exp(ly) + np.exp(ln)),
                "top": [
                    (tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)
                ],
            }
            if want_text:
                r["text"] = tok.decode(o.sequences[0, input_ids.shape[1] :], skip_special_tokens=False)[
                    :400
                ]
            rec["q"][qn] = r
            n_fwd += 1
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        if n % 20 == 0:
            print(
                f"[{a.start + n + 1}/{stop}] {it.get('tag', '')} {it.get('cond', '')} "
                + " ".join((f"{k}:{v['score']:+.2f}" for k, v in rec["q"].items()))
                + f" | {(time.time() - t0) / max(n_fwd, 1):.2f} s/query",
                flush=True,
            )
    print(f"VQA_DONE items={stop - a.start} forward_passes={n_fwd} elapsed={time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

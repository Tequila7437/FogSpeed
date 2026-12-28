import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

YES = ("Yes", "yes", " Yes", " yes", "YES")
NO = ("No", "no", " No", " no", "NO")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--text-first", type=int, default=0, help="Text first")
    ap.add_argument("--prefix", default="", help="Prefix")
    a = ap.parse_args()
    from transformers import AutoProcessor, AutoModelForImageTextToText

    root = Path(__file__).resolve().parent.parent
    plan = json.load(open(a.plan))
    Q = plan["questions"]
    items = plan["items"]
    stop = len(items) if a.count is None else min(len(items), a.start + a.count)
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    tok = proc.tokenizer

    def first_id(s):
        ids = tok.encode(s, add_special_tokens=False)
        return ids[0] if len(ids) >= 1 else None

    yes_ids = sorted({i for i in map(first_id, YES) if i is not None})
    no_ids = sorted({i for i in map(first_id, NO) if i is not None})
    both = set(yes_ids) & set(no_ids)
    yes_ids = [i for i in yes_ids if i not in both]
    no_ids = [i for i in no_ids if i not in both]
    print(
        "Model",
        a.model,
        "| Yes token",
        [(i, tok.decode([i])) for i in yes_ids],
        "No tokens",
        [(i, tok.decode([i])) for i in no_ids],
        flush=True,
    )
    out_f = open(a.out, "w")
    t0 = time.time()
    n_fwd = 0
    for n, it in enumerate(items[a.start : stop]):
        img = Image.open(
            root / it["img"]
            if "img" in it
            else root / it["pairs_dir"] / it["cond"] / f"{it['si']:02d}13_0.jpg"
        ).convert("RGB")
        rec = dict(it)
        rec["q"] = {}
        for qn in it.get("qs") or list(Q):
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": a.prefix + Q[qn]},
                    ],
                }
            ]
            inputs = proc.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(model.device)
            with torch.no_grad():
                o = model(**inputs)
            lp = torch.log_softmax(o.logits[0, -1].float(), -1)
            ly = torch.logsumexp(lp[yes_ids], 0).item()
            ln = torch.logsumexp(lp[no_ids], 0).item()
            top = torch.topk(lp, 5)
            r = {
                "score": ly - ln,
                "mass": float(np.exp(ly) + np.exp(ln)),
                "top": [
                    (tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top.values, top.indices)
                ],
            }
            if n < a.text_first:
                with torch.no_grad():
                    g = model.generate(**inputs, max_new_tokens=40, do_sample=False)
                r["text"] = tok.decode(g[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[
                    :300
                ]
            rec["q"][qn] = r
            n_fwd += 1
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        if n % 50 == 0:
            print(
                f"[{a.start + n + 1}/{stop}] {it.get('tag', '')} {it['cond']} "
                + " ".join((f"{k}:{v['score']:+.2f}" for k, v in rec["q"].items()))
                + f" | {(time.time() - t0) / max(n_fwd, 1):.2f} s/query",
                flush=True,
            )
    print(f"PANEL_DONE items={stop - a.start} forward_passes={n_fwd} elapsed={time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

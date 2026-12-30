import argparse
import copy
import json
import os
import sys
import time
import traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alpamayo_gov2_client import CAMS, NF


def load(ckpt):
    import torch
    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    t0 = time.time()
    model = Alpamayo1_5.from_pretrained(
        ckpt, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    ).to("cuda")
    model.eval()
    processor = helper.get_processor(model.tokenizer)
    cam_idx = torch.tensor([0, 1, 2], dtype=torch.int64)
    tok = model.tokenizer

    def first_id(w):
        q = tok.encode(w, add_special_tokens=False)
        return q[0] if len(q) == 1 else None

    yes_ids = sorted({i for i in map(first_id, ("Yes", "yes", " Yes", " yes", "YES")) if i is not None})
    no_ids = sorted({i for i in map(first_id, ("No", "no", " No", " no", "NO")) if i is not None})
    gc = copy.deepcopy(model.vlm.generation_config)
    gc.do_sample = False
    gc.top_p = None
    gc.top_k = None
    gc.temperature = None
    gc.num_return_sequences = 1
    gc.max_new_tokens = 1
    gc.output_logits = True
    gc.return_dict_in_generate = True
    gc.pad_token_id = tok.pad_token_id
    print(
        f"Model loaded in {time.time() - t0:.0f} s | cameras={CAMS} weights={ckpt} yes={yes_ids} no={no_ids}",
        flush=True,
    )
    return (model, processor, helper, torch, cam_idx, (yes_ids, no_ids, gc))


def make_vqa(model, processor, helper, torch, cam_idx, ids):
    yes_ids, no_ids, gc = ids

    def vqa_scores(x, qs, front=False, veto_only=False):
        out = []
        if veto_only and len(qs) != 2:
            raise ValueError("Expected the in-lane question and the parked-car veto")
        for q in qs:
            if veto_only and out and out[0][0] <= 0:
                out.append(None)
                break
            msg = helper.create_vqa_message(
                x.flatten(0, 1), question=q, camera_indices=cam_idx[1:2] if front else cam_idx
            )
            inp = processor.apply_chat_template(
                msg,
                tokenize=True,
                add_generation_prompt=False,
                continue_final_message=True,
                return_dict=True,
                return_tensors="pt",
            )
            td = dict(helper.to_device({"tokenized_data": inp}, "cuda")["tokenized_data"])
            iid = td.pop("input_ids")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = model.vlm.generate(input_ids=iid, **td, generation_config=copy.deepcopy(gc))
            lp = torch.log_softmax(o.logits[0][0].float(), -1)
            ly = torch.logsumexp(lp[yes_ids], 0).item()
            ln = torch.logsumexp(lp[no_ids], 0).item()
            out.append([round(ly - ln, 4), round(float(np.exp(ly) + np.exp(ln)), 4)])
        return out

    return vqa_scores


def frozen(npz, torch):
    z = np.load(npz)
    fr = {c: np.ascontiguousarray(z[c]) for c in CAMS}
    x = torch.stack([torch.from_numpy(np.stack([fr[c]] * NF)).permute(0, 3, 1, 2) for c in CAMS])
    return x[:, -1:].expand(-1, x.shape[1], -1, -1, -1).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srv-dir", required=True)
    ap.add_argument("--ckpt", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--selftest-npz", default="")
    a = ap.parse_args()
    os.makedirs(a.srv_dir, exist_ok=True)
    req_p = os.path.join(a.srv_dir, "req")
    resp_p = os.path.join(a.srv_dir, "resp")
    for f in ("ready", "pid"):
        if os.path.exists(os.path.join(a.srv_dir, f)):
            os.remove(os.path.join(a.srv_dir, f))
    for p in (req_p, resp_p):
        if os.path.exists(p):
            os.remove(p)
        os.mkfifo(p)
    model, processor, helper, torch, cam_idx, ids = load(a.ckpt)
    vqa_scores = make_vqa(model, processor, helper, torch, cam_idx, ids)
    if a.selftest_npz:
        qs = [
            "Can you see a vehicle ahead in our lane? Answer yes or no.",
            "Is there a parked vehicle at the side of the road ahead? Answer yes or no.",
        ]
        x = frozen(a.selftest_npz, torch)
        s1 = vqa_scores(x, qs)
        s2 = vqa_scores(x, qs)
        print("SELFTEST", s1, s2, "match" if s1 == s2 else "mismatch", flush=True)
    open(os.path.join(a.srv_dir, "pid"), "w").write(str(os.getpid()))
    open(os.path.join(a.srv_dir, "ready"), "w").write("ok")
    n = 0
    while True:
        with open(req_p, "r") as f:
            line = f.readline().strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            print("Cannot parse request:", line[:200], flush=True)
            continue
        if req.get("cmd") == "quit":
            print(f"quit after {n} queries", flush=True)
            break
        t1 = time.time()
        out = {"k": req.get("k")}
        try:
            x = frozen(req["npz"], torch)
            front = req.get("front", False)
            if front:
                assert CAMS[1] == "CAM_FRONT" and int(cam_idx[1]) == 1
                x = x[1:2].contiguous()
            out.update(
                {
                    "q": vqa_scores(x, req["questions"], front, req.get("veto_only", False)),
                    "shape": list(x.shape),
                }
            )
        except Exception as e:
            traceback.print_exc()
            sys.stdout.flush()
            out["err"] = str(e)[:200]
        out["s"] = round(time.time() - t1, 3)
        with open(resp_p, "w") as f:
            f.write(json.dumps(out) + "\n")
        n += 1


if __name__ == "__main__":
    main()

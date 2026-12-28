import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "clients"))
import fog_hook
import ltf_client as LC

TRAIN = (
    "scene-0010",
    "scene-0013",
    "scene-0038",
    "scene-0041",
    "scene-0383",
    "scene-0920",
    "scene-0528",
    "106762673266_0_200",
    "132384196576_0_200",
    "140045460035_0_200",
    "153658214717_0_200",
    "177619591943_0_200",
    "398895700423_0_200",
    "0000_10520_10720",
    "0000_250_450",
    "0000_3600_3800",
    "0000_6580_6780",
    "0000_770_970",
    "0000_8240_8440",
)
VAL = ("scene-0930", "938501362409_0_200", "0000_8440_8640")
TEST = (
    "scene-0051",
    "scene-0062",
    "scene-0071",
    "scene-0138",
    "scene-0166",
    "scene-0167",
    "scene-0254",
    "scene-0411",
    "scene-0418",
    "scene-0661",
)
P_MODE = [("clear", 0.25), ("S", 0.375), ("L", 0.375)]
V_LO, V_HI = (8.0, 60.0)
FLUCT = 2.0


def set_p_clear(p):
    global P_MODE
    P_MODE = [("clear", p), ("S", (1 - p) / 2), ("L", (1 - p) / 2)]


def jpeg_rt(img):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).copy()


def driver_fluct_field():
    src = open(os.path.join(HERE, "cl_fog_p03.py"), encoding="utf-8").read()
    m = re.search(
        "\\n(    def fluct_field\\(shape, V, depth, semantic, seed\\):\\n(?:        .*\\n|\\n)+?)\\n    def ",
        src,
    )
    if not m:
        raise SystemExit("Cannot find fluct_field in the simulator driver")
    body = "\n".join((l[4:] for l in m.group(1).splitlines()))

    class _A:
        fluct = FLUCT

    ns = {"np": np, "a": _A(), "FL": {}}
    exec(body, ns)
    return (ns["fluct_field"], hashlib.sha256(m.group(1).encode()).hexdigest()[:16])


FLUCT_FIELD, FLUCT_SRC_SHA = driver_fluct_field()


def scene_of(path):
    return re.search("ltf_(.+?)_nl_clear_g\\d\\dp\\d", path).group(1)


def list_frames(data):
    tr, va = ([], [])
    ok_run = {}
    for p in sorted(
        (
            q
            for dd in data.split(",")
            for q in glob.glob(os.path.join(dd, "ltf_*_nl_clear_g*", "rec", "*.npz"))
        )
    ):
        sc = scene_of(p)
        rd = os.path.dirname(os.path.dirname(p))
        if rd not in ok_run:
            rj = os.path.join(rd, "run.json")
            ok_run[rd] = os.path.isfile(rj) and json.load(open(rj)).get("outcome") not in (
                "error",
                "client_none",
                None,
            )
        if not ok_run[rd]:
            continue
        if sc in TEST:
            continue
        if sc in TRAIN:
            tr.append(p)
        elif sc in VAL:
            va.append(p)
        else:
            raise SystemExit(f"Unregistered scene {sc} in {p}")
    if any((scene_of(p) in TEST for p in tr + va)):
        raise SystemExit("Evaluation frames found in the training or validation split")
    return (tr, va)


def make_input(z, mode, V, seed):
    imgs = {}
    for i, c in enumerate(LC.CAMS):
        rgb = z["rgb"][i]
        dep = z["depth"][i].astype(np.float32)
        sem = z["sem"][i] if bool(z["has_sem"][i]) else None
        if mode in ("S", "L"):
            rgb = fog_hook.fog_image(rgb, dep, sem, V, mode)
        rgb = jpeg_rt(rgb)
        if mode == "L":
            F, _ = FLUCT_FIELD(rgb.shape[:2], V, dep, sem, [int(seed), i])
            rgb = np.clip(np.rint(rgb.astype(np.float64) + F[:, :, None]), 0, 255).astype(np.uint8)
        imgs[c] = rgb
    return LC.camera_feature({"rgb": imgs})


def draw(seed, epoch, idx):
    rng = np.random.default_rng([seed, epoch, idx])
    u = rng.random()
    acc = 0.0
    mode = P_MODE[-1][0]
    for m, p in P_MODE:
        acc += p
        if u < acc:
            mode = m
            break
    V = float(np.exp(rng.uniform(np.log(V_LO), np.log(V_HI))))
    return (mode, V, int(rng.integers(0, 2**31 - 1)))


class Frames:
    def __init__(self, paths, seed, epoch=0, fixed=None):
        self.p, self.seed, self.epoch, self.fixed = (paths, seed, epoch, fixed)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        z = np.load(self.p[i])
        mode, V, s = self.fixed if self.fixed is not None else draw(self.seed, self.epoch, i)
        cam = make_input(z, mode, V, s)
        return (cam.astype(np.float32), z["st"].astype(np.float32), z["tr"].astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    for k in ("navsim", "state", "data", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-05)
    ap.add_argument("--wd", type=float, default=0.0001)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--p-clear", type=float, default=0.25)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    set_p_clear(a.p_clear)
    import torch

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    LC.install_stubs(a.navsim)
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel

    cfg = TransfuserConfig()
    cfg.latent = True
    model = TransfuserModel(cfg)
    sd0 = torch.load(a.state, map_location="cpu", weights_only=True)
    key = "_transfuser_model."
    sd = {k[k.index(key) + len(key) :]: v for k, v in sd0.items() if key in k}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"Checkpoint mismatch | missing keys {missing[:4]}, unexpected keys {unexpected[:4]}")
    model = model.cuda().eval()
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("_backbone.image_encoder.")
    trn = [n for n, p in model.named_parameters() if p.requires_grad]
    frz = [n for n, p in model.named_parameters() if not p.requires_grad]
    n_tr = sum((p.numel() for p in model.parameters() if p.requires_grad))
    n_fr = sum((p.numel() for p in model.parameters() if not p.requires_grad))

    def frozen_hash():
        h = hashlib.sha256()
        for n, t in model.state_dict().items():
            if not n.startswith("_backbone.image_encoder.") or "running_" in n or "num_batches" in n:
                h.update(n.encode())
                h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    tr_paths, va_paths = list_frames(a.data)
    if a.max_train:
        tr_paths = tr_paths[: a.max_train]
    audit = {
        "fluct_src_sha": FLUCT_SRC_SHA,
        "n_train_frames": len(tr_paths),
        "n_val_frames": len(va_paths),
        "train_scenes": sorted({scene_of(p) for p in tr_paths}),
        "val_scenes": sorted({scene_of(p) for p in va_paths}),
        "trainable_params": n_tr,
        "frozen_params": n_fr,
        "trainable_names_head": trn[:3],
        "trainable_names_tail": trn[-3:],
        "n_trainable_tensors": len(trn),
        "n_frozen_tensors": len(frz),
        "args": vars(a),
        "frozen_hash_before": frozen_hash(),
    }
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    lidar1 = torch.zeros(1, 1, 256, 256).cuda()

    def run(cam, st):
        return model(
            {
                "camera_feature": cam,
                "lidar_feature": lidar1.expand(cam.shape[0], -1, -1, -1),
                "status_feature": st,
            }
        )["trajectory"]

    chk = Frames(tr_paths[:: max(1, len(tr_paths) // 32)][:32], a.seed, fixed=("clear", 0.0, 0))
    dmax = 0.0
    with torch.no_grad():
        for i in range(len(chk)):
            cam, st, tr = chk[i]
            o = (
                run(torch.from_numpy(cam)[None].cuda(), torch.from_numpy(st)[None].cuda())[0]
                .float()
                .cpu()
                .numpy()
            )
            dmax = max(dmax, float(np.abs(o - tr).max()))
    audit["clear_input_check_max_abs"] = dmax
    print(f"Input check on 32 clear frames | maximum absolute difference between student and recorded teacher {dmax:.2e}", flush=True)
    if dmax > 0.001:
        raise SystemExit("Training inputs differ from the inputs used to record the teacher")
    VAL_CASES = (("clear", 0.0), ("S", 10.0), ("S", 20.0), ("S", 40.0), ("L", 20.0))

    def validate(paths, tag):
        out = {}
        if not paths:
            print(f"Skipping validation {tag} because the frame list is empty", flush=True)
            return out
        with torch.no_grad():
            for mode, V in VAL_CASES:
                dl = torch.utils.data.DataLoader(
                    Frames(paths, a.seed, fixed=(mode, V, 12345)),
                    batch_size=a.bs,
                    shuffle=False,
                    num_workers=a.workers,
                )
                l1 = []
                lat = []
                for cam, st, tr in dl:
                    o = run(cam.cuda(), st.cuda()).float().cpu().numpy()
                    tr = tr.numpy()
                    l1 += np.abs(o - tr).mean(axis=(1, 2)).tolist()
                    lat += (o[:, 5, 1] - tr[:, 5, 1]).tolist()
                out[f"{mode}{(int(V) if V else '')}"] = {
                    "l1": float(np.mean(l1)),
                    "lat3s_mean": float(np.mean(lat)),
                    "lat3s_mae": float(np.mean(np.abs(lat))),
                    "n": len(l1),
                }
        print(
            f"Validation {tag}"
            + ";".join(
                (
                    f"{k} L1 {v['l1']:.3f} lateral mean/MAE at 3 s {v['lat3s_mean']:+.2f}/{v['lat3s_mae']:.2f}"
                    for k, v in out.items()
                )
            ),
            flush=True,
        )
        return out

    va_sub = va_paths[:: max(1, len(va_paths) // 96)][:96]
    tr_sub = tr_paths[:: max(1, len(tr_paths) // 96)][:96]
    audit["val_before"] = validate(va_sub, "validation set before training")
    audit["trainsub_before"] = validate(tr_sub, "training subset before training")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = (len(tr_paths) + a.bs - 1) // a.bs
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    step = 0
    audit["epochs"] = []
    for ep in range(a.epochs):
        ds = Frames(tr_paths, a.seed, epoch=ep)
        g = torch.Generator()
        g.manual_seed(a.seed * 1000 + ep)
        dl = torch.utils.data.DataLoader(
            ds,
            batch_size=a.bs,
            shuffle=True,
            num_workers=a.workers,
            generator=g,
            drop_last=False,
            pin_memory=True,
            persistent_workers=False,
        )
        t0 = time.time()
        losses = []
        for cam, st, tr in dl:
            cam, st, tr = (
                cam.cuda(non_blocking=True),
                st.cuda(non_blocking=True),
                tr.cuda(non_blocking=True),
            )
            loss = (run(cam, st).float() - tr).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(
                torch.norm(torch.stack([p.grad.detach().norm() for p in params if p.grad is not None]))
            )
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss))
            if step % 20 == 0 or step == 1:
                rec = {
                    "step": step,
                    "epoch": ep,
                    "loss": float(loss),
                    "grad_norm": gn,
                    "lr": sched.get_last_lr()[0],
                }
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(
                    f"step {step}/{total} epoch {ep} loss {float(loss):.4f} gradient norm {gn:.3f} learning rate {rec['lr']:.2e} elapsed {time.time() - t0:.0f} s",
                    flush=True,
                )
        ev = validate(va_sub, f"validation set after epoch {ep}")
        audit["epochs"].append(
            {
                "epoch": ep,
                "train_loss_mean": float(np.mean(losses)),
                "val": ev,
                "seconds": time.time() - t0,
            }
        )
        torch.save(
            {"agent." + key + k: v.detach().cpu() for k, v in model.state_dict().items()},
            os.path.join(a.out, f"ckpt_ep{ep}.pth"),
        )
    audit["trainsub_after"] = validate(tr_sub, "training subset after training")
    audit["frozen_hash_after"] = frozen_hash()
    if audit["frozen_hash_after"] != audit["frozen_hash_before"]:
        raise SystemExit("Frozen parameters changed during training")
    fin = os.path.join(a.out, "ltf_dl3_ft.pth")
    torch.save({"agent." + key + k: v.detach().cpu() for k, v in model.state_dict().items()}, fin)
    m2 = TransfuserModel(cfg)
    sd2 = torch.load(fin, map_location="cpu", weights_only=True)
    sd2 = {k[k.index(key) + len(key) :]: v for k, v in sd2.items() if key in k}
    mi, un = m2.load_state_dict(sd2, strict=False)
    m2 = m2.cuda().eval()
    audit["reload_missing"] = list(mi)
    audit["reload_unexpected"] = list(un)
    cam, st, tr = Frames((va_sub or tr_sub)[:1], a.seed, fixed=("S", 20.0, 1))[0]
    with torch.no_grad():
        o1 = run(torch.from_numpy(cam)[None].cuda(), torch.from_numpy(st)[None].cuda())
        o2 = m2(
            {
                "camera_feature": torch.from_numpy(cam)[None].cuda(),
                "lidar_feature": lidar1,
                "status_feature": torch.from_numpy(st)[None].cuda(),
            }
        )["trajectory"]
    audit["reload_output_max_abs"] = float((o1 - o2).abs().max())
    audit["final_sha256_16"] = hashlib.sha256(open(fin, "rb").read()).hexdigest()[:16]
    json.dump(
        audit, open(os.path.join(a.out, "audit.json"), "w"), ensure_ascii=False, indent=1, default=str
    )
    print(
        f"Saved {fin} (SHA-256 prefix {audit['final_sha256_16']}) | reload check: {len(mi)} missing keys, {len(un)} unexpected keys, maximum output difference {audit['reload_output_max_abs']:.2e}",
        flush=True,
    )
    print("DL3_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()

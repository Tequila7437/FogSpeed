import argparse
import ast
import copy
import glob
import hashlib
import importlib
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
import train_dl3 as T3
import uniad_p13_client as UC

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
TRAINABLE = ("img_backbone.", "img_neck.")
GRAD_PFX = ("img_backbone.conv1.", "img_backbone.layer1.", "img_backbone.layer4.", "img_neck.")


def driver_policy_cams():
    src = open(os.path.join(HERE, "cl_fog_p03.py"), encoding="utf-8").read()
    m = re.search("^POLICY_CAMS = (\\([^)]*\\))", src, re.M)
    if not m:
        raise SystemExit("Cannot find POLICY_CAMS in the simulator driver")
    return tuple(ast.literal_eval(m.group(1)))


POLICY_CAMS = driver_policy_cams()


def scene_of(path):
    return re.search("uniad_(.+?)_nl_clear_g\\d\\dp\\d", path).group(1)


def list_frames(data):
    tr, va, ok_run = ([], [], {})
    for p in sorted(glob.glob(os.path.join(data, "uniad_*_nl_clear_g*", "rec", "*.npz"))):
        sc = scene_of(p)
        rd = os.path.dirname(os.path.dirname(p))
        if rd not in ok_run:
            rj = os.path.join(rd, "run.json")
            ok_run[rd] = os.path.isfile(rj) and json.load(open(rj)).get("outcome") not in (
                "error",
                "client_none",
                None,
            )
        if not ok_run[rd] or sc in TEST:
            continue
        if sc in TRAIN:
            tr.append(p)
        elif sc in VAL:
            va.append(p)
        else:
            raise SystemExit(f"Unregistered scene {sc} in {p}")
    return (tr, va)


def make_imgs(z, mode, V, seed):
    out = []
    for i, c in enumerate(UC.CAMS):
        rgb = z["rgb"][i]
        dep = z["depth"][i].astype(np.float32)
        sem = z["sem"][i] if bool(z["has_sem"][i]) else None
        if mode in ("S", "L"):
            rgb = fog_hook.fog_image(rgb, dep, sem, V, mode)
        rgb = T3.jpeg_rt(rgb)
        if mode == "L" and c in POLICY_CAMS:
            F, _ = T3.FLUCT_FIELD(rgb.shape[:2], V, dep, sem, [int(seed), i])
            rgb = np.clip(np.rint(rgb.astype(np.float64) + F[:, :, None]), 0, 255).astype(np.uint8)
        out.append(rgb)
    return np.stack(out)


class Frames:
    def __init__(self, paths, seed, epoch=0, fixed=None):
        self.p, self.seed, self.epoch, self.fixed = (paths, seed, epoch, fixed)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        z = np.load(self.p[i])
        mode, V, s = self.fixed if self.fixed is not None else T3.draw(self.seed, self.epoch, i)
        return {
            "clear": make_imgs(z, "clear", 0.0, 0),
            "fog": make_imgs(z, mode, V, s),
            "info": str(z["info"]),
            "gkw": str(z["gkw"]),
            "can_bus": np.asarray(z["can_bus_used"], np.float64),
            "path": self.p[i],
        }


def _identity(x):
    return x


def to_input(imgs, info_s, gkw_s, can_bus, box_type):
    info = json.loads(info_s)
    gkw = json.loads(gkw_s)
    for c in info["cam_params"]:
        info["cam_params"][c]["l2c"] = np.asarray(info["cam_params"][c]["l2c"], float)
    img, metas, l2g_t, l2g_r, ts, cmd = UC.parse(
        {"rgb": {c: imgs[i] for i, c in enumerate(UC.CAMS)}}, info, 0, box_type, **gkw
    )
    metas[0]["can_bus"] = np.asarray(can_bus, np.float64).copy()
    return (img, metas)


def bev_direct(model, img, metas):
    feats = model.extract_img_feat(img=img)
    bev, _ = model.pts_bbox_head.get_bev_features(mlvl_feats=feats, img_metas=metas, prev_bev=None)
    if bev.shape[1] == model.bev_h * model.bev_w:
        bev = bev.permute(1, 0, 2)
    return bev


def e2e_check(model, paths, box_type, n=4, tol=0.001001):
    import torch

    sel, seen = ([], set())
    for p in paths:
        if os.path.basename(p) == "0000.npz" and scene_of(p) not in seen:
            sel.append(p)
            seen.add(scene_of(p))
        if len(sel) >= n:
            break
    if not sel:
        raise SystemExit("Frame 0 is missing from the input comparison")
    for attr in ("scene_token", "timestamp", "prev_bev"):
        if not hasattr(model, attr):
            setattr(model, attr, None)
    st0 = UC.snap(model)
    res = []
    for p in sel:
        UC.restore(model, st0)
        z = np.load(p)
        if int(z["k"]) != 0 or not bool(z["first"]):
            raise SystemExit(f"Expected frame 0 for the input comparison, got {p}")
        imgs = make_imgs(z, "clear", 0.0, 0)
        info = json.loads(str(z["info"]))
        gkw = json.loads(str(z["gkw"]))
        for c in info["cam_params"]:
            info["cam_params"][c]["l2c"] = np.asarray(info["cam_params"][c]["l2c"], float)
        img, metas, l2g_t, l2g_r, ts, cmd = UC.parse(
            {"rgb": {c: imgs[i] for i, c in enumerate(UC.CAMS)}}, info, 0, box_type, **gkw
        )
        model.prev_bev = None
        with torch.no_grad():
            trk, rp = UC.uniad_forward(model, img, metas, l2g_t, l2g_r, ts, cmd, first=True)
        traj = np.round(rp["sdc_traj"][0].detach().float().cpu().numpy().reshape(-1, 2)[:6], 3)
        run_dir = os.path.dirname(os.path.dirname(p))
        rec = next(
            (
                r
                for r in (
                    json.loads(l) for l in open(os.path.join(run_dir, "client_log.jsonl")) if l.strip()
                )
                if r.get("k") == 0
            )
        )
        dt = float(np.abs(traj.astype(np.float64) - np.asarray(rec["traj"], np.float64)).max())
        dc = float(
            np.abs(
                np.asarray(metas[0]["can_bus"], np.float64) - np.asarray(z["can_bus_used"], np.float64)
            ).max()
        )
        res.append({"run": os.path.basename(run_dir), "traj_maxdiff": dt, "can_bus_maxdiff": dc})
    print(f"Frame 0 comparison between the full forward pass and the recorded policy: {res}", flush=True)
    if any((r["traj_maxdiff"] > tol or r["can_bus_maxdiff"] > 1e-09 for r in res)):
        raise SystemExit("Reconstructed inputs differ from the inputs used in the closed-loop run")
    return res


def phash(model, keep):
    h = hashlib.sha256()
    for n, t in model.state_dict().items():
        if keep(n):
            h.update(n.encode())
            h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "data", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--config", default="projects/configs/stage2_e2e/base_e2e.py")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-05)
    ap.add_argument("--wd", type=float, default=0.0001)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fin = os.path.join(a.out, "uniad_ud_ft.pth")
    if os.path.exists(fin):
        raise SystemExit(f"Final checkpoint already exists at {fin}")
    import torch
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes as BOX

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    sys.path.insert(0, os.getcwd())
    cfg = Config.fromfile(a.config)
    if getattr(cfg, "plugin", False):
        importlib.import_module(cfg.plugin_dir.rstrip("/").replace("/", "."))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    def build():
        m = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        load_checkpoint(m, a.ckpt, map_location="cpu")
        return m.cuda().eval()

    teacher = build()
    student = build()
    sd0 = torch.load(a.ckpt, map_location="cpu")
    sd0 = sd0.get("state_dict", sd0)
    ck0 = {k[7:] if k.startswith("module.") else k for k in sd0}
    mk0 = set(teacher.state_dict().keys())
    del sd0
    orig_missing, orig_unexpected = (
        sorted((k for k in mk0 - ck0 if "num_batches_tracked" not in k)),
        sorted(ck0 - mk0),
    )
    print(
        f"Initial checkpoint has {len(orig_missing)} missing keys {orig_missing[:5]} and {len(orig_unexpected)} unexpected keys {orig_unexpected[:5]}",
        flush=True,
    )
    if orig_missing:
        raise SystemExit("The initial checkpoint omits model parameters that would retain their random initialization")
    for p in teacher.parameters():
        p.requires_grad = False
    for n, p in student.named_parameters():
        p.requires_grad = n.startswith(TRAINABLE)
    params = [p for p in student.parameters() if p.requires_grad]
    n_tr = sum((p.numel() for p in params))
    n_fr = sum((p.numel() for p in student.parameters() if not p.requires_grad))
    frz = lambda n: not n.startswith(TRAINABLE) or "running_" in n or "num_batches" in n
    tr_paths, va_paths = list_frames(a.data)
    all_tr = list(tr_paths)
    if a.max_train:
        tr_paths = tr_paths[: a.max_train]
    audit = {
        "n_train_frames": len(tr_paths),
        "n_val_frames": len(va_paths),
        "train_scenes": sorted({scene_of(p) for p in tr_paths}),
        "val_scenes": sorted({scene_of(p) for p in va_paths}),
        "trainable_params": n_tr,
        "frozen_params": n_fr,
        "args": vars(a),
        "fluct_src_sha": T3.FLUCT_SRC_SHA,
        "policy_cams": POLICY_CAMS,
        "orig_unexpected": orig_unexpected[:10],
        "student_frozen_hash_before": phash(student, frz),
        "teacher_hash_before": phash(teacher, lambda n: True),
    }
    print(json.dumps(audit, ensure_ascii=False), flush=True)

    def teacher_bev(b):
        img, metas = to_input(b["clear"], b["info"], b["gkw"], b["can_bus"], BOX)
        with torch.no_grad():
            return teacher.get_bevs(img, copy.deepcopy(metas), prev_bev=None)[0]

    chk = Frames(tr_paths[:: max(1, len(tr_paths) // 8)][:8], a.seed, fixed=("clear", 0.0, 0))
    dmax = 0.0
    with torch.no_grad():
        for i in range(len(chk)):
            b = chk[i]
            tb = teacher_bev(b)
            img, metas = to_input(b["clear"], b["info"], b["gkw"], b["can_bus"], BOX)
            sb = bev_direct(student, img, copy.deepcopy(metas))
            dmax = max(dmax, float((sb - tb).abs().max()))
    audit["clear_path_check_max_abs"] = dmax
    print(f"Input check on eight clear frames | maximum difference between student and teacher get_bevs features {dmax:.2e}", flush=True)
    if dmax > 0.001:
        raise SystemExit("Student features differ from the teacher output of get_bevs")
    audit["e2e_check"] = e2e_check(build(), all_tr, BOX)
    torch.cuda.empty_cache()
    CASES = (("clear", 0.0), ("S", 10.0), ("S", 20.0), ("L", 20.0))
    va_sub = va_paths[:: max(1, len(va_paths) // 48)][:48]

    def validate(tag):
        out = {}
        if not va_sub:
            return out
        with torch.no_grad():
            for mode, V in CASES:
                ds = Frames(va_sub, a.seed, fixed=(mode, V, 12345))
                l1 = []
                per = {}
                for i in range(len(ds)):
                    b = ds[i]
                    tb = teacher_bev(b)
                    img, metas = to_input(b["fog"], b["info"], b["gkw"], b["can_bus"], BOX)
                    sb = bev_direct(student, img, copy.deepcopy(metas))
                    l1.append(float((sb - tb).abs().mean()))
                    per.setdefault(scene_of(b["path"]), []).append(l1[-1])
                out[f"{mode}{(int(V) if V else '')}"] = {
                    "bev_l1": float(np.mean(l1)),
                    "n": len(l1),
                    "per_scene": {k: [float(np.mean(v)), len(v)] for k, v in sorted(per.items())},
                }
        print(f"Validation {tag}" + ";".join((f"{k} {v['bev_l1']:.4f}" for k, v in out.items())), flush=True)
        return out

    audit["val_before"] = validate("before training")
    n_grp = len(tr_paths) // a.accum
    n_use = n_grp * a.accum
    n_upd = n_grp * a.epochs
    if n_grp < 1:
        raise SystemExit("Too few training frames for a full batch")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_upd)
    named_tr = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    upd = 0
    audit["epochs"] = []
    audit["n_updates_planned"] = n_upd
    audit["samples_per_epoch"] = n_use
    for ep in range(a.epochs):
        ds = Frames(tr_paths, a.seed, epoch=ep)
        g = torch.Generator()
        g.manual_seed(a.seed * 1000 + ep)
        dl = torch.utils.data.DataLoader(
            ds, batch_size=None, shuffle=True, num_workers=a.workers, generator=g, collate_fn=_identity
        )
        t0 = time.time()
        losses = []
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(dl):
            if i >= n_use:
                break
            tb = teacher_bev(b)
            img, metas = to_input(b["fog"], b["info"], b["gkw"], b["can_bus"], BOX)
            sb = bev_direct(student, img, copy.deepcopy(metas))
            loss = torch.nn.functional.smooth_l1_loss(sb, tb, beta=1.0)
            (loss / a.accum).backward()
            losses.append(float(loss))
            if (i + 1) % a.accum == 0:
                if upd == 0:
                    gm = {}
                    for pfx in GRAD_PFX:
                        gs = [
                            p.grad.detach().norm()
                            for n, p in named_tr
                            if n.startswith(pfx) and p.grad is not None
                        ]
                        nm = sum((1 for n, p in named_tr if n.startswith(pfx)))
                        gm[pfx] = [float(torch.norm(torch.stack(gs))) if gs else 0.0, nm]
                    audit["first_update_grad_norms"] = gm
                    print(f"First update | gradient norm and parameter tensor count by module {gm}", flush=True)
                    if any((v[0] <= 0 or v[1] == 0 for v in gm.values())):
                        raise SystemExit("A module has no gradient or a parameter prefix matched no tensors")
                gn = float(
                    torch.norm(
                        torch.stack([p.grad.detach().norm() for p in params if p.grad is not None])
                    )
                )
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                upd += 1
                if upd % 25 == 0 or upd == 1:
                    rec = {
                        "update": upd,
                        "sample": i + 1,
                        "epoch": ep,
                        "loss": float(np.mean(losses[-a.accum :])),
                        "grad_norm": gn,
                        "lr": sched.get_last_lr()[0],
                        "sec": time.time() - t0,
                    }
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(
                        f"update {upd}/{n_upd} epoch {ep} loss {rec['loss']:.4f} gradient norm {gn:.3f} learning rate {rec['lr']:.2e} elapsed {rec['sec']:.0f} s",
                        flush=True,
                    )
        ev = validate(f"after epoch {ep}")
        audit["epochs"].append(
            {
                "epoch": ep,
                "train_loss_mean": float(np.mean(losses)) if losses else None,
                "val": ev,
                "seconds": time.time() - t0,
            }
        )
        torch.save(
            {k: v.detach().cpu() for k, v in student.state_dict().items() if k.startswith(TRAINABLE)},
            os.path.join(a.out, f"img_parts_ep{ep}.pth"),
        )
    audit["student_frozen_hash_after"] = phash(student, frz)
    audit["teacher_hash_after"] = phash(teacher, lambda n: True)
    if (
        audit["student_frozen_hash_after"] != audit["student_frozen_hash_before"]
        or audit["teacher_hash_after"] != audit["teacher_hash_before"]
    ):
        raise SystemExit("Frozen parameters or teacher weights changed during training")
    audit["n_updates_done"] = upd
    if upd != n_upd:
        raise SystemExit(f"Completed {upd} updates, expected {n_upd}")
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "meta": {"ud": "fog-consistency distillation", "base": a.ckpt},
        },
        fin,
    )
    m2 = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    ck = load_checkpoint(m2, fin, map_location="cpu")
    m2 = m2.cuda().eval()
    sd_keys = set(torch.load(fin, map_location="cpu")["state_dict"].keys())
    mk = set(m2.state_dict().keys())
    audit["reload_missing"] = sorted(mk - sd_keys)[:10]
    audit["reload_unexpected"] = sorted(sd_keys - mk)[:10]
    b = Frames((va_sub or tr_paths)[:1], a.seed, fixed=("S", 20.0, 1))[0]
    img, metas = to_input(b["fog"], b["info"], b["gkw"], b["can_bus"], BOX)
    with torch.no_grad():
        d = float(
            (bev_direct(student, img, copy.deepcopy(metas)) - bev_direct(m2, img, copy.deepcopy(metas)))
            .abs()
            .max()
        )
    audit["reload_bev_max_abs"] = d
    audit["final_sha256_16"] = hashlib.sha256(open(fin, "rb").read()).hexdigest()[:16]
    json.dump(
        audit, open(os.path.join(a.out, "audit.json"), "w"), ensure_ascii=False, indent=1, default=str
    )
    if audit["reload_missing"] or audit["reload_unexpected"] or d > 0.001:
        raise SystemExit("Checkpoint reload failed. See audit.json for discrepancies")
    print(
        f"Saved {fin} (SHA-256 prefix {audit['final_sha256_16']}) | reload check: {len(audit['reload_missing'])} missing keys, {len(audit['reload_unexpected'])} unexpected keys, maximum feature difference {d:.2e}",
        flush=True,
    )
    print("UD_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()

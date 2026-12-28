import argparse
import json
import os
import sys
import time
import traceback
import numpy as np

CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")


def main():
    ap = argparse.ArgumentParser()
    for k in ("replay", "scenario", "base", "camera", "kinematic", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--fog-v", type=float, default=0.0)
    ap.add_argument("--fog-model", default="S")
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--jpeg", type=int, default=75)
    ap.add_argument("--keep-ply", action="store_true")
    a = ap.parse_args()
    import gymnasium
    import hugsim_env
    from omegaconf import OmegaConf
    from PIL import Image
    import fog_hook

    def jpeg_rt(img):
        if not a.jpeg:
            return img
        import io

        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", **{} if a.jpeg == 75 else {"quality": a.jpeg})
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB")).copy()

    src = json.load(open(a.replay))
    L = src["log"]
    scenario = OmegaConf.load(a.scenario)
    kin = OmegaConf.load(a.kinematic)
    if a.dt:
        kin.dt = a.dt
    cfg = OmegaConf.merge(
        {"scenario": scenario},
        {"base": OmegaConf.load(a.base)},
        {"camera": OmegaConf.load(a.camera)},
        {"kinematic": kin},
    )
    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    cfg.update(OmegaConf.load(os.path.join(model_path, "cfg.yaml")))
    cfg.model_path = model_path
    out = a.out
    fr = os.path.join(out, "frames")
    os.makedirs(fr, exist_ok=True)
    V = a.fog_v if a.fog_v and a.fog_v > 0 else None
    rep = {
        "replay": a.replay,
        "scenario_same": OmegaConf.to_container(scenario) == src["scenario"],
        "fog_v": V,
        "fog_model": a.fog_model if V else None,
        "jpeg": a.jpeg,
        "n_log": len(L),
        "mismatch": [],
        "n_mis": 0,
        "outcome": None,
    }
    if (
        (V or None) != src.get("fog_v")
        or (a.fog_model if V else None) != src.get("fog_model")
        or a.jpeg != src.get("jpeg")
    ):
        rep["outcome"] = "config_differs"
        json.dump(rep, open(os.path.join(out, "rpy.json"), "w"))
        print("RPY_DONE outcome=config_differs", flush=True)
        return
    t_wall = time.time()
    env = gymnasium.make("hugsim_env/HUGSim-v0", cfg=cfg, output=out)
    rep["t_load"] = time.time() - t_wall
    try:
        obs, info = env.reset()
        t_run = time.time()
        for k in range(len(L)):
            if V is not None:
                for cam in list(obs["rgb"].keys()):
                    obs["rgb"][cam] = fog_hook.fog_image(
                        obs["rgb"][cam], obs["depth"][cam], obs["semantic"].get(cam), V, a.fog_model
                    )
            if a.jpeg:
                for cam in list(obs["rgb"].keys()):
                    obs["rgb"][cam] = jpeg_rt(obs["rgb"][cam])
            eb = info["ego_box"]
            got = {
                "k": k,
                "t": float(info["timestamp"]),
                "v": float(info["ego_velo"]),
                "steer": float(info["ego_steer"]),
                "x": float(eb[0]),
                "y": float(eb[1]),
                "yaw": float(eb[6]),
            }
            want = L[k]
            mis = {q: [got[q], want.get(q)] for q in got if got[q] != want.get(q)}
            if mis:
                rep["n_mis"] += 1
                rep["mismatch"].append(mis)
            np.savez_compressed(
                os.path.join(fr, f"f_{k:04d}.npz"),
                x=np.stack([np.ascontiguousarray(obs["rgb"][c]) for c in CAMS]),
                t=got["t"],
                k=k,
                v=got["v"],
                pose=np.array([got["x"], got["y"], got["yaw"]]),
            )
            if k % 10 == 0:
                Image.fromarray(obs["rgb"]["CAM_FRONT"]).save(
                    os.path.join(fr, f"{k:04d}.jpg"), quality=95
                )
            if "acc" not in want:
                break
            obs, _, terminated, _, info = env.step(
                {"acc": want["acc"], "steer_rate": want["steer_rate"]}
            )
        rep["outcome"] = "done"
        rep["t_run"] = time.time() - t_run
        rep["steps"] = k + 1
    except Exception as e:
        rep["outcome"] = "error"
        rep["error"] = f"{type(e).__name__}: {e}"
        rep["traceback"] = traceback.format_exc()
        print(rep["traceback"], flush=True)
    finally:
        if not a.keep_ply:
            for p in ("ground.ply", "scene.ply"):
                if os.path.exists(os.path.join(out, p)):
                    os.remove(os.path.join(out, p))
        with open(os.path.join(out, "rpy.json"), "w") as f:
            json.dump(rep, f)
    print(
        f"RPY_DONE outcome={rep['outcome']} steps={rep.get('steps')} n_mis={rep['n_mis']} scenario_same={rep['scenario_same']} load {rep.get('t_load', 0):.0f}s run {rep.get('t_run', 0):.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

import argparse
import json
import os
import pickle
import sys
import traceback
from collections import deque
import numpy as np

CAMS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")
DT = 0.1
NH = 16
NF = 4


def path_points(P, S, s_query):
    out = np.zeros((len(s_query), 2))
    for i, s in enumerate(s_query):
        if s >= S[-1]:
            d = (P[-1] - P[-2]) / max(np.linalg.norm(P[-1] - P[-2]), 1e-09)
            out[i] = P[-1] + d * (s - S[-1])
        elif s <= S[0]:
            d = (P[1] - P[0]) / max(np.linalg.norm(P[1] - P[0]), 1e-09)
            out[i] = P[0] + d * (s - S[0])
        else:
            out[i] = [np.interp(s, S, P[:, 0]), np.interp(s, S, P[:, 1])]
    return out


def arc_of(P, S, q):
    i0 = int(np.argmin(np.linalg.norm(P - q, axis=1)))
    best = (float(S[i0]), float(np.linalg.norm(P[i0] - q)))
    for i in (i0 - 1, i0):
        if i < 0 or i + 1 >= len(P):
            continue
        d = P[i + 1] - P[i]
        L = float(np.linalg.norm(d))
        u = float(np.clip(np.dot(q - P[i], d) / max(L * L, 1e-12), 0.0, 1.0))
        dist = float(np.linalg.norm(P[i] + u * d - q))
        if dist < best[1]:
            best = (float(S[i] + u * L), dist)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--path", default="")
    ap.add_argument("--dump-steps", default="3,8,13")
    ap.add_argument("--follow-from", type=int, default=3)
    a = ap.parse_args()
    steps = {int(q) for q in a.dump_steps.split(",") if q.strip()}
    dump_dir = os.path.join(a.output, "dump")
    os.makedirs(dump_dir, exist_ok=True)
    P = S = None
    if a.path:
        P = np.asarray(json.load(open(a.path)), float)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-06])
        P = P[keep]
        S = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    obs_pipe = os.path.join(a.output, "obs_pipe")
    plan_pipe = os.path.join(a.output, "plan_pipe")
    log = open(os.path.join(a.output, "client_log.jsonl"), "w")
    frames = {c: deque(maxlen=NF) for c in CAMS}
    k = 0
    n_dump = 0
    print(
        f"route dump client ready: speed {a.speed}, path {('provided with ' + str(len(P)) + ' points, length ' + format(S[-1], '.1f') + ' m' if P is not None else 'straight by default')}, dump steps {sorted(steps)}",
        flush=True,
    )
    while True:
        with open(obs_pipe, "rb") as pipe:
            raw = pickle.loads(pipe.read())
        if isinstance(raw, str) and raw == "Done":
            print("done", flush=True)
            break
        try:
            obs, info = raw
            t = float(info["timestamp"])
            eb = info["ego_box"]
            pose = (float(eb[0]), float(eb[1]), float(eb[6]))
            v = float(info["ego_velo"])
            for c in CAMS:
                frames[c].append(np.ascontiguousarray(obs["rgb"][c]))
            tau = 0.5 * np.arange(1, 7)
            rec = {"k": k, "t": t, "v": v, "x": pose[0], "y": pose[1], "yaw": pose[2], "kind": "cruise"}
            if P is None or k < a.follow_from:
                out = np.stack([np.zeros(6), a.speed * tau], 1)
            else:
                s0, off = arc_of(P, S, np.array(pose[:2]))
                tg = path_points(P, S, s0 + a.speed * tau)
                c, s = (np.cos(pose[2]), np.sin(pose[2]))
                dx, dy = (tg[:, 0] - pose[0], tg[:, 1] - pose[1])
                out = np.stack([-(-s * dx + c * dy), c * dx + s * dy], 1)
                rec["off"] = off
            if k in steps and len(frames[CAMS[0]]) == NF:
                x = np.stack([np.stack(list(frames[c])).transpose(0, 3, 1, 2) for c in CAMS])
                hx = np.stack(
                    [max(v, 0.0) * DT * np.arange(-(NH - 1), 1), np.zeros(NH), np.zeros(NH)], 1
                )
                hR = np.tile(np.eye(3), (NH, 1, 1))
                np.savez_compressed(
                    os.path.join(dump_dir, f"plan_{k:02d}.npz"),
                    x=x,
                    hx=hx,
                    hR=hR,
                    t=t,
                    k=k,
                    v=v,
                    pose=np.array(pose),
                    seed=0,
                )
                n_dump += 1
                rec["kind"] = "dump"
            log.write(json.dumps(rec) + "\n")
            log.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(out))
            if k % 10 == 0 or rec["kind"] == "dump":
                print(
                    f"step {k} t {t:.1f} v {v:.3f} x {pose[0]:.2f} y {pose[1]:.2f} {rec['kind']}",
                    flush=True,
                )
            k += 1
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            with open(plan_pipe, "wb") as pipe:
                pipe.write(pickle.dumps(None))
            break
    log.close()
    print(f"Saved {n_dump} snapshots", flush=True)


if __name__ == "__main__":
    main()

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p10_ops import gov4_init
from p20_ops import lead_v, is_cruise
from p46_ops import gov6_update

G8 = {
    "see_thr": 0.0,
    "see_m": 1,
    "see_n": 1,
    "hold_s": 2.0,
    "a_brake": 3.0,
    "a_rec": 1.0,
    "latch": 1,
    "veto_thr": 0.5,
    "lead": 0.7,
    "bias": 0.2,
    "v_rel": 2.3,
}


def veto_score(s0, s2, veto_thr):
    return min(s0, 0.0) - 1e-06 if s2 > veto_thr else s0


class G8Law:
    def __init__(
        self, venv, a_env, lead=G8["lead"], bias=G8["bias"], v_rel=G8["v_rel"], veto_thr=G8["veto_thr"]
    ):
        if not (
            venv > 0
            and 0.1 <= a_env <= 10.0
            and (0.0 <= lead <= 1.5)
            and (0.0 <= bias <= 1.0)
            and (0.0 <= v_rel <= 5.0)
        ):
            raise ValueError(f"Invalid control parameters {venv} {a_env} {lead} {bias} {v_rel}")
        self.venv, self.a_env, self.lead, self.bias, self.v_rel, self.veto_thr = (
            float(venv),
            float(a_env),
            float(lead),
            float(bias),
            float(v_rel),
            float(veto_thr),
        )
        self.st = None

    def step(self, t, v, s0=None, s2=None):
        if self.st is None:
            self.st = gov4_init(v, t, G8["see_n"])
            self.st["v_cmd"] = lead_v(v, self.venv, self.a_env, self.lead)
        if s0 is None:
            score = None
        elif s0 <= 0:
            score = float(s0)
        else:
            if s2 is None:
                raise ValueError("An in-lane detection requires a parked-car score")
            score = veto_score(float(s0), float(s2), self.veto_thr)
        self.st, onset = gov6_update(
            self.st,
            t,
            v,
            score,
            self.venv,
            1,
            G8["see_thr"],
            G8["see_m"],
            G8["see_n"],
            G8["hold_s"],
            G8["a_brake"],
            G8["a_rec"],
            G8["latch"],
            self.a_env,
            self.v_rel,
        )
        cruise = is_cruise(self.st, self.venv)
        v_cmd = float(self.st["v_cmd"])
        return {
            "v_cmd": v_cmd,
            "v_read": v_cmd + self.bias if cruise else v_cmd,
            "brk": bool(self.st["brk"]),
            "latched": bool(self.st["latched"]),
            "cruise": bool(cruise),
            "onset": bool(onset),
            "vetoed": bool(s0 is not None and float(s0) > 0 and float(s2) > self.veto_thr),
        }


def _replay_10b(d):
    import json

    cl = [json.loads(q) for q in open(os.path.join(d, "client_log.jsonl"))]
    req = next((c for c in cl if c.get("kind") == "request"))
    rows = [
        c
        for c in cl
        if c.get("kind") in ("warmup", "plan", "hold")
        and isinstance(c.get("gov"), dict)
        and ("v_cmd" in c["gov"])
    ]
    venv = float(req["v_env"]) if float(req.get("v_env", 0.0)) > 0 else float(rows[0]["v"])
    law = G8Law(
        venv,
        float(req["a_env"]),
        float(req["lead"]),
        float(req["bias"]),
        float(req.get("v_rel", 0.0)),
        float(req["veto_thr"]),
    )
    n = 0
    for c in rows:
        q = c["gov"].get("q")
        o = law.step(
            float(c["t"]), float(c["v"]), None if q is None else q[0][0], None if q is None else q[1][0]
        )
        g = c["gov"]
        n += 1
        if round(o["v_cmd"], 3) != g["v_cmd"] or o["brk"] != g["brk"] or o["latched"] != g["latched"]:
            return (c["k"], n)
        if "cruise" in g and o["cruise"] != g["cruise"]:
            return (c["k"], n)
    return (None, n)


if __name__ == "__main__":
    import glob

    root = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", "w2", "hugsim", "clp46"
        )
    )
    bad = []
    n_run = n_step = 0
    for d in sorted(glob.glob(os.path.join(root, "scene-*_g8"))):
        if not os.path.exists(os.path.join(d, "run.json")):
            continue
        k, n = _replay_10b(d)
        n_run += 1
        n_step += n
        if k is not None:
            bad.append((os.path.basename(d), k))
    assert n_run > 0, "No matching safety layer runs found"
    for vr, expect_latched in ((2.3, True), (0.0, False)):
        law = G8Law(4.2234, 1.0, v_rel=vr)
        t = 0.0
        v = 4.2234
        law.step(t, v, 1.0, 0.0)
        for i in range(1, 60):
            t = round(t + 0.1, 6)
            v = max(0.0, 1.5 - 0.05 * i) if t >= 2.0 else v
            o = law.step(t, v, -1.0, 0.0)
        assert o["latched"] is expect_latched, (vr, o)
    print(
        f"Alpamayo 1.5 control replay | {n_run} runs, {n_step} steps, {len(bad)} mismatches {bad[:5]} | brake hold and release checks passed"
    )
    sys.exit(1 if bad else 0)

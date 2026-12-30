"""Locate first contacts relative to the observer report on each qualifying approach."""

import json
import numpy as np

from . import alert as a


def first_tick(path, position, length):
    """Return the first time index at which a bumper gap vanishes."""
    remaining = np.full(len(path[0][0]), -1, int)
    for i, (x, _) in enumerate(path, 1):
        gap = (x[:, :-1] - length - x[:, 1:]).min(axis=1)
        nearest = np.minimum(position[i] - length - x[:, 0], gap)
        remaining[(remaining == -1) & (nearest <= 1e-10)] = i
    return remaining


def classify(tick, early, onset):
    late = tick > 0
    pre = late & (tick <= onset)
    new = late & ~early
    prevented = early & ~late
    if not (tick.shape == early.shape and onset >= 0 and not np.any(tick == 0)):
        raise ValueError("Invalid event times")
    return pre, new, prevented


def evaluate(r, obs):
    p = a.pt
    sim = p.ba.b.simulator()
    vis = int(r["fog"][-2:])
    k = a.step("report_time", obs["report"])
    if k is None or k < 1:
        raise ValueError("This analysis needs a first report after the start")
    fp, law, x, u = p.population(0, vis)
    cap = p.ba.parameters(fp, vis, "ten")["v0"]
    speeds = np.r_[r["v"], r["final_speed"], 0.0]
    plan = sim.S.leader_track(np.arange(len(speeds)) * 0.1, speeds)
    contact, near, log = a.integrate(plan, fp, law, x, u, cap, k, True)
    if (
        a.bt.encode(contact) != obs["report_time"]["any_contact"]
        or a.bt.encode(near) != obs["report_time"]["immediate"]
    ):
        raise ValueError("Report timing differs from the matching pair")
    tick = first_tick(log, plan[2], law["L"])
    if not np.array_equal(tick > 0, contact):
        raise ValueError("Positions do not match contacts")
    start = a.bt.decode(obs["start"]["any_contact"])
    pre, new, back = classify(tick, start, k)
    end = max(k, 41)
    cut = tuple(z[: end + 1] for z in plan)
    trails = {}
    for name in ("none", "start", "1s", "2s"):
        _, _, trails[name] = a.integrate(cut, fp, law, x, u, cap, a.step(name, r["report"]), True)
    for name, path in [("report_time", log), ("1s", trails["1s"]), ("2s", trails["2s"])]:
        at = a.step(name, r["report"])
        for i in range(at):
            for p, q in zip(path[i], trails["none"][i]):
                if not np.array_equal(p, q):
                    raise ValueError("Advice changed the trajectory before activation")
    native = first_tick(trails["none"][:k], plan[2], law["L"])
    if not np.array_equal(native, np.where(pre, tick, -1)):
        raise ValueError("Event before the report changed")

    def compare(mode, when):
        xy, vel = trails[mode][when - 1]
        return vel[:, 0], plan[2][when] - law["L"] - xy[:, 0]

    active = ~pre & (first_tick(trails["start"][:k], plan[2], law["L"]) < 0)
    v0, d0 = compare("start", k)
    vr, dr = compare("none", k)
    return dict(
        tick=tick,
        eligible=new,
        early=pre,
        reversed=back,
        after=(tick[new & ~pre] - k) / 20,
        snapshots=np.column_stack([v0, vr, d0, dr])[active],
        responses=[
            int(np.sum(np.abs(compare("start", i)[0] - compare(name, i)[0]) > 1e-8))
            for i, name in [(20, "1s"), (40, "2s")]
        ],
        swaps=[
            [
                int(np.sum(start & ~a.bt.decode(obs[name]["any_contact"]))),
                int(np.sum(~start & a.bt.decode(obs[name]["any_contact"]))),
            ]
            for name in ("1s", "2s")
        ],
    )


def summary(sequence):
    z = [r for _, r in sequence]
    if not z:
        raise ValueError("No qualifying stops")
    snap = np.concatenate([o["snapshots"] for o in z])
    delays = np.concatenate([o["after"] for o in z])
    return dict(
        stops=len(z),
        new=sum(int(o["eligible"].sum()) for o in z),
        pre=sum(int((o["eligible"] & o["early"]).sum()) for o in z),
        reversed=sum(int(o["reversed"].sum()) for o in z),
        delay=float(np.median(delays)) if len(delays) else None,
        n_common=len(snap),
        first_speed_and_gap=snap.mean(axis=0).tolist(),
        speed_changes=np.sum([o["responses"] for o in z], axis=0).tolist(),
        swaps=np.sum([o["swaps"] for o in z], axis=0).tolist(),
    )


def analyze(records, obs, model):
    saved = a.ff.to_index(obs)
    if len(saved) != 80:
        raise ValueError("Expected 80 approaches per policy")
    for r in a.pt.runs(records, model):
        value = saved[tuple(r[k] for k in a.ff.FIELDS)]
        if value["report"] != r["report"] or ("start" in value) != a.pt.ba.b.accepted(r):
            raise ValueError("Unexpected report or stop")
        if "start" in value:
            yield r, evaluate(r, value)


if __name__ == "__main__":
    data = a.co.read()
    watch = a.read()
    results = []
    for model in a.co.POLICIES:
        subset = [r for r in watch if r["batch"] == 0 and r["policy"] == model]
        results.extend(analyze(data, subset, model))
    print(json.dumps(summary(results), indent=2))
    for v in a.pt.VIS:
        print(v, json.dumps(summary([(r, e) for r, e in results if int(r["fog"][-2:]) == v])))

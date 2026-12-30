"""Where does the first impact occur when a line of drivers slows down?

Run python -m fogspeed.advice_reach. Append --simulate to repeat the drives
from each recorded approach and the five original driver samples.
"""

from argparse import ArgumentParser
import gzip
from itertools import product
import json
import numpy as np
from . import participation as p

FILE = p.co.RESULTS / "advice_reach.jsonl.gz"
STEPS = (4, 5, 6)


def change(fp, vis, k):
    if k not in STEPS:
        raise ValueError("Expected four, five or six drivers")
    q = fp["v0"].copy()
    if q.shape != (200, 10):
        raise ValueError("Expected 200 platoons with ten drivers each")
    q[:, :k] = np.minimum(q[:, :k], p.ba.b.limit(vis, 10))
    return dict(fp, v0=q)


def trial(r, j):
    data = {k: r[k] for k in p.ff.FIELDS}
    if r["arm"] != "tight":
        raise ValueError("Incorrect control")
    data["batch"] = j
    if not p.ba.b.accepted(r):
        return data
    vis = int(r["fog"].strip("SLF"))
    fp, law, x, v = p.population(j, vis)
    sim = p.ba.b.simulator()
    s = r["v"] + [r["final_speed"]]
    if s[-1] > 0:
        s.append(0.0)
    track = sim.S.leader_track(0.1 * np.arange(len(s)), s)
    for k in STEPS:
        new = change(fp, vis, k)
        state = sim.D.simulate(track, new, idm=law, x_init=x.copy(), v_init=v.copy(), model="idm")
        if sim.D.init_state_mismatch(state["init_aware"], x, track, new["rvis"], law["L"]):
            raise ValueError("Mismatch at first step")
        data[str(k)] = p.encode(state)
    return data


def transition(left, right):
    """Partition all pairs by their first contact, including ties and no contact."""
    if left.shape != right.shape or np.any((left < 0) | (left > 11) | (right < 0) | (right > 11)):
        raise ValueError("Invalid first-contact positions")
    return np.bincount(12 * left.astype(int) + right, minlength=144).reshape(12, 12)


def summarize(pairs):
    plots = np.zeros((2, 12, 12), int)
    n = 0
    different = np.zeros(3, int)
    for r, ref in pairs:
        if any(r[k] != ref[k] for k in p.FIELDS):
            raise ValueError("Unmatched platoon")
        stop = "10" in ref
        if set(r) - set(p.FIELDS) != ({"4", "5", "6"} if stop else set()):
            raise ValueError("The stopping criterion differs")
        if not stop:
            continue
        n += 1
        if r["batch"] == 0 and r["5"] != ref["front"]:
            raise ValueError("Front five disagree")
        orig = p.decode(ref["10"])[1]
        pos = []
        for i, k in enumerate(STEPS):
            where, near = p.decode(r[str(k)])
            pos.append(where)
            different[i] += (near != orig).sum()
        for i in range(2):
            plots[i] += transition(pos[i], pos[i + 1])
    if not np.all(plots.sum((1, 2)) == n * 200):
        raise ValueError("First-contact count")
    counts = [plots[0].sum(1), plots[1].sum(1), plots[1].sum(0)]
    return dict(
        drives=len(pairs),
        stops=n,
        positions=[x.tolist() for x in counts],
        no_contact=[int(a[0]) for a in counts],
        sixth=[int(a[6]) for a in counts],
        boundary=[int(a[k + 1]) for a, k in zip(counts, STEPS)],
        different=different.tolist(),
        transitions=plots.tolist(),
    )


def batch_info(rows, reference, models):
    ready = p.ff.to_index(rows)
    ref = p.ff.to_index(reference)
    keys = set(product(models, ["st"], p.co.NUSCENES, p.co.STOP, "HJ", ["tight"]))
    if len({r["batch"] for r in rows}) != 1 or set(ready) != keys or set(ref) != keys:
        raise ValueError("Incomplete driving cases")
    pairs = [(r, ref[key]) for key, r in ready.items()]
    result = {}
    for v in p.VIS:
        block = [z for z in pairs if int(z[0]["fog"].lstrip("SLF")) == v]
        overview = summarize(block)
        by_policy = {m: summarize([z for z in block if z[0]["policy"] == m]) for m in models}
        by_scene = {s: summarize([z for z in block if z[0]["street"] == s]) for s in p.co.NUSCENES}
        for group in (by_policy, by_scene):
            for name in ("positions", "transitions", "different"):
                if not np.array_equal(sum(np.array(z[name]) for z in group.values()), overview[name]):
                    raise ValueError("Unmatched groups")
        result[str(v)] = dict(total=overview, policies=by_policy, scenes=by_scene)
    return result


def read():
    with gzip.open(FILE, "rt", encoding="utf8") as f:
        return [json.loads(t) for t in f]


def report(rows):
    ref = p.read()
    if len(rows) != len(ref) or len(rows) != 1600:
        raise ValueError("Expected five samples of 320 approaches")
    return {
        str(j): batch_info(
            [a for a in rows if a["batch"] == j], [a for a in ref if a["batch"] == j], p.co.POLICIES
        )
        for j in p.BATCHES
    }


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()
    data = read()
    summary = report(data)
    if args.simulate:
        source = p.co.read()
        for j in p.BATCHES:
            expected = p.ff.to_index(r for r in data if r["batch"] == j)
            copies = p.ff.to_index(trial(r, j) for m in p.co.POLICIES for r in p.runs(source, m))
            if expected != copies:
                raise ValueError("Platoon mismatch")
    print(json.dumps({j: {v: q["total"] for v, q in s.items()} for j, s in summary.items()}, indent=2))

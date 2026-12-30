"""Where do followers travel farther at equal overall progress?

Fit the original three mixtures once per dataset. Keep the same probabilities
when separating fog conditions, policies, recording groups and platoons.
"""

from collections import Counter
import json
import numpy as np

from . import report_signal as signal

pr, fixed, co = signal.original, signal.fixed, signal.limits.co
N = signal.N
VIS = (10, 20, 40)
SEED = 2026123007
FAMILIES = {"fixed": fixed.OPTIONS, "update": pr.CANDIDATES, "preset": signal.OPTIONS}
ORDER = ("visibility", "single", *FAMILIES)


def paired(source, records, changes, updates, models):
    """Use only matched recordings. Keep unsuccessful stops in the denominator."""
    archive = pr.archived(source)
    truth = [row for m in models for row in pr.runs(source, m, records)]
    key = signal.transfer.key
    index = {key(r): r for r in truth}
    n = 80 if source == "nuScenes" else 55
    if len(index) != n * len(models) or len(index) != len(truth):
        raise ValueError("Repeated or missing approach")
    q = [r for r in updates if r["source"] == source and r["policy"] in models]
    u = {key(r): r for r in q}
    if set(u) != set(index) or len(q) != len(index):
        raise ValueError("Incomplete visibility updates")
    groups = {k: {} for k in u}
    for r in changes:
        if r["source"] != source or r["policy"] not in models:
            continue
        k = key(r)
        if k not in groups or r["after"] in groups[k]:
            raise ValueError("Missing or repeated signal")
        signal.check(r, index[k], u[k], archive)
        groups[k][r["after"]] = r
    out = []
    short = []
    for k, r in index.items():
        if set(groups[k]) != set(signal.FINAL):
            raise ValueError("Incomplete preset choices")
        pr.validate(u[k], r, archive)
        values = None
        if co.accepted(r):
            updates_at_report = pr.sample(u[k], archive)[0]
            preset, short_travel = signal.sample(groups[k], archive)
            short.append((r, dict(zip((*signal.OPTIONS, "ten"), short_travel, strict=True))))
            values = dict(zip((*signal.OPTIONS, "ten"), preset.transpose(1, 0, 2), strict=True))
            for name, arr in zip(
                (*pr.CANDIDATES, "ten"), updates_at_report.transpose(1, 0, 2), strict=True
            ):
                if name in values and not np.array_equal(values[name], arr):
                    raise ValueError("Common controls changed")
                values[name] = arr
            if any(v.shape != (N, 2) or not np.isfinite(v).all() for v in values.values()):
                raise ValueError("Incomplete or nonfinite platoon values")
        out.append((r, values))
    return out, short


def before_contact(short, weights):
    """Keep the eight-second weights and measure the same rules after four seconds."""
    answer = {}
    for vis in VIS:
        samples = [t for r, t in short if int(r["fog"][-2:]) == vis]
        if not samples:
            raise ValueError("Missing visibility group")
        target = np.mean([s["ten"] for s in samples])
        preset = np.mean([sum(s[k] * p for k, p in weights.items()) for s in samples])
        answer[str(vis)] = dict(visibility=float(target), preset=float(preset), stops=len(samples))
    return answer


def fit(rows):
    """Fit on the complete dataset, retaining the original ordering for ties."""
    answers = {}
    for family, names in FAMILIES.items():
        point = np.zeros((len(names) + 1, 2))
        stops = 0
        for r, z in rows:
            if z is not None:
                stops += 1
                point += np.stack([z[k].sum(0) for k in (*names, "ten")])
        if not stops:
            raise ValueError("No qualifying stops for fitting")
        point /= N * np.array([stops, len(rows)])
        point[:, 1] *= 100.0
        mix = pr.optimum(point, None, names, 0)
        if mix is None:
            raise ValueError("No admissible mixture")
        answers[family] = mix["weights"]
    return answers


def combine(mixes, values):
    """Report the expectation over random rule selection for each platoon."""
    if values is None:
        return None
    weights = {"visibility": {"ten": 1.0}, "single": {"20_to_10": 1.0}, **mixes}
    results = []
    for name in ORDER:
        w = weights[name]
        if not w or min(w.values()) < 0 or abs(sum(w.values()) - 1) > 1.0e-12:
            raise ValueError("Invalid rule probabilities")
        results.append(sum(p * values[k] for k, p in w.items()))
    return np.stack(results, axis=1)


def estimates(pairs):
    """Success counts all approaches; contacts and travel count qualifying stops."""
    total = len(pairs) * N
    values = [v for _, v in pairs if v is not None]
    replays = len(values) * N
    result = dict(pairs=total, replays=replays)
    if not replays:
        return result
    for name, (m, s) in zip(ORDER, np.sum(values, axis=(0, 1)), strict=True):
        result[name] = dict(
            meters=float(m / replays),
            successes=float(s),
            contacts=float(replays - s),
            success_percent=float(100 * s / total),
        )
    return result


def split(pairs):
    by = {"all": estimates(pairs)}
    for vis in VIS:
        rows = [(r, z) for r, z in pairs if int(r["fog"][-2:]) == vis]
        by[str(vis)] = estimates(rows)
    for k in ("pairs", "replays"):
        if sum(by[str(v)][k] for v in VIS) != by["all"][k]:
            raise ValueError("Incomplete visibility partition")
    return by


def sampled(rows, units, draws):
    """Resample linked road groups and whole platoons for fixed probabilities."""
    rng = np.random.default_rng(SEED)
    g = len(units)
    groups = rng.multinomial(g, np.full(g, 1 / g), size=draws)
    teams = rng.multinomial(N, np.full(N, 1 / N), size=draws).astype(float)
    labels = {s: j for j, streets in enumerate(units) for s in streets}
    answer = {}
    for vis in VIS:
        data = np.zeros((g, N, len(ORDER), 2))
        counts = np.zeros((g, 2))
        for r, z in rows:
            if int(r["fog"][-2:]) != vis:
                continue
            i = labels[r["street"]]
            counts[i, 1] += 1
            if z is not None:
                counts[i, 0] += 1
                data[i] += z
        a = fixed.estimates(data, counts, groups, teams)
        if len(a) != draws:
            raise ValueError("A resample has no qualifying stops")
        answer[str(vis)] = {
            k: np.percentile(a[:, 0] - a[:, j], [2.5, 97.5], axis=0).T.tolist()
            for j, k in enumerate(ORDER)
            if j
        }
    return answer


def report(draws=10000):
    models = co.POLICIES
    records, changes, updates = co.read(), signal.read(), pr.read()
    out = {}
    for source in pr.DATASETS:
        paired_rows, short = paired(source, records, changes, updates, models)
        weights = fit(paired_rows)
        rows = [(r, combine(weights, v)) for r, v in paired_rows]
        primary = source == "nuScenes"
        expected = {10: 20, 20: 40, 40: 20} if primary else {10: 11, 20: 22, 40: 22}
        by = {}
        for m in models:
            selected = [(r, z) for r, z in rows if r["policy"] == m]
            if Counter(int(r["fog"][-2:]) for r, z in selected) != expected:
                raise ValueError("Unbalanced approach counts")
            by[m] = split(selected)
        units = fixed.roads.units(co.NUSCENES, "log")[0] if primary else fixed.roads.SESSIONS
        units_out = [split([(r, z) for r, z in rows if r["street"] in u]) for u in units]
        out[source] = dict(weights=weights, overall=split(rows), policies=by, groups=units_out)
        out[source]["four_seconds"] = before_contact(short, weights["preset"])
        if primary and draws:
            out[source]["intervals"] = sampled(rows, units, draws)
    return out


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))

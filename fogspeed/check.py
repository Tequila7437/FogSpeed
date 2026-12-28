"""Check each held-out command against recorded observer inputs and outcomes."""

from collections import Counter

from .attribution import read_csv
from .control import SafetyLayer
from .records import runs


def replay():
    passes = {r.id: r for r in runs() if r.suite == "held" and r.arm == "layer"}
    layers = {k: SafetyLayer(r.visibility, rounded=True) for k, r in passes.items()}
    times = {k: r.times() for k, r in passes.items()}
    consumed = Counter()
    for row in read_csv("commands"):
        i = row["id"]
        k = int(row["step"])
        if i not in passes or k != consumed[i] or k >= len(passes[i].speed):
            raise ValueError(f"Unexpected input at run {i}, step {k}")
        lane, parked = (float(row[key]) if row[key] else None for key in ("lane", "parked"))
        cmd = layers[i].step(next(times[i]), passes[i].speed[k], lane, parked)
        got = round(cmd.speed, 3), cmd.braking, cmd.latched
        want = float(row["command"]), int(row["braking"]), int(row["latched"])
        if got != want:
            raise ValueError(f"Command mismatch at run {i}, step {k}: {got} vs {want}")
        consumed[i] += 1
    if len(passes) != 180 or consumed != {k: len(v.speed) for k, v in passes.items()}:
        raise ValueError("Incomplete command replay")
    return len(passes), sum(consumed.values())


if __name__ == "__main__":
    count, steps = replay()
    print(f"Verified {steps:,} command speeds, brake flags and latches in {count} held-out runs.")

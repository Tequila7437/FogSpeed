"""Separate action before capture from a shorter processing delay.

All contrasts preserve platoon identities. Intervals apply to a single
comparison at a specified point, not to selection of a time on the curve.
"""

import json
import numpy as np

from . import timing_curve as c


def changes(ok, boot, deleted, ref):
    previous = ok[:, [ref]]
    steps = boot - boot[:, [ref]]
    checks = deleted - deleted[:, [ref]]
    wins = (ok & ~previous).sum(axis=(0, 2))
    losses = (~ok & previous).sum(axis=(0, 2))
    delta = 100.0 * (wins - losses) / (len(ok) * c.N)
    return dict(
        difference=delta.tolist(),
        win=wins.tolist(),
        loss=losses.tolist(),
        ci=c.series(steps),
        omit=checks.T.tolist(),
    )


def report(rows):
    data = c.matrices(rows, c.match(rows))
    groups = dict(c.sections(rows))
    output = dict(seconds=(c.TIMES / c.a.STEP).tolist())
    for key in ("main", "calibrated", "S10", "LF10"):
        indices = groups[key]
        ok = data["ok"][0, indices]
        flags = ok.sum(axis=(0, 2))
        sample, omit = c.resample([rows[i] for i in indices], ok)
        q = dict(pairs=c.N * len(indices), success=flags.tolist())
        for name, ref in (("start", 0), ("capture", c.INDEX[0]), ("report", c.INDEX[14])):
            values = changes(ok, sample, omit, ref)
            if not np.array_equal(np.subtract(values["win"], values["loss"]), flags - flags[ref]):
                raise ValueError("Paired changes do not reproduce both margins")
            q[name] = values
        output[key] = q
    return output


if __name__ == "__main__":
    print(json.dumps(report(c.a.read()), allow_nan=False, indent=2))

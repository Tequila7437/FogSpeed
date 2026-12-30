"""Count unique simulated followers in the stopping-margin analysis."""

import json
import numpy as np
from . import margin as m


def count(unsafe, contact):
    if unsafe.shape != contact.shape or unsafe.ndim != 2 or unsafe.dtype != bool or contact.dtype != bool:
        raise ValueError("Expected two matrices of binary indicators")

    def values(mask, hit):
        return dict(
            total=int(mask.size),
            short=int(mask.sum()),
            first=int(hit.sum()),
            overlap=int((mask & hit).sum()),
        )

    result = values(unsafe, contact)
    result["next"] = int((contact & np.roll(unsafe, -1, axis=1)).sum())
    result["platoons"] = values(unsafe.any(1), contact.any(1))
    return result


def compare(rows, v, mode):
    members = []
    marks = []
    for j in m.nd.BATCHES:
        p = m.tv.ba.parameters(m.nd.drivers(j, v)[0], v, mode)
        risk = m.short(p)
        touch = np.zeros_like(risk)
        selected = 0
        for record in rows:
            if record["batch"] != j or int(record["fog"].strip("SLF")) != v or mode not in record:
                continue
            selected += 1
            for a, _, i, _ in record[mode]:
                if not 1 <= i <= touch.shape[1]:
                    raise ValueError("Simultaneous contacts need separate treatment")
                touch[a, i - 1] = True
        if not selected:
            raise ValueError("No qualifying approaches")
        members.append(risk)
        marks.append(touch)
    return count(np.vstack(members), np.vstack(marks))


def report(rows):
    ref = m.nd.read()
    for j in m.nd.BATCHES:
        m.validate(rows, ref, j)
    return {s: {v: compare(rows, v, s) for v in m.tv.VIS} for s in m.tv.RULES}


if __name__ == "__main__":
    print(json.dumps(report(m.read()), indent=2))

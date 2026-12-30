"""Count first contacts by position and track each platoon across approaches."""

import sys
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import advice_reach as a
from visuals.traffic_panel import NAMES


def unique(five, six):
    """Count a set of ten drivers once, retaining ties and mixed outcomes."""
    if five.ndim != 2 or five.shape != six.shape or len(five) == 0:
        raise ValueError("Expected paired approach and platoon matrices")
    if np.any((five < 0) | (five > 11) | (six < 0) | (six > 11)):
        raise ValueError("Positions must include the no-contact and tied outcomes")
    selected = five == 6
    had = selected.any(0)
    all_drives = selected.all(0)
    further = had & ((~selected) | ((six >= 7) & (six <= 10))).all(0)
    clear = had & ((~selected) | (six == 0)).all(0)
    return dict(
        eligible=int(had.sum()),
        every=int(all_drives.sum()),
        further=int(further.sum()),
        clear=int(clear.sum()),
        other=int((had & ~(further | clear)).sum()),
    )


def changed(rows):
    out = {}
    for j in a.p.BATCHES:
        group = [z for z in rows if z["fog"] == "S10" and z["batch"] == j and "5" in z]
        if not group:
            raise ValueError("Missing qualifying stop at ten metres")
        arrays = [np.stack([a.p.decode(z[k])[0] for z in group]) for k in ("5", "6")]
        if arrays[0].shape[1] != 200:
            raise ValueError("Expected 200 platoons")
        out[j] = dict(stops=len(group), **unique(*arrays))
    return out


def panel():
    sample = [z for z in a.read() if z["batch"] == 0]
    reference = [z for z in a.p.read() if z["batch"] == 0]
    z0 = a.batch_info(sample, reference, a.p.co.POLICIES)
    scores = a.p.ff.to_index(reference)
    values = {}
    for code, name in [*NAMES.items(), ("all", "All policies")]:
        keep = [z for z in sample if code == "all" or z["policy"] == code]
        values[name] = {}
        for fog in (*a.p.co.STOP, "all"):
            rows = [z for z in keep if fog == "all" or z["fog"] == fog]
            valid = [(z, scores[tuple(z[k] for k in a.p.ff.FIELDS)]) for z in rows if "5" in z]
            stats = {}
            for k, source, field in (
                ("0", 1, "0"),
                ("4", 0, "4"),
                ("5", 0, "5"),
                ("6", 0, "6"),
                ("10", 1, "10"),
            ):
                pairs = [a.p.decode(z[source][field]) for z in valid]
                x = np.bincount([int(i) for pos, _ in pairs for i in pos], minlength=12)
                if x.sum() != 200 * len(valid):
                    raise ValueError("Incorrect position count")
                stats[k] = dict(positions=x.tolist(), near=sum(int((~t).sum()) for _, t in pairs))
            values[name][fog] = dict(n=len(rows) * 200, stops=len(valid), levels=stats)
        for v, fogs in (("10", ("S10",)), ("20", ("S20", "LF20")), ("40", ("LF40",))):
            fixed = z0[v]["total"] if code == "all" else z0[v]["policies"][code]
            for i, k in enumerate(("4", "5", "6")):
                count = sum(np.asarray(values[name][f]["levels"][k]["positions"]) for f in fogs)
                if count.tolist() != fixed["positions"][i]:
                    raise ValueError("Position counts disagree")
        for k in ("0", "4", "5", "6", "10"):
            group = values[name]
            expected = sum(np.asarray(group[f]["levels"][k]["positions"]) for f in a.p.co.STOP)
            if expected.tolist() != group["all"]["levels"][k]["positions"]:
                raise ValueError("Combined distribution differs")
    return values


if __name__ == "__main__":
    print(changed(a.read()))
    print(panel()["All policies"]["S10"])

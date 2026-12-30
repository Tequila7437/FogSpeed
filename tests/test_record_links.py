"""Trace each row in the two smaller datasets to a unique drive in the cohort."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import benchmark, cohort, warnings


def key(row):
    return tuple(row[k] for k in ("policy", "phase", "street", "kind", "fog", "seed", "arm"))


def compare_warnings(rows, original):
    names = {"layer": "g8", "original": "orig", "low20": "low", "high20": "high", "high40": "higher"}
    phases = {arm: g for g in ("cross", "react", "delay", "report", "bias") for arm in cohort.COMMON[g]}
    used = set()
    for w in original:
        arm = names.get(w["arm"], w["arm"])
        ident = ("alpamayo", phases[arm], w["street"], w["kind"], w["fog"], w["seed"], arm)
        if ident in used:
            raise ValueError("Duplicate warning record")
        used.add(ident)
        row = rows[ident]
        if w["outcome"] != row["outcome"] or w["v"] != row["v"] + [row["final_speed"]]:
            raise ValueError(f"Speed or outcome mismatch in {ident}")
        if w["kind"] == "st":
            for f in ("gap", "signed", "min_signed", "report", "report_gap", "first", "all"):
                if w[f] != row[{"first": "first_free", "all": "all_free"}.get(f, f)]:
                    raise ValueError(f"{f} mismatch in {ident}")
    return len(used)


def compare_benchmark(rows, original):
    used = set()
    for b in original:
        arm = {"l0": "orig", "lr": "fixed"}.get(b["arm"], b["arm"])
        ident = (b["policy"], b["stage"], b["street"], "nl", b["fog"], "A", arm)
        if ident in used:
            raise ValueError("Duplicate benchmark record")
        used.add(ident)
        for field in ("outcome", "v", "final_speed"):
            if rows[ident][field] != b[field]:
                raise ValueError(f"{field} mismatch in {ident}")
    return len(used)


class Links(unittest.TestCase):
    def test_inconsistent_rows(self):
        q = dict(
            policy="uniad",
            stage="fix",
            street="example",
            fog="S20",
            arm="lr",
            v=[10.0, 9.0],
            outcome="timeout",
            final_speed=8.0,
        )
        r = dict(q, arm="fixed", phase="fix", kind="nl", seed="A")
        index = {key(r): r}
        self.assertEqual(compare_benchmark(index, [q]), 1)
        self.assertRaises(ValueError, compare_benchmark, index, [q, q])
        self.assertRaises(ValueError, compare_benchmark, index, [dict(q, v=[10.0])])
        t = dict(
            r,
            policy="alpamayo",
            phase="report",
            arm="late2",
            kind="st",
            seed="H",
            gap=2.0,
            signed=2.0,
            min_signed=1.0,
            report=1,
            report_gap=4.0,
            first_free=36,
            all_free=7,
        )
        index = {key(t): t}
        warn = dict(t, v=[10.0, 9.0, 8.0], first=36, all=7)
        self.assertEqual(compare_warnings(index, [warn]), 1)
        self.assertRaises(ValueError, compare_warnings, index, [dict(warn, first=37)])
        self.assertRaises(ValueError, compare_warnings, index, [dict(warn, report=0)])
        self.assertRaises(ValueError, compare_warnings, index, [dict(warn, v=[10.0, 8.0, 8.0])])

    def test_published_rows(self):
        rows = cohort.read()
        index = {key(r): r for r in rows}
        self.assertEqual(len(rows), len(index))
        self.assertEqual(len(index), 15244)
        self.assertEqual(compare_warnings(index, warnings.read()), 1410)
        self.assertEqual(compare_benchmark(index, benchmark.read()), 708)


if __name__ == "__main__":
    unittest.main()

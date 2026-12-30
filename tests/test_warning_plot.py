"""The bar heights must form mutually exclusive trial outcomes."""

import importlib.util
from pathlib import Path
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install the plotting requirements")
class Cases(unittest.TestCase):
    def test_exclusive(self):
        from visuals.warning import split

        r = dict(outcome="stopped", first=183, signed=0.2, gap=1.0)
        self.assertEqual(split(r), (183, 17, 0, 0))
        self.assertEqual(split(dict(r, first=0, outcome="collision_lead")), (0, 0, 0, 200))
        self.assertEqual(split(dict(r, first=0, outcome="off_route")), (0, 0, 200, 0))
        self.assertEqual(split(dict(r, first=0, signed=-2.0)), (0, 0, 200, 0))
        self.assertRaises(ValueError, split, dict(r, gap=0.1))

    def test_misalignment(self):
        from visuals import warning

        fig = warning.plt.figure()
        try:
            fig.add_axes([0.1, 0.1, 0.35, 0.35])
            second = fig.add_axes([0.5, 0.1, 0.35, 0.35])
            warning.require_matplotlib_panel_alignment(fig, 2)
            second.set_position([0.5, 0.2, 0.35, 0.35])
            self.assertRaises(ValueError, warning.require_matplotlib_panel_alignment, fig, 2)
            second.set_position([0.5, 0.1, 0.36, 0.35])
            self.assertRaises(ValueError, warning.require_matplotlib_panel_alignment, fig, 2)
        finally:
            warning.plt.close(fig)

    def test_advice_times(self):
        import numpy as np
        from visuals.warning import timing_counts
        from fogspeed import braking_traffic as b

        def event(n):
            return {"any_contact": b.encode(np.arange(200) < n)}

        k = dict(
            policy="example", kind="st", street="A", fog="S10", seed="H", arm="tight", report=22, batch=0
        )
        fail = dict(k, seed="J")
        first = dict(k, none=event(199), report_time=event(79), start=event(2))
        image = dict(k, image=event(34))
        values, n = timing_counts([first, fail], [fail, image])
        self.assertEqual(values.tolist(), [1, 121, 166, 198])
        self.assertEqual(n, 400)
        for invalid in ([], [k], [dict(image, report=27)], [image, image]):
            with self.assertRaises(ValueError):
                timing_counts([first], invalid)

    def test_standard(self):
        import numpy as np
        from fogspeed import braking_traffic as b
        from visuals.warning import standard_counts

        def flags(hits):
            return b.encode(np.arange(200) < hits)

        a = dict(policy="m", street="q", fog="S10", seed="H", report=62)
        other = dict(a, seed="J", report=None)
        actual = dict(a, start=dict(any_contact=flags(20)))
        case = dict(a, ten={"0": [flags(20)]}, standard={"0": [flags(55)]})
        dense = dict(case, fog="LF10")
        self.assertEqual(standard_counts([actual, other], [other, dense, case]), 145)
        for bad in (
            [case],
            [case, case],
            [other, dict(case, report=17)],
            [other, dict(case, ten={"0": [flags(1)]})],
        ):
            self.assertRaises(ValueError, standard_counts, [actual, other], bad)

    def test_staged_counts(self):
        from fogspeed import braking_traffic as b
        from visuals.warning import staged_counts
        import numpy as np

        fields = dict(policy="test", kind="st", street="B", fog="S20", seed="H", arm="tight", report=12)
        row = dict(fields, batch=0, start={})

        def speed(n):
            return {**fields, "source": "nuScenes", "20": {"strike": b.encode(np.arange(200) < n)}}

        updated = speed(4)
        both = dict(speed(9), after="10")
        self.assertEqual(staged_counts([row], [updated], [both]).tolist(), [191, 196])
        for invalid in (dict(both, report=17), dict(both, after="20"), dict(both, source="PandaSet")):
            self.assertRaises(ValueError, staged_counts, [row], [updated], [invalid])
        self.assertRaises(ValueError, staged_counts, [row], [updated], [])
        self.assertRaises(
            ValueError, staged_counts, [row], [updated], [dict(fields, after="10", source="nuScenes")]
        )
        self.assertRaises(
            ValueError,
            staged_counts,
            [dict(row, fog="S10")],
            [dict(updated, fog="S10")],
            [dict(both, fog="S10")],
        )

    def test_bars(self):
        from visuals.warning import co, series

        a = []
        for stage in ("report", "cross"):
            for sc, k, f, s, h in co.manifest(stage):
                if k == "st" and h != "orig":
                    a.append(
                        dict(
                            street=sc,
                            kind=k,
                            fog=f,
                            seed=s,
                            phase=stage,
                            arm=h,
                            outcome="stopped",
                            signed=1.0,
                            gap=1.0,
                            first=50 if h == "g8" else 100,
                        )
                    )
        self.assertEqual(series(a).tolist(), [[4000, 12000, 0, 0]] + [[8000, 8000, 0, 0]] * 3)
        self.assertRaises(ValueError, series, a[:-1])
        self.assertRaises(ValueError, series, a + a[:1])


if __name__ == "__main__":
    unittest.main()

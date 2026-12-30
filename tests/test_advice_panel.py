import unittest
from unittest.mock import patch
import numpy as np
from visuals.advice_panel import panel, b


def fixture():
    data = []
    control = []
    for street in b.STREETS["nuScenes"]:
        for fog in b.FOG["nuScenes"]:
            for seed in ("H", "J"):
                item = dict(
                    source="nuScenes",
                    policy="ltf",
                    kind="st",
                    arm="g8",
                    street=street,
                    fog=fog,
                    seed=seed,
                )
                other = dict(item)
                if street != b.STREETS["nuScenes"][0]:
                    profile = dict(
                        no_contact=180, all_free=140, contact=[20] + [0] * 9, conflict=[60] + [0] * 9
                    )
                    item["profiles"] = {k: profile for k in ("10", "20", "40", "single", "reference")}
                    other.update(contact_free=list(range(130)), conflict_free=100)
                data.append(item)
                control.append(other)
    return data, control


class AdvicePanel(unittest.TestCase):
    def test_counts(self):
        rows, steady = fixture()
        preset = ({"v0": np.full((200, 10), 9.0)}, None, None, None)
        with patch.object(b, "population", return_value=preset):
            t = panel(rows, steady, ["nuScenes"], ["ltf"])["nuScenes"]["LTF"]
            self.assertEqual([t[k]["cases"] for k in ("all", "10", "20", "40")], [80, 20, 40, 20])
            self.assertEqual(t["all"]["stops"], 72)
            self.assertEqual(t["10"]["rules"]["platoon"]["contact"], 18 * 180)
            self.assertEqual(t["all"]["rules"]["fixed"]["conflict"], 72 * 100)
            self.assertGreater(
                t["40"]["rules"]["platoon"]["desired"], t["10"]["rules"]["platoon"]["desired"]
            )
            with self.assertRaises(ValueError):
                panel(rows, steady[:-2], ["nuScenes"], ["ltf"])
            steady[-1]["conflict_free"] = 200
            with self.assertRaises(ValueError):
                panel(rows, steady, ["nuScenes"], ["ltf"])


if __name__ == "__main__":
    unittest.main()

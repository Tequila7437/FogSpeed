"""Check transfer of fixed advice on synthetic trajectories."""

from pathlib import Path
import sys, unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import travel_transfer as z


class Transfer(unittest.TestCase):
    def test_population(self):
        a = np.full((200, 10), 10.0)
        fp = {"v0": a}
        x = z.parameters(fp, 10, "fixed")
        mean = sum(z.transfer.budget.limit(v, 10) for v in [10, 20, 20, 40, 40]) / 5
        np.testing.assert_allclose(x["v0"], mean, atol=1.0e-10, rtol=0)
        np.testing.assert_allclose(z.parameters(fp, 40, "2.5")["v0"], 2.5)
        np.testing.assert_allclose(fp["v0"], 10)
        with self.assertRaises(ValueError):
            z.simulate({"phase": "ncar"}, "standard")

    def test_contact_and_progress(self):
        x = np.ones((200, 10))
        t = np.full_like(x, np.nan)
        t[0, 1], t[1, 4], t[2, 3] = 7.95, 8.0, 8.05
        b = np.isfinite(t)
        out = dict(
            conflict=b,
            impact=t,
            collided=b,
            min_ttc=40 * x,
            max_drac=0.3 * x,
            t_crash=t,
            traj=[(j / 20, x + 5 * j * x / 20, None, None) for j in range(1, 241)],
        )
        obs = z.measure(out, x)
        self.assertEqual(int(obs["by_eight"], 16).bit_count(), 2)
        self.assertEqual(int(obs["strike"], 16).bit_count(), 3)
        table = dict.fromkeys(z.fixed.METHODS, obs)
        rule = dict(mixture={"2.5": 0.3, "6.0": 0.7})
        saved = dict(at_least_as_far=rule, at_least_as_successful=rule)
        result = z.results([table, {}], saved)
        self.assertEqual(result["estimates"]["ten"]["successes"], 197)
        self.assertEqual(result["at_least_as_far"]["meters"], 40)
        self.assertAlmostEqual(result["original_at_least_as_far"]["success_percent"], 49.25)
        self.assertEqual(z.results([{}], saved), dict(pairs=200, replays=0))


if __name__ == "__main__":
    unittest.main()

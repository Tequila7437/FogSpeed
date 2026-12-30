import unittest
import numpy as np
from fogspeed import open_road as road


class TestOpenRoad(unittest.TestCase):
    def test_binary_positions(self):
        bits = np.zeros((200, 10), bool)
        bits[4, [0, 5, 9]] = True
        codes = road.encode(bits)
        self.assertEqual(codes[4], 545)
        np.testing.assert_array_equal(road.decode(codes), bits)
        with self.assertRaises(ValueError):
            road.decode(codes[1:])
        codes[3] = 1024
        with self.assertRaises(ValueError):
            road.decode(codes)

    def test_metrics(self):
        x = np.zeros((200, 10))
        c = np.zeros_like(x, dtype=bool)
        c[1, [0, 2]] = True
        c[2, 1] = True
        contact = c.copy()
        contact[2] = False
        impact = np.where(contact, 1.0, np.nan)
        pos = x - 10.0
        state = dict(
            conflict=c,
            collided=contact,
            impact=impact,
            min_ttc=np.where(c, 1.0, 1.5),
            max_drac=x + 3.4,
            traj=[(0.05, pos + 0.5, x, x), (0.1, pos + 1, x, x)],
        )
        left = road.measure(state, pos, 0.1)
        right = dict(conflict=[0] * 200, contact=[0] * 200, distance=[0.5] * 200)
        a = road.values({"hold": dict(none=left, ten=right)}, "hold")
        z = road.point(a[None, :])
        self.assertEqual(z["none"], dict(conflicts=3, contacts=1, meters=1.0))
        self.assertEqual(z["ten"]["conflicts"], 0)
        np.testing.assert_allclose(list(z["change"].values()), [-0.0015, -0.005, -0.5])
        with self.assertRaises(ValueError):
            road.measure(state, pos, 0.15)
        state["max_drac"][3, 3] = 3.41
        with self.assertRaises(ValueError):
            road.measure(state, pos, 0.05)

    def test_paired_draws(self):
        x = np.zeros((19, 200, 3)) + np.array([-0.01, 0.02, -2])
        intervals = road.uncertainty(x, 25)
        np.testing.assert_allclose(
            list(intervals["intervals"].values()), [[-0.01, -0.01], [0.02, 0.02], [-2, -2]]
        )
        x[8:, :, 0] += 1
        ci = road.uncertainty(x, 25)["intervals"]["conflict_rate"]
        np.testing.assert_allclose(ci, [-0.01 + 11 / 19] * 2)
        with self.assertRaises(ValueError):
            road.uncertainty(x[1:], 25)
        with self.assertRaises(ValueError):
            road.summary([])

    def test_paired_groups(self):
        x = np.zeros((19, 200, 3))
        x[:, :, 0] = -0.5
        x[0, :, 1] = 1.0
        result = road.paired_checks(x, 12)["groups"]
        self.assertEqual(result["distance"]["signs"], [0, 8, 0])
        self.assertEqual(result["conflict_rate"]["signs"], [8, 0, 0])
        self.assertEqual(result["conflict_rate"]["p"], 2 / 256)
        self.assertEqual(result["platoon_contact_rate"]["signs"], [0, 7, 1])
        self.assertEqual(result["platoon_contact_rate"]["p"], 1.0)
        self.assertEqual(result["platoon_contact_rate"]["omitted"][0], 0.0)
        with self.assertRaises(ValueError):
            road.constant_speed(30)
        with self.assertRaises(ValueError):
            road.sensitivity([])

    def test_paths(self):
        sim = road.simulator()
        v = np.full(17, 10.0)
        t = np.arange(17) * 0.1
        constant = road.track(sim, t, v, "off_route", "hold")
        brake = road.track(sim, t, v, "off_route", "brake")
        np.testing.assert_array_equal(constant[1][:33], brake[1][:33])
        self.assertAlmostEqual(brake[1][34], 9.2)
        self.assertEqual(brake[1][-1], 0)
        self.assertEqual(constant[1][-1], 10)
        self.assertEqual(road.common_window.trim([{"v": [1] * 16}, {"v": [2] * 29}]), 16)

    def test_paired_sample(self):
        pair = dict(conflict=[0] * 200, contact=[0] * 200, distance=[8.0] * 200)
        z = dict(
            policy="drivor",
            kind="nl",
            street="021",
            fog="S20",
            arm="orig",
            seed="A",
            steps=81,
            **{k: dict(none=pair.copy(), ten=pair.copy()) for k in road.MODES},
        )
        r = {f: z[f] for f in road.following.FIELDS}
        r["followers"] = dict(hold=0, brake=0)
        ref = dict(hold=dict(conflict=[0] * 10, contact=[0] * 10, all_free=200))
        road.validate(r, 81, z, ref)
        z["common"]["ten"]["distance"] = [9.0] * 200
        with self.assertRaises(ValueError):
            road.validate(r, 81, z, ref)
        z["common"]["ten"]["distance"] = [8.0] * 200
        bad = dict(r, seed="B")
        with self.assertRaises(ValueError):
            road.validate(bad, 81, z, ref)
        z["hold"]["none"]["conflict"] = [1] * 200
        with self.assertRaises(ValueError):
            road.validate(r, 81, z, ref)


if __name__ == "__main__":
    unittest.main()

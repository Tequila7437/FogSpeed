from itertools import product
import unittest
import numpy as np
from fogspeed import new_drivers as n


class DriversTest(unittest.TestCase):
    def test_switches(self):
        m = n.co.POLICIES[0]
        out = []
        for s, f, h, a in product(n.co.NUSCENES, n.co.STOP, "HJ", n.bt.ARMS):
            r = dict(policy=m, street=s, kind="st", fog=f, seed=h, arm=a, batch=1)
            if not (h == "J" and a == "realtime"):
                for mode in n.MODES:
                    k = 30 if a == "tight" and mode == "none" else 10
                    r[mode] = dict(
                        immediate=n.bt.encode(np.arange(200) < k),
                        any_contact=n.bt.encode(np.arange(200) < 2),
                    )
            out.append(r)
        z = n.batch_info(out, [m])
        self.assertEqual((z["shared"], z["pairs"]), (40, 80))
        self.assertEqual(z["rules"]["none"]["different"], 800)
        self.assertEqual(z["rules"]["none"]["first"], [400, 1200])
        self.assertEqual(z["rules"]["ten"]["first"], [400, 400])
        self.assertEqual(z["rules"]["ten"]["contact_free"], [7920, 15840])
        self.assertEqual(z["rules"]["none"]["joint"], [7600, 13600])
        with self.assertRaises(ValueError):
            n.batch_info(out[:-1], [m])
        with self.assertRaises(ValueError):
            n.batch_info(out + out[:1], [m])
        out[0]["batch"] = 2
        with self.assertRaises(ValueError):
            n.batch_info(out, [m])

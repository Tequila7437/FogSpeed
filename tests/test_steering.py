"""Synthetic tests for visual steering assistance."""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/cluster_hugsim"))
import ctrl_pp
import steering


def line(drift=0.0):
    fwd = 5.0 * np.arange(1, 9)
    return np.stack([fwd, -drift * fwd, np.zeros_like(fwd)], 1).astype(np.float32)


class TestSteering(unittest.TestCase):
    def test_preserve_turns(self):
        for sign in (-1.0, 1.0):
            for length in (3.0001, 4.0, 6.0, 11.0, 19.0):
                for offset, weight in ((0.0, 0.0), (0.85, 0.0), (1.275, 0.5), (1.7, 1.0), (2.2, 1.0)):
                    x = sign * offset * min((length / 10.0) ** 2, 1.0)
                    y = np.sqrt(length**2 - x**2)
                    self.assertAlmostEqual(steering.native_weight([[x, y]]), weight)
        for point in ([0.85, 0.1], [4.0, -6.0], [1.0, 0.0], [0.0, 0.0]):
            self.assertEqual(steering.native_weight([point]), 0.0)
        self.assertEqual(steering.native_weight([[0.45, 4.51]]), 1.0)
        self.assertEqual(steering.native_weight([[-5.0, 24.93]]), 1.0)
        self.assertAlmostEqual(steering.native_weight([[0.11475, 2.2]]), 0.5)

    def test_mix_commands(self):
        class Tracker:
            heading = 0.0

            def step(self, *args):
                return -0.23

        for x, y, expected in ((0.45, 4.51, 0.3), (0.0, 12.0, -0.23), (0.11475, 2.2, 0.035)):
            path = np.repeat(np.array([[x, y]]), 6, axis=0)
            acc, rate = steering.control(Tracker(), None, None, {}, path, -2.237, 0.3)
            self.assertEqual(acc, -2.237)
            self.assertAlmostEqual(rate, expected)
            self.assertEqual(steering.control(None, None, None, {}, path, -2.237, 0.3), (-2.237, 0.3))

    def test_heading(self):
        for sign in (-1.0, 1.0):
            for s, w in ((0.085, 0.0), (0.1275, 0.5), (0.17, 1.0)):
                for xy in ([0.0, 14.0], [-1.0, -1.0], [0.0, 0.0]):
                    self.assertAlmostEqual(steering.native_weight([xy], np.arcsin(sign * s)), w)
                self.assertEqual(steering.native_weight([[2.0, 14.0]], np.arcsin(sign * s)), 1.0)
        helper = steering.PathControl("", lambda *args: (line(), "x", np.zeros(8)))
        obs = dict(rgb={name: None for name in steering.CAMS})
        for k in range(12):
            info = dict(timestamp=0.1 * k, ego_velo=10.0, ego_steer=-0.04, accelerate=0.0)
            helper.step(obs, info, {"k": k}, 0.0, 0.0)
            self.assertAlmostEqual(helper.heading, k * np.tan(0.04) / 2.7)
            self.assertAlmostEqual(helper.angle, (k % 5) * np.tan(0.04) / 2.7)

    def test_tracking(self):
        for slope in (0.02, -0.02, 0.0):
            calls = []

            def infer(socket, inputs, status):
                self.assertEqual(set(status), {"accelerate", "ego_velo", "ego_steer"})
                self.assertEqual(set(inputs), {"rgb"})
                self.assertEqual(set(inputs["rgb"]), set(steering.CAMS))
                calls.append(status.copy())
                return line(slope), "test", np.zeros(8)

            tracker = steering.PathControl("", infer)
            plan = line(-slope)[:6, [1, 0]].astype(float) * np.array([1.0, 0.7])
            speed = 10.0
            actual = 0.0
            for k in range(11):
                info = dict(
                    timestamp=0.1 * k,
                    ego_steer=actual,
                    ego_velo=speed,
                    accelerate=-1.0,
                    ego_box=None,
                    obj_boxes=None,
                )
                obs = {"rgb": {k: None for k in (*steering.CAMS, "CAM_BACK")}, "depth": None}
                expected = ctrl_pp.control(plan, speed, actual, 0.1)
                original = plan.copy()
                row = {"k": k}
                self.assertEqual(steering.control(None, obs, info, row, plan, *expected), expected)
                self.assertEqual(row, {"k": k})
                acc, rate = steering.control(tracker, obs, info, row, plan, *expected)
                self.assertEqual(acc, expected[0])
                self.assertTrue(np.array_equal(plan, original))
                self.assertEqual(k % 5 == 0, "steering_update" in row)
                self.assertEqual(row["steering_native"], expected[1])
                self.assertEqual(row["acc_native"], acc)
                if k == 0:
                    self.assertEqual(np.sign(rate), np.sign(slope))
                    self.assertAlmostEqual(
                        rate, np.arctan(2.7 * 2 * slope / np.hypot(1, slope) / 10) / 0.1, places=7
                    )
                self.assertLessEqual(abs(rate), 0.4)
                actual += 0.1 * rate
                speed += 0.1 * acc
            self.assertEqual(len(calls), 3)

    def test_odom(self):
        fresh = steering.PathControl("", lambda *args: (line(), "x", np.zeros(8)))
        points = {name: None for name in steering.CAMS}
        for k in range(4):
            info = dict(timestamp=k * 0.1, ego_velo=10, ego_steer=0.1, accelerate=0)
            fresh.step(dict(rgb=points), info, {"k": k}, 0, 0)
        theta = -np.tan(0.1) / 2.7
        self.assertAlmostEqual(fresh.angle, theta * 3)
        self.assertAlmostEqual(fresh.x, 1 + np.cos(theta) + np.cos(2 * theta))
        self.assertAlmostEqual(fresh.y, np.sin(theta) + np.sin(2 * theta))

    def test_modes(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(steering.active())
            os.environ["FOGSPEED_STEERING"] = ""
            with self.assertRaises(ValueError):
                steering.active()
            os.environ.update(FOGSPEED_STEERING="distilled", FOGSPEED_STEERING_SOCKET="test")
            self.assertIsInstance(steering.active(), steering.PathControl)


if __name__ == "__main__":
    unittest.main()

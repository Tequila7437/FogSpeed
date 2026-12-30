"""Check mode, inputs and controls in both arms, including a clean environment."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments"))
import paired_steering as launcher
import paired


class Launch(unittest.TestCase):
    def test_native_and_steered(self):
        seen = set()

        def fake(phase, kind, fog, seed, arm, args):
            self.assertEqual((seed, arm), ("K", "g8"))
            self.assertIn(phase, ["ncar", "pcar", "transfer", "panda"])
            spec = {
                "client": "alpamayo",
                "server": "alpamayo.py",
                "request": "f",
                "arguments": args,
                "driver": "cl_fog_p01.py",
            }
            return spec, {"f": {"seed": 42}}

        with patch.object(paired, "alpamayo", side_effect=fake):
            for model in paired.co.POLICIES:
                for key in launcher.st.entries():
                    street, kind, fog, seed, arm = key
                    item = launcher.job(model, key)
                    json.dumps(item)
                    self.assertNotIn(item["output"], seen)
                    seen.add(item["output"])
                    self.assertEqual(item["steering"], "distilled" if arm == "turn" else "native")
                    self.assertEqual("visual_controller" in item, arm == "turn")
                    self.assertEqual(item["identity"]["arm"], arm)
                    self.assertIn("server", item)
                    cmd = item["command"]
                    self.assertEqual(float(cmd[cmd.index("--max-time") + 1]), 16 if kind == "nl" else 18)
                    self.assertIn("--fluct-seed", cmd)
                    if model == "alpamayo":
                        self.assertEqual(item["files"]["client"]["request"]["seed"], 68042)
                    else:
                        self.assertEqual(cmd[cmd.index("--arm") + 1], "g8")
                        self.assertIn("cl_matched.py", cmd[2])
        self.assertEqual(len(seen), 672)
        with self.assertRaises(ValueError):
            launcher.job("uniad", ("021", "nl", "LF20", "K", "turn"))

    def test_uniform_fog(self):
        def fake(phase, kind, fog, seed, arm, args):
            self.assertEqual((phase, kind, seed, arm), ("fog", "nl", "A", "g8"))
            spec = {
                "client": "alpamayo",
                "server": "alpamayo.py",
                "request": "f",
                "arguments": args,
                "driver": "cl_fog_p01.py",
            }
            return spec, {"f": {"seed": 42}}

        paths = set()
        with patch.object(paired, "alpamayo", side_effect=fake):
            for model in paired.co.POLICIES:
                for key in launcher.repair.entries():
                    item = launcher.job(model, key)
                    self.assertEqual(item["steering"], "distilled")
                    cmd = item["command"]
                    self.assertNotIn("--fluct-seed", cmd)
                    self.assertEqual(float(cmd[cmd.index("--max-time") + 1]), 16.0)
                    if model == "alpamayo":
                        self.assertEqual(item["files"]["client"]["request"]["seed"], 42)
                    else:
                        self.assertEqual(cmd[cmd.index("--arm") + 1], "g8")
                    paths.add(item["output"])
        self.assertEqual(len(paths), 132)

    def test_speed_policy(self):
        def fake(phase, kind, fog, seed, arm, args):
            self.assertEqual((fog, seed, arm), ("LF20", "K", "orig"))
            spec = {
                "client": "alpamayo",
                "server": "alpamayo.py",
                "request": "f",
                "arguments": args,
                "driver": "cl_fog_p01.py",
            }
            return spec, {"f": {"seed": 42, "mode": "orig"}}

        outputs = set()
        with patch.object(paired, "alpamayo", side_effect=fake):
            for model in paired.co.POLICIES:
                for key in launcher.steering_speed.entries():
                    item = launcher.job(model, key)
                    outputs.add(item["output"])
                    self.assertEqual("visual_controller" in item, key[-1] == "path")
                    self.assertEqual(item["steering"], "distilled" if key[-1] == "path" else "native")
                    cmd = item["command"]
                    self.assertIn("--fluct-seed", cmd)
                    self.assertEqual(
                        float(cmd[cmd.index("--max-time") + 1]), 16 if key[1] == "nl" else 18
                    )
                    if model == "alpamayo":
                        self.assertEqual(
                            item["files"]["client"]["request"], {"mode": "orig", "seed": 68042}
                        )
                    else:
                        self.assertNotIn("server", item)
                        self.assertEqual(cmd[cmd.index("--arm") + 1], "orig")
        self.assertEqual(len(outputs), 336)
        with self.assertRaises(ValueError):
            launcher.job("ltf", ("021", "nl", "LF40", "R68", "path"))

    def test_approach(self):
        def fake(phase, kind, fog, seed, arm, args):
            self.assertEqual((phase, kind, arm), ("cross", "st", "g8"))
            self.assertIn(seed, ["H", "J"])
            spec = {
                "client": "alpamayo",
                "server": "alpamayo.py",
                "request": "f",
                "arguments": args,
                "driver": "cl_fog_p01.py",
            }
            return spec, {"f": {"seed": 7042 if seed == "H" else 8042}}

        paths = set()
        with patch.object(paired, "alpamayo", side_effect=fake):
            for model in paired.co.POLICIES:
                for key in launcher.steering_brake.entries():
                    item = launcher.job(model, key)
                    self.assertEqual(item["steering"], "distilled")
                    cmd = item["command"]
                    self.assertEqual(
                        float(cmd[cmd.index("--max-time") + 1]), 24 if key[2] == "S10" else 18
                    )
                    self.assertEqual("--fluct-seed" in cmd, key[2].startswith("L"))
                    if model == "alpamayo":
                        self.assertEqual(
                            item["files"]["client"]["request"]["seed"], 7042 if key[3] == "H" else 8042
                        )
                        self.assertEqual(Path(item["server"][2]).name, "alpamayo_control.py")
                        request = item["files"]["client"]["request"]
                        self.assertEqual(
                            {k: v for k, v in request.items() if k != "seed"},
                            dict(fixed=0, immediate=0, lat_k=0, ask_every=1, ask_front_only=0),
                        )
                    paths.add(item["output"])
        self.assertEqual(len(paths), 320)

    def test_approach_requires_offline_observer(self):
        key = next(iter(launcher.steering_brake.entries()))
        spec = {
            "client": "alpamayo",
            "server": "alpamayo.py",
            "request": "f",
            "arguments": {},
            "driver": "cl_fog_p01.py",
        }
        with patch.object(paired, "alpamayo", return_value=(spec, {"f": {"seed": 7042, "ask_every": 5}})):
            with self.assertRaisesRegex(ValueError, "Incompatible observer"):
                launcher.job("alpamayo", key)

    def test_native_clean_socket(self):
        for spec in ({}, {"steering": "native"}):
            env = {"FOGSPEED_STEERING_SOCKET": "old", "FOGSPEED_STEERING": "distilled"}
            with paired.harness.steering_service(spec, None, env):
                self.assertNotIn("FOGSPEED_STEERING_SOCKET", env)
                self.assertEqual(env.get("FOGSPEED_STEERING"), spec.get("steering"))

    def test_socket_lifetime(self):
        command = [
            sys.executable,
            "-c",
            'import socket,time,os;s=socket.socket(socket.AF_UNIX);s.bind(os.environ["FOGSPEED_STEERING_SOCKET"]);time.sleep(20)',
        ]
        with tempfile.TemporaryDirectory() as d:
            job = dict(cwd=d, steering="distilled", visual_controller=command)
            env = {}
            with paired.harness.steering_service(job, Path(d), env):
                endpoint = Path(env["FOGSPEED_STEERING_SOCKET"])
                self.assertTrue(endpoint.is_socket())
                self.assertEqual(endpoint.parent.stat().st_mode & 0o077, 0)
            self.assertFalse(endpoint.exists())


if __name__ == "__main__":
    unittest.main()

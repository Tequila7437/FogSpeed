"""Check that complete scenario lists can be launched on the public interface."""

from pathlib import Path
from unittest import TestCase
from experiments import paired
from fogspeed import cohort as co
from test_launch import parse


class PairedJobs(TestCase):
    def test_one_of_every_treatment(self):
        seen = set()
        for phase in co.COMMON:
            for key in co.manifest(phase):
                street, kind, fog, seed, arm = key
                label = phase, kind, fog, arm
                if label in seen:
                    continue
                seen.add(label)
                physical = set()
                for model in co.POLICIES:
                    drive = paired.job(model, phase, key)
                    settings = drive["command"]
                    parse(settings)
                    if "server" in drive:
                        parse(drive["server"])
                    client = drive["files"]["client"]
                    if "command" in client:
                        parse(client["command"], client=True)
                    else:
                        self.assertEqual(model, "alpamayo")
                        req = client["request"]
                        self.assertEqual(req["replan_every"], 5)
                        if phase == "report":
                            self.assertEqual(req["visibility_step"], 10 * int(arm[-1]))
                    self.assertEqual(drive["identity"]["policy"], model)
                    sc = drive["files"]["scenario"]
                    self.assertEqual(sc["scene_name"], street)
                    self.assertEqual(len(sc["plan_list"]), int(kind == "st"))

                    def value(flag):
                        return settings[settings.index("--" + flag) + 1]

                    physical.add(
                        (
                            sc["mode"],
                            value("max-time"),
                            value("dt"),
                            value("stop-hold"),
                            value("fluct-seed") if fog.startswith("LF") else None,
                        )
                    )
                    if phase == "report" and model != "alpamayo":
                        self.assertEqual(value("arm"), arm)
                        self.assertTrue(Path(drive["server"][2]).is_file())
                self.assertEqual(len(physical), 1)

    def test_missing_or_out_of_scope(self):
        key = ("scene-0411", "nl", "S10", "H", "g8")
        self.assertRaises(ValueError, paired.job, "ltf", "cross", key)
        self.assertRaises(ValueError, paired.job, "foo", "cross", key)
        self.assertRaises(
            ValueError, paired.job, "drivor", "cross", ("scene-0166", "st", "S40", "H", "g8")
        )

    def test_calibrated_ten_metre_drive(self):
        cases = paired.addresses("dense")
        self.assertEqual(len(cases), 20)
        for street, kind, fog, seed, arm in sorted(cases):
            self.assertEqual((kind, fog, arm), ("st", "LF10", "tight"))
            for model in co.POLICIES:
                x = paired.job(model, "delay", (street, kind, "S10", seed, arm))
                y = paired.job(model, "dense", (street, kind, fog, seed, arm))
                self.assertEqual(x["files"]["scenario"], y["files"]["scenario"])
                if model == "alpamayo":
                    self.assertEqual(x["files"]["client"]["request"], y["files"]["client"]["request"])
                flags = y["command"]
                parse(flags)

                def value(key):
                    return flags[flags.index("--" + key) + 1]

                self.assertEqual((value("fog-model"), value("fog-v")), ("L", "10"))
                self.assertEqual((float(value("max-time")), float(value("fluct"))), (24.0, 2.0))
        with self.assertRaises(ValueError):
            paired.job("ltf", "dense", ("scene-0051", "st", "LF10", "F", "tight"))

    def test_two_gaps(self):
        a = paired.scenario("033", "st", "LF20")
        b = paired.scenario("033", "st", "S10")
        self.assertEqual(a["mode"], "lead_g58_v10_m0")
        self.assertEqual(b["mode"], "lead_g45_v10_m0")

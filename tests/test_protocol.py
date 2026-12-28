from pathlib import Path
import unittest
from collections import Counter

from experiments.run import ROOT, csv_rows, evaluation, read, recordings, training
from fogspeed.control import target_speed


class ProtocolTests(unittest.TestCase):
    def test_inputs(self):
        table = csv_rows(ROOT / "results" / "runs.csv")
        n = 0
        for row, (rid, job) in zip(table, evaluation(), strict=True):
            self.assertEqual(rid, row["id"])
            self.assertEqual(job["files"]["scenario"]["scene_name"], row["street"])
            self.assertEqual(bool(job["files"]["scenario"]["plan_list"]), row["kind"] == "st")
            command = job["command"]
            self.assertTrue(Path(command[2]).is_file())
            args = dict(zip(command[3::2], command[4::2]))
            fog = row["fog"]
            if fog == "clear":
                self.assertNotIn("--fog-v", args)
            else:
                self.assertEqual(float(args["--fog-v"]), float(fog.lstrip("LSF")))
                self.assertEqual(float(args["--fluct"]), 2.0 if fog.startswith("L") else 0.0)
            client = job["files"]["client"]
            if row["policy"] == "alpamayo":
                self.assertIn("request", client)
                self.assertTrue(Path(job["server"][2]).is_file())
                if row["suite"] == "held" and row["arm"] == "layer":
                    target = target_speed(float(args["--fog-v"]))
                    self.assertEqual(client["request"]["v_env"], round(target, 4))
            else:
                self.assertTrue(Path(client["command"][2]).is_file())
            n += 1
        self.assertEqual(n, 4058)

    def test_distillation(self):
        ev = {r["street"] for r in csv_rows(ROOT / "results" / "runs.csv")}
        self.assertEqual(len(ev), 21)
        jobs = list(recordings())
        self.assertEqual(len(jobs), 308)
        for model, n in (("ltf", 5362), ("uniad", 1873)):
            data = read("distillation_" + model)
            tr, val = set(data["train_scenes"]), set(data["val_scenes"])
            self.assertEqual((len(tr), len(val)), (19, 3))
            self.assertFalse(tr & val or (tr | val) & ev)
            self.assertEqual(data["n_train_frames"], n)
            self.assertLess(data["epoch_loss"][-1], data["epoch_loss"][0])
            inputs = [
                j["files"]["scenario"]["scene_name"]
                for _, j in jobs
                if Path(j["output"]).name.startswith(model + "_")
            ]
            self.assertEqual(set(inputs), tr | val)
            self.assertEqual(set(Counter(inputs).values()), {8 if model == "ltf" else 6})
            self.assertTrue(Path(training(model)["command"][2]).is_file())

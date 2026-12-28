"""File-layout, integrity and fresh-score tests with miniature local inputs."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from experiments.assets import manifest, requested, verify, unpack
from fogspeed.compare import load_record, comparison
from fogspeed.records import Run


class AssetTests(unittest.TestCase):
    def test_asset_selection(self):
        rows = manifest()
        self.assertEqual(sum(p.endswith(".zip") for p in rows), 43)
        for name, row in rows.items():
            self.assertEqual(len(row["revision"]), 40)
            self.assertEqual(len(bytes.fromhex(row["sha256"])), 32)
            self.assertNotIn("..", Path(name).parts)
        one = requested("drive", "0732")
        self.assertEqual(len(one), 3)
        self.assertIn("scenes/nuscenes/scene-0051.zip", one)
        for policy in ("uniad", "ltf"):
            self.assertEqual(len(requested("record", policy)), 23)

    def test_extract(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, prefix in [("scene-0001", ""), ("022", "pandaset/")]:
                archive = root / (name + ".zip")
                with zipfile.ZipFile(archive, "w") as z:
                    for key in ("cfg.yaml", "ground_param.pkl", "scene.pth"):
                        z.writestr(prefix + name + "/" + key, "sample")
                row = dict(
                    bytes=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest()
                )
                verify(archive, row)
                unpack(archive, root / name)
                self.assertEqual((root / name / "cfg.yaml").read_text(), "sample")
                with self.assertRaises(FileExistsError):
                    unpack(archive, root / name)
                row["sha256"] = "0" * 64
                with self.assertRaises(ValueError):
                    verify(archive, row)

    def test_compare(self):
        ref = Run(
            "0001",
            "held",
            "alpamayo",
            "street",
            "nl",
            "S20",
            "H",
            "original",
            "timeout",
            True,
            0.1,
            None,
            (10.0, 9.9),
        )
        raw = {
            "scenario": {"scene_name": "street", "plan_list": []},
            "dt": 0.1,
            "fog_model": "S",
            "fog_v": 20,
            "outcome": "timeout",
            "log": [{"v": 10.0, "t": 0.0, "k": 0}, {"v": 9.9, "t": 0.1, "k": 1}],
            "final": {"t": 0.2, "steps": 2},
        }
        with TemporaryDirectory() as folder:
            p = Path(folder)

            def observe():
                (p / "run.json").write_text(json.dumps(raw))
                return load_record(ref, p)

            self.assertEqual(comparison(ref, observe())[6:8], [1, 1])
            raw["log"][1]["v"] = 0.4
            self.assertEqual(comparison(ref, observe())[6:8], [0, 0])
            raw["fog_v"] = 10
            with self.assertRaises(ValueError):
                observe()


if __name__ == "__main__":
    unittest.main()

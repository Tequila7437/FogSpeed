import unittest
import numpy as np
from fogspeed import advice_transfer as study


def sample(phase, model):
    return [
        dict(
            zip(study.cohort.KEYS, x),
            phase=phase,
            policy=model,
            report=None,
            outcome="off_route",
            v=[10.0],
            final_speed=0.0,
            signed=None,
            gap=None,
        )
        for x in study.cohort.manifest(phase)
    ]


def event(*drivers):
    blocked = np.zeros(200, dtype=bool)
    blocked[list(drivers)] = True
    return {"any_contact": study.encode(blocked), "immediate": study.encode(~blocked)}


class TransferTests(unittest.TestCase):
    def test_transfer_groups(self):
        for data, phase in study.DATA.items():
            model = study.cohort.POLICIES[0]
            raw = sample(phase, model)
            cases = study.select(raw, data, model)
            n = 50 if data == "nuScenes" else 55
            self.assertEqual(len(cases), n)
            with self.assertRaises(ValueError):
                study.select(raw[:-1], data, model)
            with self.assertRaises(ValueError):
                study.select(raw + raw[:1], data, model)
            obs = [study.replay(x, data) for x in cases]
            summary = study.report(obs, data)
            self.assertEqual(len(summary["groups"]), 6 if n == 50 else 2)
            self.assertEqual(summary["pairs"], n * 200)
            self.assertEqual(summary["platoon"]["report"], 0)
            self.assertEqual(summary["immediate"]["start"], 0)

    def test_pairing_and_denominators(self):
        result = study.paired([{"report_time": event(0, 2, 4), "start": event(0, 3)}, {}])
        self.assertEqual(result["pairs"], 400)
        self.assertEqual(result["platoon"], {"report": 197, "start": 198, "gain": 2, "loss": 1})
        self.assertEqual(result["immediate"], {"report": 3, "start": 2, "gain": 1, "loss": 2})
        self.assertEqual(result["stops"], 1)
        with self.assertRaises(ValueError):
            study.paired([])

    def test_eligibility(self):
        data = "nuScenes"
        model = study.cohort.POLICIES[0]
        cases = study.select(sample("ncar", model), data, model)
        obs = [study.replay(x, data) for x in cases]
        study.validate(obs, cases, data)
        with self.assertRaises(ValueError):
            study.validate(obs[:-1], cases, data)
        with self.assertRaises(ValueError):
            study.replay(dict(cases[0], report=1), data)
        with self.assertRaises(ValueError):
            study.validate([dict(obs[0], report=0), *obs[1:]], cases, data)
        obs[0].update(report_time=event(2), start=event(1))
        with self.assertRaises(ValueError):
            study.validate(obs, cases, data)
        cases[0].update(gap=0.5, signed=1.0, outcome="stopped")
        study.validate(obs, cases, data)
        obs[0]["start"]["immediate"] = "00"
        with self.assertRaises(ValueError):
            study.validate(obs, cases, data)


if __name__ == "__main__":
    unittest.main()

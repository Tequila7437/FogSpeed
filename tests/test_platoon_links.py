"""Match all follower summaries to the same recorded approaches."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogspeed import advisory, budget, cohort, driver_draws, exposure, following, headstart, steering
from fogspeed import steering_speed, repair, following_law, steering_brake, dense


def check_histogram(links, counts):
    for event in ("conflict", "contact"):
        y = counts[event]
        if len(y) != 11 or sum(y) != 200 or min(y) < 0:
            raise ValueError("Invalid platoon multiplicities")
        if sum(j * x for j, x in enumerate(y)) != sum(links[event]):
            raise ValueError("Different totals by position and by platoon")
    if counts["conflict"][0] != links["all_free"]:
        raise ValueError("Different numbers of conflict-free platoons")


def check_records(records, positions, sight, advice, clocks, models=cohort.POLICIES):
    for m in models:
        selected = [r for r in positions if r["policy"] == m]
        for stage, kind in (("approach", "st"), ("empty", "nl")):
            following.check_counts(records, [r for r in selected if r["kind"] == kind], m, stage)
    p, e, a, c = [following.to_index(data) for data in (positions, sight, advice, clocks)]
    if set(e) != {k for k in p if k[1] == "st" and k[-1] in exposure.ARMS}:
        raise ValueError("Unexpected perception conditions")
    if set(a) != set(c) or set(a) != {k for k in e if k[-1] in advisory.ARMS}:
        raise ValueError("Unexpected advice conditions")
    for k, r in e.items():
        if p[k]["stop"] != r["baseline"]:
            raise ValueError("Baseline differs between replays")
        if k not in a:
            continue
        if a[k]["none"] != p[k]["stop"]:
            raise ValueError("No-advice baseline changed")
        if a[k]["none"] is None:
            if any(mode in c[k] for mode in headstart.CONDITIONS):
                raise ValueError("Platoon recorded after an unsuccessful approach")
        else:
            for mode in ("none", "first", "10", "20", "40"):
                check_histogram(a[k][mode], c[k][mode])
    return (len(p), len(e), len(a), len(c))


class Links(unittest.TestCase):
    def test_known_counts(self):
        obs = dict(conflict=[3, 1] + [0] * 8, contact=[0, 1] + [0] * 8, all_free=197)
        bins = dict(conflict=[197, 2, 1] + [0] * 8, contact=[199, 1] + [0] * 9)
        check_histogram(obs, bins)
        with self.assertRaises(ValueError):
            check_histogram(dict(obs, all_free=198), bins)
        with self.assertRaises(ValueError):
            check_histogram(obs, dict(bins, conflict=[197, 1, 2] + [0] * 8))

    def test_followers(self):
        self.assertEqual(
            check_records(
                cohort.read(), following.read(), exposure.read(), advisory.read(), headstart.read()
            ),
            (1904, 960, 640, 640),
        )

    def test_stopping_distance(self):
        scenarios = cohort.read()
        old = following.to_index(advisory.read())
        rows, pairs = budget.read(), driver_draws.read()
        self.assertEqual(len(rows), 540)
        self.assertEqual(len(pairs), 540)
        for m in cohort.POLICIES:
            for src in budget.STREETS:

                def select(data):
                    return [r for r in data if r["policy"] == m and r["source"] == src]

                new = select(rows)
                score = driver_draws.matrix(select(pairs), new, src)
                by_key = following.to_index(budget.group(scenarios, src, m))
                self.assertEqual(set(following.to_index(new)), set(by_key))
                self.assertEqual(score.shape, (len(budget.STREETS[src]), 200))
                for key, r in following.to_index(new).items():
                    self.assertEqual("profiles" in r, budget.accepted(by_key[key]))
                    if "profiles" not in r:
                        continue
                    self.assertEqual(set(r["profiles"]), {"reference", "single", "10", "20", "40"})
                    for entry in r["profiles"].values():
                        self.assertLessEqual(entry["all_free"], entry["no_contact"])
                        self.assertLessEqual(entry["no_contact"], 200)
                        self.assertLessEqual(max(entry["contact"]), 200 - entry["no_contact"])
                        self.assertLessEqual(200 - entry["no_contact"], sum(entry["contact"]))
                    if src == "nuScenes":
                        ref = {k: v for k, v in r["profiles"]["reference"].items() if k != "no_contact"}
                        self.assertEqual(ref, old[key][r["fog"].lstrip("SLF")])

    def test_steering(self):
        runs = cohort.read()
        original = steering.read()
        speed = steering_speed.read()
        uniform = repair.read()
        self.assertEqual(steering.check(original), 672)
        self.assertEqual(len(steering_speed.combine(original, speed)), 672)
        self.assertEqual(len(speed), 336)
        repair.check(runs, uniform)
        self.assertEqual(len(uniform), 132)
        stops = steering_brake.read()
        self.assertEqual(len(stops), 320)
        steering_brake.compare(runs, stops, draws=50)
        fog = dense.read()
        self.assertEqual(len(dense.check(fog, "LF10")), 80)
        drives = (runs, original, speed, uniform, stops, fog)
        self.assertEqual(sum(map(len, drives)), 16784)
        for model in cohort.POLICIES:
            self.assertEqual(sum(r["policy"] == model for rows in drives for r in rows), 4196)

    def test_alternative_driver(self):
        source = cohort.read()
        trials = following_law.read()
        total = 0
        for m in cohort.POLICIES:
            for task, expected in [("empty", 76), ("approach", 240), ("nuScenes", 80), ("PandaSet", 55)]:
                part = [x for x in trials if x["policy"] == m and x["test"] == task]
                n = following_law.validate(source, part, m, task)
                self.assertEqual(n, expected)
                total += n
        self.assertEqual(total, len(trials))


if __name__ == "__main__":
    unittest.main()

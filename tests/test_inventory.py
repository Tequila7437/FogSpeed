import unittest

from fogspeed import inventory


def keys_only(name):
    for model in inventory.co.POLICIES:
        for phase, fields in inventory.design()[name]:
            yield {"policy": model, "phase": phase, **dict(zip(inventory.co.KEYS, fields))}


class InventoryTests(unittest.TestCase):
    def test_manifest(self):
        data = inventory.counts(keys_only)
        self.assertEqual(data["all_drives"], 16784)
        for policy, parts in data["by_policy"].items():
            self.assertEqual(parts["cohort"]["total"], 3811)
            self.assertEqual(parts["all"], dict(no_insert=2320, stopped_car=1876, total=4196))

    def test_reject_identical_substitute(self):
        def repeat_one(name):
            expected = list(keys_only(name))
            if name == "steering":
                expected[1] = expected[0]
            return expected

        with self.assertRaisesRegex(ValueError, "repeated"):
            inventory.counts(repeat_one)

    def test_reject_missing(self):
        def omit_last(name):
            rows = list(keys_only(name))
            return rows[:-1] if name == "steering_stops" else rows

        with self.assertRaisesRegex(ValueError, "lacks 1"):
            inventory.counts(omit_last)


if __name__ == "__main__":
    unittest.main()

import unittest
from fogspeed import dense_events as e


class Timing(unittest.TestCase):
    def test_image_and_report(self):
        first = {
            "report": 12,
            "report_time": [[9, -15, 1], [2, -14, 3], [7, -13, 6], [4, 0, 1], [3, 1, 2]],
            "start": [[8, 10, 5]],
        }
        second = {"report": 22, "report_time": [[7, -13, 2]], "start": []}
        q = e.outcomes([first, second])
        self.assertEqual(q["replays"], 400)
        self.assertEqual(q["report_time"], dict(image=2, report=5, end=6))
        self.assertEqual(q["start"], dict(image=0, report=0, end=1))
        self.assertEqual(e.outcomes([])["report_time"]["image"], 0)

    def test_invalid(self):
        for pair in ([[0, 1, 1], [0, 4, 1]], [[1, -24, 1]], [[200, 0, 1]], [[0, 0, 0]], [[1, 2400, 3]]):
            with self.assertRaises(ValueError):
                e.outcomes([{"report": 12, "report_time": pair, "start": []}])
        with self.assertRaises(ValueError):
            e.outcomes([{"report": None, "report_time": [], "start": []}])


if __name__ == "__main__":
    unittest.main()

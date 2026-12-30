import unittest
from fogspeed import capture
from visuals import alert_panel


class CaptureTests(unittest.TestCase):
    def test_camera_and_traffic_clocks(self):
        self.assertEqual([capture.trigger(37, lag) for lag in [0, 3, 7]], [60, 66, 74])
        self.assertEqual(capture.trigger(7, 0), 0)
        self.assertIsNone(capture.trigger(None, 0))
        for step, offset in ((6, 0), (8, 7), (12, 1), (7, -3)):
            with self.assertRaises(ValueError):
                capture.trigger(step, offset)

    def test_change_at_image_boundary(self):
        events = dict(
            start=[[0, 200, 2]], report_time=[[0, -15, 2], [1, -14, 1], [2, -13, 3], [3, 0, 11]]
        )
        self.assertEqual(capture.before_report(events), [1])
        view = alert_panel.group([events])
        self.assertEqual(view["n"], 200)
        self.assertEqual(view["avoided"], 3)
        self.assertEqual(view["report_time"], [1, 2, 3, 4, 4])
        self.assertEqual(view["start"], [0, 0, 0, 0, 1])
        self.assertIsNone(alert_panel.group([]))
        with self.assertRaises(ValueError):
            alert_panel.group([dict(start=[], report_time=[[0, -241, 1]])])

    def test_staggered_responses(self):
        from fogspeed import adoption

        sample = {k: ("ff" * i + "00" * (25 - i)) for i, k in enumerate(adoption.MODES)}
        result = alert_panel.response([sample, {}, sample])
        self.assertEqual(list(result.values()), [400, 384, 368, 352])
        with self.assertRaises(ValueError):
            alert_panel.response([])
        with self.assertRaises(ValueError):
            alert_panel.response([dict(sample, mean_report="00")])

    def test_complete_cohort(self):
        raw = [r for r in capture.a.read() if r["batch"] == 0]
        curves = capture.c.read()
        rows = capture.read()
        with self.assertRaises(ValueError):
            capture.report(rows[:-1], raw, curves)
        with self.assertRaises(ValueError):
            capture.report([rows[0], *rows], raw, curves)
        result = capture.report(rows, raw, curves)
        self.assertEqual(result["approaches"], 320)
        self.assertEqual(
            result["all"]["image"]["clear"] - result["all"]["report_time"]["clear"],
            result["report_to_image"]["gained"] - result["report_to_image"]["lost"],
        )
        self.assertEqual(result["image_minus_start"]["scenes"], [10, 0, 0])

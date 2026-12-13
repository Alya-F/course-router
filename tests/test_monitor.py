import unittest

from scripts.monitor import signals


class SignalTests(unittest.TestCase):
    def test_degradation_and_late_labels(self):
        rows = [dict(request_id=str(n), execution="live", route="/predict", label="order",
                     status=200, latency_ms=3) for n in range(20)]
        labels = [dict(request_id=str(n), label="order" if n < 16 else "refund") for n in range(20)]
        self.assertIsNone(signals(rows, labels[:19], "live")["accuracy"])
        self.assertEqual(signals(rows, labels, "live")["alerts"], [])
        labels[0]["label"] = "course"
        self.assertEqual(signals(rows, labels, "live")["alerts"], ["check_quality"])
        self.assertEqual(signals(rows, labels, "other")["verified"], 0)
        for row in rows[:2]:
            row.update(status=503, latency_ms=300)
        self.assertEqual(signals(rows, labels, "live")["alerts"], ["check_failures", "check_latency"])

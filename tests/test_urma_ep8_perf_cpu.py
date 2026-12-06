import json
import unittest

from summarize_urma_ep8_perf import ROWS, WINDOWS, summarize


def make_logs():
    data = []
    for rank in range(8):
        raw = []
        for rows in ROWS:
            for window in range(1, len(WINDOWS) + 1):
                raw += [999999] * 10 + [1000 * window * rows + rank] * 10
        data.append(json.dumps({"rank": rank, "stage": "transport_perf", "host_rc": 0,
                                "device_status": 0x600D, "detail": 0, "cycles": raw}))
    return data


class AggregateTest(unittest.TestCase):
    def test_rank_max_before_window_mean_and_warmup_trim(self):
        result = summarize(make_logs())
        self.assertEqual(result["cases"][0]["mte"]["rank_max_window_us"], [1.007, 6.007])
        self.assertEqual(result["cases"][0]["urma_auto"]["rank_max_window_us"], [2.007, 5.007])
        self.assertEqual(result["cases"][0]["urma_batch"]["rank_max_window_us"], [3.007, 4.007])
        self.assertEqual(result["cases"][1]["bytes_per_rank"], 163840)

    def test_incomplete_run_is_not_summary(self):
        data = make_logs()
        with self.assertRaisesRegex(ValueError, "missing ranks"):
            summarize(data[1:])
        with self.assertRaisesRegex(ValueError, "unexpected rank"):
            summarize(data + data[:1])
        bad = json.loads(data[0]); bad["cycles"][-1] = 0
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize([json.dumps(bad), *data[1:]])


if __name__ == "__main__":
    unittest.main()

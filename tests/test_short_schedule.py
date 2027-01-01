"""CPU checks for tail averaging on both sides of the sparse Adam cadence change."""
import unittest
from unittest.mock import patch

import torch

from track_1_short import tail_average as tail
from track_1_short.ngram_table import NGRAM_ADAM_PERIOD4_START, is_update_step


class ShortScheduleTest(unittest.TestCase):
    def value_accumulator(self, steps):
        with patch.object(tail.TailAverages, "_own_shard", return_value=torch.zeros(1)), \
                patch.object(tail, "lerp_upcast_"):
            averages = tail.TailAverages(None, 0, is_update_step, steps)
        return next(a for a in averages.accumulators if a.tag == "value-embed-avg")

    def test_original_window_is_unchanged(self):
        for steps in (1194, NGRAM_ADAM_PERIOD4_START + tail.VALUE_EMBED_AVG_WINDOW):
            acc = self.value_accumulator(steps)
            for step in range(steps - acc.window, steps):
                expected = tail.TAIL_AVG_RATE if is_update_step(step) else None
                self.assertEqual(acc.rate(step, steps), expected)

    def test_window_crossing_period_change(self):
        # Keep the transition inside the averaging window for every preset.
        steps = NGRAM_ADAM_PERIOD4_START + min(208, tail.VALUE_EMBED_AVG_WINDOW // 2)
        acc = self.value_accumulator(steps)
        start = NGRAM_ADAM_PERIOD4_START
        self.assertLess(steps - acc.window, start - 4)
        self.assertGreater(steps, start + 4)
        for first in (start - 4, start):
            retained = 1.0
            for step in range(first, first + 4):
                rate = acc.rate(step, steps)
                self.assertEqual(rate is not None, is_update_step(step))
                if rate is not None:
                    retained *= 1.0 - rate
            self.assertAlmostEqual(retained, 1.0 - tail.TAIL_AVG_RATE, places=14)

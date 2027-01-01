import unittest
from collections import Counter
from fractions import Fraction

import numpy as np

from astrodx.audio.timing import grid_offset
from astrodx.chart.ir import ChartData, Path, Segment, Slide, Tap
from astrodx.what.select import _flow_cost, _lost_slides, _star_represses
from astrodx.where.layout import _LayoutTiming, _pressed_again, _raggedness


class FlowTests(unittest.TestCase):
    @staticmethod
    def cost(lanes, gap=0.15):
        groups = [[{"kind": "tap", "ring_offset": lane}] for lane in lanes]
        return _flow_cost(groups, [{"seconds": gap * n} for n in range(len(lanes))], Counter())

    def test_rolls_and_trills_are_preferred_to_zigzags(self):
        roll, trill = self.cost([0, 1, 2, 3, 4, 3, 2, 1]), self.cost([0, 1, 0, 1, 0, 1, 0, 1])
        zigzag, leaps = self.cost([0, 2, 1, 3, 2, 4, 3, 5]), self.cost([0, 2, 5, 7, 1, 4, 6, 0])
        self.assertLess(roll, trill)
        self.assertLess(trill, zigzag)
        self.assertLess(trill, leaps)
        self.assertGreater(self.cost([n % 8 for n in range(16)]), trill)     # but not rolls that never end
        self.assertEqual(self.cost([0, 2, 1, 3, 2, 4], gap=0.4), 0)         # slow hits may go anywhere

    def test_raggedness_sees_a_roll_broken_by_one_tap(self):
        timing = _LayoutTiming(ChartData([(Fraction(0), 200)], []), 0.0, {})
        notes = lambda *buttons: [Tap(Fraction(n, 2), button) for n, button in enumerate(buttons)]
        middle = Fraction(1)
        rolled = _raggedness(notes(1, 8, 7, 6, 5), timing, middle)
        broken = _raggedness(notes(1, 8, 1, 6, 5), timing, middle)
        self.assertEqual(rolled, -3)
        self.assertGreater(broken, rolled)

    def test_a_star_pressed_again_too_soon_is_counted(self):
        star = [{"kind": "slide", "ring_offset": 2}]
        tap = lambda lane: [{"kind": "tap", "ring_offset": lane}]
        at = lambda gap: [{"seconds": 0.0}, {"seconds": gap}]
        self.assertEqual(_star_represses([star, tap(2)], at(0.1)), 1)
        self.assertEqual(_star_represses([star, tap(3)], at(0.1)), 0)
        self.assertEqual(_star_represses([star, tap(2)], at(0.17)), 0)

    def test_no_slide_is_added_where_its_button_is_hit_again_at_once(self):
        timing = _LayoutTiming(ChartData([(Fraction(0), 150)], []), 0.0, {})
        star = Slide(Fraction(4), 2, (Path((Segment("-", 6, length=Fraction(1, 2)),), Fraction(1)),))
        again = lambda beats, button: _pressed_again([star], [Tap(Fraction(4) + beats, button)], timing)
        self.assertTrue(again(Fraction(1, 4), 2))               # 0.1 s later
        self.assertFalse(again(Fraction(1, 2), 2))
        self.assertFalse(again(Fraction(1, 4), 3))
        self.assertFalse(again(-Fraction(1, 4), 2))

    def test_slides_that_would_lose_their_star_are_counted(self):
        slide = {"kind": "slide", "ring_offset": 0, "wait_ticks": 192, "duration_ticks": 96, "end_ring_offset": 3}
        tap = lambda lane: [{"kind": "tap", "ring_offset": lane}]
        anchors = [{"beat_tick": tick} for tick in (0, 192, 288)]
        self.assertEqual(_lost_slides([[slide], tap(5), tap(4)], anchors, 192, 192), 1)
        self.assertEqual(_lost_slides([[slide], tap(0), tap(4)], anchors, 192, 192), 0)     # a tap starts it
        self.assertEqual(_lost_slides([[slide], tap(5)], anchors[:2], 192, 192), 0)         # it ends on no hit

    def test_a_late_grid_is_measured_against_the_attacks(self):
        times = np.arange(0, 120, 0.01)
        attacks = np.exp(-0.5 * (((times - 0.074 + 0.083) % (1 / 6) - 0.083) / 0.008) ** 2)      # eighths at 180
        self.assertAlmostEqual(grid_offset(times, attacks, 180, 0.120), -0.046, delta=0.003)
        self.assertAlmostEqual(grid_offset(times, attacks, 180, 0.074), 0.0, delta=0.003)
        beat = 0.6
        thirds = lambda strength: sum(loud * np.exp(-0.5 * (((times - 0.074 - share * beat + beat / 2) % beat
                                                             - beat / 2) / 0.008) ** 2)
                                      for share, loud in ((0, 1.0), (2 / 3, strength)))
        self.assertAlmostEqual(grid_offset(times, thirds(0.8), 100, 0.120), -0.046, delta=0.003)     # a shuffle
        self.assertIsNone(grid_offset(times, thirds(1.05), 100, 0.120))         # its off-beat is as loud: no telling
        noise = np.random.default_rng(2).random(len(times))
        self.assertIsNone(grid_offset(times, noise, 180, 0.0))
        self.assertIsNone(grid_offset(times, np.zeros(len(times)), 180, 0.0))


if __name__ == "__main__":
    unittest.main()

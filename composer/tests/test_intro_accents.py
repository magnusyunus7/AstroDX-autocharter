import unittest
from fractions import Fraction

import numpy as np

from astrodx.chart.ir import ChartData, Tap
from astrodx.chart.maidata import TimedChart
from astrodx.compose.accents import BreakAccents, SlideAccents
from astrodx.when.density import break_density


class OpeningAndAccentTests(unittest.TestCase):
    def test_lively_opener_survives_quieter_intro(self):
        times = np.arange(4000) / 100
        rms = np.ones(len(times))
        bass = np.ones(len(times))
        rms[600:1900] = 0.82
        bass[600:1900] = 0.73
        scales = break_density(times, rms, bass)
        self.assertEqual(scales[400], 1)
        self.assertLess(scales[1000], 0.65)
        self.assertEqual(scales[2200], 1)

    def test_repeated_lane_requires_an_attack_standing_out_from_its_surroundings(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.02)
        onset[50] = 1.0
        onset[185:216] = 0.96
        onset[200] = 1.0
        mel = np.zeros((400, 80))
        accents = BreakAccents(frames, onset, mel)
        self.assertTrue(accents.supports_repeat(0.5))
        self.assertTrue(accents.supports(2.0))
        self.assertFalse(accents.supports_repeat(2.0))

    def test_slide_accent_needs_a_clear_attack_and_audible_travel(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.05)
        rms = np.ones(400)
        onset[100] = onset[200] = 0.5
        rms[249:277] = 0.02
        accents = SlideAccents(frames, onset, rms, [(Fraction(0), 120), (Fraction(6), 240)])
        self.assertGreater(accents.score(2, 1.0, 1.0, 0.5), 0.9)
        self.assertEqual(accents.score(4, 2.0, 1.0, 0.5), 0.0)
        self.assertGreater(accents.score(6, 2.0, 1.0, 0.5), 0.9)
        self.assertEqual(accents.score(3, 1.5, 1.0, 0.5), 0.0)

    def test_hold_needs_audible_energy_after_the_attack(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.05)
        onset[100] = onset[200] = 0.5
        rms = np.ones(400)
        rms[204:250] = 0.02
        accents = SlideAccents(frames, onset, rms, [(Fraction(0), 120)])
        self.assertGreater(accents.hold_score(2, 1.0, 1.0), 0.9)
        self.assertEqual(accents.hold_score(4, 2.0, 1.0), 0.0)
        self.assertEqual(accents.hold_score(2, 1.0, 0.125), 0.0)

    def test_break_markings_need_audio_attacks_and_preserve_ex(self):
        frames = np.arange(300) / 100
        onset = np.full(300, 0.05)
        onset[50] = 1.0
        mel = np.zeros((300, 80))
        timed = TimedChart(ChartData([(Fraction(0), 120)],
                    [Tap(Fraction(1), 1, brk=True), Tap(Fraction(2), 2, brk=True, ex=True)]), 0, {})
        result, removed = BreakAccents(frames, onset, mel).filter(timed)
        self.assertEqual(removed, 1)
        self.assertTrue(result.chart.notes[0].brk)
        self.assertFalse(result.chart.notes[1].brk)
        self.assertTrue(result.chart.notes[1].ex)

import unittest
from fractions import Fraction

import numpy as np

from astrodx.chart.ir import ChartData, Path, Segment, Slide, Tap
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
        reference = break_density(times, rms, bass)
        scales = break_density(times, rms, bass, np.ones(len(times)))
        self.assertEqual(scales[400], 1)
        self.assertEqual(reference[1000], 0.55)
        self.assertEqual(scales[1000], 0.37)
        self.assertEqual(scales[2200], 1)

    def test_paired_slide_cues_on_doubled_pulses_respect_manual_pacing(self):
        timing = TimedChart(ChartData([(Fraction(0), 114)], []), 0, {})
        frames = np.arange(2400) / 200
        onset = np.full(len(frames), 0.05)
        for cell in range(0, 16, 4):
            for step, attack in ((0, .25), (Fraction(2, 3), .25), (Fraction(4, 3), .25), (Fraction(8, 3), .6)):
                seconds = timing.audio_seconds(cell + step)
                onset[np.abs(frames - seconds) < .012] = attack
        accents = SlideAccents(frames, onset, np.ones(len(frames)), timing.chart.tempo)
        doubled = frozenset(range(0, 16, 2))
        self.assertFalse(accents.paired_slide_starts(timing, 16, 12, ()))
        cues = accents.paired_slide_starts(timing, 16, 12, (), doubled)
        self.assertEqual(cues, {Fraction(0): 2, Fraction(4): 2, Fraction(8): 2})
        protected = ((0, timing.audio_seconds(4)),)
        self.assertNotIn(Fraction(0), accents.paired_slide_starts(timing, 16, 12, protected, doubled))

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

    def test_rapid_repeat_needs_two_distinct_attacks_with_similar_spectra(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.05)
        onset[[50, 60, 70]] = 1.0
        mel = np.zeros((400, 80))
        mel[50:54, :4] = mel[60:64, :4] = 2
        mel[70:74, 20:24] = 2
        accents = BreakAccents(frames, onset, mel)
        self.assertTrue(accents.supports_repeat_pair(0.50, 0.60))
        self.assertFalse(accents.supports_repeat_pair(0.60, 0.70))
        self.assertFalse(accents.supports_repeat_pair(0.50, 0.54))
        self.assertFalse(accents.supports_repeat_pair(0.70, 0.80))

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

    def test_slide_accent_prefers_a_landing_on_a_clear_attack(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.10)
        onset[50] = onset[150] = 0.20
        onset[225] = 0.22
        accents = SlideAccents(frames, onset, np.ones(400), [(Fraction(0), 120)])

        self.assertGreater(accents.score(3, 1.5, 1.0, 0.5), accents.score(1, 0.5, 1.0, 0.5))
        self.assertEqual(accents.score(7, 3.5, 1.0, 0.5), 0.0)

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

    def test_breaks_need_bass_and_onset_on_the_same_attack(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.05)
        onset[10:45] = 1.0
        onset[97] = onset[149] = 0.8
        mel = np.zeros((400, 80))
        mel[103, :7] = mel[150, :7] = 1.0
        accents = BreakAccents(frames, onset, mel)

        self.assertTrue(accents.supports(1.0))
        self.assertFalse(accents.supports_break(1.0))
        self.assertTrue(accents.supports_break(1.5))

    def test_break_filter_checks_each_slide_landing_and_keeps_each_path(self):
        frames = np.arange(400) / 100
        onset = np.full(400, 0.05)
        onset[100] = 1.0
        first = Path((Segment("-", 3, length=Fraction(1, 2)),), brk=True)
        second = Path((Segment("-", 5, length=Fraction(1)),), brk=True)
        slide = Slide(Fraction(0), 1, (first, second))
        timed = TimedChart(ChartData([(Fraction(0), 120)], [slide]), 0, {})

        result, removed = BreakAccents(frames, onset, np.zeros((400, 80))).filter(timed)

        self.assertEqual(removed, 1)
        kept, = result.chart.notes
        self.assertEqual(kept.paths[0].segments, first.segments)
        self.assertFalse(kept.paths[0].brk)
        self.assertEqual(kept.paths[1], second)

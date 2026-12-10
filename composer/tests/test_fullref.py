import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

from astrodx.chart.ir import Hold, Tap, Touch, TouchHold
from astrodx.compose import fullref
from astrodx.where.layout import EMPTY_HANDS, _LayoutTiming, _actions, _schedule
from astrodx.where.rules import has_pad_conflict
from astrodx.chart.ir import ChartData

TEMPO = [(Fraction(0), 120)]


def phrase(title, buttons, level=13.0):
    notes = [Tap(Fraction(beat), buttons[beat % len(buttons)]) for beat in range(16)]
    return {"title": title, "start_bar": 10, "level": level, "bpm": 120, "notes": notes}


class FakeIndex:
    def __init__(self, entries):
        self.entries = entries

    def query(self, vector, top=8, exclude_titles=()):
        excluded = {title.casefold() for title in exclude_titles}
        return [(0.9, entry) for entry in self.entries if entry["title"].casefold() not in excluded][:top]


def when(beats):
    return {"ticks_per_beat": 4, "moments": [{"beat_tick": 4 * beat} for beat in range(beats)]}


class ReferenceOnlyTests(unittest.TestCase):
    def compose(self, entries, bars=8, level=13.0, excluded=(), touch_holds=0):
        with mock.patch.object(fullref, "phrase_notes", lambda entry: list(entry["notes"])):
            return fullref.compose_from_references(FakeIndex(entries), np.ones((bars, 4)), when(4 * bars), level,
                                                   TEMPO, 0.0, 2.0 * bars + 1, excluded=excluded,
                                                   touch_holds=touch_holds)

    def test_a_phrase_with_a_touch_hold_wins_while_the_level_wants_one(self):
        plain = phrase("Plain", [1, 2, 3, 2])
        held = phrase("Held", [1, 2, 3, 2])
        held["notes"] = [*held["notes"], TouchHold(Fraction(4), "C", Fraction(1))]
        for wanted, title in ((0, "Plain"), (1, "Held")):
            _, report = self.compose([plain, held], bars=4, touch_holds=wanted)
            self.assertEqual(report["phrase_reuse"][0]["source"].split(" [")[0], title)
        timed, report = self.compose([held], bars=4, touch_holds=0)
        self.assertNotIn("touchhold", report["note_types"])
        self.assertEqual(report["phrase_reuse"][0]["source"], "Held [13.0] bar 10, first 1 bar")

    def test_every_note_comes_from_a_reference_phrase_used_once(self):
        timed, report = self.compose([phrase("First", [1, 2, 3, 2]), phrase("Second", [5, 6, 7, 6])])
        self.assertEqual(report["bars_from_references"], 8)
        self.assertEqual(report["note_count"], 32)
        self.assertEqual({item["source"].split(" [")[0] for item in report["phrase_reuse"]}, {"First", "Second"})
        self.assertEqual(len(report["phrase_reuse"]), 2)
        self.assertTrue(all(isinstance(note, Tap) for note in timed.chart.notes))

    def test_charts_far_from_the_level_and_excluded_songs_are_not_used(self):
        _, report = self.compose([phrase("Easy", [1, 2], level=8.0), phrase("Own", [3, 4])], excluded=("Own",))
        self.assertEqual(report["phrase_reuse"], [])
        self.assertEqual(report["note_count"], 0)

    def test_a_clash_inside_one_phrase_is_written_but_not_between_two(self):
        actions = _actions([TouchHold(Fraction(0), "C", Fraction(2)), Touch(Fraction(1), "C")],
                           _LayoutTiming(ChartData(TEMPO, []), 0.0, {}))
        self.assertFalse(has_pad_conflict(actions, {0: 1, 1: 1}))
        self.assertTrue(has_pad_conflict(actions, {0: 1, 1: 2}))
        self.assertFalse(has_pad_conflict(actions, frozenset({0, 1})))


class RhythmFitTests(unittest.TestCase):
    def test_off_beat_hits_count_most_and_must_land_on_the_music(self):
        timing = _LayoutTiming(ChartData(TEMPO, []), 0.0, {})
        planned = {Fraction(0), Fraction(1)}
        onsets = [0.75]                                   # beat 1.5 at 120 BPM
        beats = [Fraction(0), Fraction(1), Fraction(3, 2), Fraction(5, 4)]
        self.assertAlmostEqual(fullref.rhythm_fit(beats, planned, timing, onsets), 2.0 / 3.5)
        self.assertEqual(fullref.rhythm_fit(beats, planned, timing, None), 1.0)
        self.assertEqual(fullref.onset_peaks([0, 1, 2, 3, 4], [0, 0, 5, 0, 0]), [2.0])


class SeamTests(unittest.TestCase):
    def setUp(self):
        self.timing = _LayoutTiming(ChartData(TEMPO, []), 0.0, {})

    def test_an_authored_stream_the_generator_would_refuse_passes_at_a_seam(self):
        stream = [Tap(Fraction(index, 8), button) for index, button in enumerate([1, 5, 3, 7, 1, 5])]
        actions = _actions(stream, self.timing)
        strict = _schedule(actions, EMPTY_HANDS)
        self.assertFalse(strict and len(strict[0][2]) == len(actions))
        self.assertIsNotNone(fullref._seam_cost(actions))

    def test_a_seam_that_needs_four_hands_is_refused(self):
        before = fullref.State(1, 0.0, notes=(Tap(Fraction(0), 1), Tap(Fraction(0), 5)), groups=(1, 1))
        crowded = [Tap(Fraction(1, 16), 3), Tap(Fraction(1, 16), 7)]
        spaced = [Tap(Fraction(1), 3), Tap(Fraction(1), 7)]
        self.assertIsNone(fullref._join(before, crowded, 2, self.timing))
        self.assertIsNotNone(fullref._join(before, spaced, 2, self.timing))

    def test_a_press_while_two_holds_of_the_other_phrase_last_is_refused(self):
        holds = (Hold(Fraction(0), 1, Fraction(2)), Hold(Fraction(0), 5, Fraction(2)))
        before = fullref.State(1, 0.0, notes=holds, groups=(1, 1))
        self.assertIsNone(fullref._join(before, [Tap(Fraction(1), 3)], 2, self.timing))
        self.assertIsNotNone(fullref._join(before, [Tap(Fraction(5, 2), 3)], 2, self.timing))


if __name__ == "__main__":
    unittest.main()

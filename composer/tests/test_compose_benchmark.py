import unittest
from fractions import Fraction
from types import SimpleNamespace

from astrodx.chart.ir import ChartData, Hold, Tap, Touch
from astrodx.chart.maidata import TimedChart
from astrodx.compose.benchmark import _partition, _profile


class BenchmarkTests(unittest.TestCase):
    def test_note_type_pacing_counts_chord_contacts_in_their_own_lanes(self):
        timed = TimedChart(ChartData([(Fraction(0), 120)], [
            Tap(Fraction(0), 1), Touch(Fraction(0), "C"),
            Hold(Fraction(10), 3, Fraction(1)), Tap(Fraction(20), 5),
        ]), 0.0, {})
        anchors, profile = _profile(timed, 10)

        self.assertEqual(anchors, [0.0, 5.0])
        self.assertEqual(profile["chords"], 1)
        self.assertEqual(profile["anchors_per_five_seconds"], [1, 1])
        self.assertEqual(profile["notes_per_five_seconds"], {"tap": [1, 0], "touch": [1, 0], "hold": [0, 1]})

    def test_holdout_excludes_all_versions_in_the_same_song_group(self):
        examples = [SimpleNamespace(song=title, group=group) for title, group in [
            ("Example [DX]", "a"), ("Alternate title", "a"), ("Different song", "b"),
            ("Another song", "c"), ("Third song", "d"),
        ]]
        requested, training, excluded = _partition(examples, [" EXAMPLE "])
        self.assertEqual(requested, {"example"})
        self.assertEqual([song.group for song in training], ["b", "c", "d"])
        self.assertEqual(excluded, ["Alternate title", "Example [DX]"])

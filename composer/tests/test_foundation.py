import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from astrodx.chart.ir import ChartData, Path as SlidePath, Segment, Slide, same_notes
from astrodx.chart.maidata import Difficulty, Maidata, TimedChart, read_maidata
from astrodx.chart.parse import ParseError
from astrodx.dataset.alignment import FRAME_SECONDS, assess
from astrodx.dataset.audit import assign_splits

FIXTURE = Path(__file__).parent / "fixtures" / "tempo-change.txt"


class ChartFoundation(unittest.TestCase):
    def test_tempo_change_roundtrip(self):
        document = read_maidata(FIXTURE.read_text(encoding="utf-8"))
        [difficulty] = document.difficulties
        chart = document.parse(difficulty)
        self.assertEqual(chart.chart.tempo, [(Fraction(0), 120), (Fraction(4), 180)])
        self.assertAlmostEqual(chart.audio_seconds(Fraction(0)), -0.125)
        self.assertAlmostEqual(chart.audio_seconds(Fraction(4)), 1.875)
        self.assertAlmostEqual(chart.audio_seconds(Fraction(5)), 1.875 + 1 / 3)
        reproduced = read_maidata(document.export_difficulty(difficulty, chart))
        [exported] = reproduced.difficulties
        decoded = reproduced.parse(exported)
        self.assertEqual((exported.slot, exported.level), (5, "13+"))
        self.assertEqual(decoded.first, chart.first)
        self.assertEqual(decoded.chart.tempo, chart.chart.tempo)
        self.assertTrue(same_notes(decoded.chart.notes, chart.chart.notes))

    def test_detected_numeric_timing_exports_as_simai_numbers(self):
        bpm, first = np.float64(157.3333), np.float64(0.0275)
        path = SlidePath((Segment("-", 4, length=Fraction(1, 2)),), wait=Fraction(3, 4))
        slide = Slide(Fraction(0), 1, (path,))
        timed = TimedChart(ChartData([(Fraction(0), bpm)], [slide]), first, {})
        document = Maidata("", "Detected timing", first, None, ())

        text = document.export_difficulty(Difficulty(5, "13+", ""), timed)
        self.assertIn("&first=0.0275", text)
        self.assertIn("(157.3333)", text)
        reproduced = read_maidata(text)
        [difficulty] = reproduced.difficulties
        parsed = reproduced.parse(difficulty)
        self.assertEqual(parsed.first, first)
        self.assertEqual(parsed.chart.tempo, timed.chart.tempo)
        self.assertTrue(same_notes(parsed.chart.notes, timed.chart.notes))

    def test_duplicate_header_and_unusable_offset(self):
        with self.assertRaises(ParseError):
            read_maidata("&first=0\n&first=1")
        with self.assertRaises(ParseError):
            read_maidata("&first=nan")

    def test_high_precision_bpm_survives(self):
        document = read_maidata("&inote_5=(123.4567890123){4}1,\nE")
        [difficulty] = document.difficulties
        self.assertIn("(123.4567890123)", document.parse(difficulty).roundtrip())


class DatasetFoundation(unittest.TestCase):
    def test_titles_hashes_and_aliases_group_transitively(self):
        songs = [
            {"title": "Example", "audio_sha256": "a", "song_group": None},
            {"title": "EXAMPLE [DX]", "audio_sha256": "b", "song_group": None},
            {"title": "Alternate title", "audio_sha256": "b", "song_group": "catalog-15"},
            {"title": "Different encode", "audio_sha256": "c", "song_group": "catalog-15"},
        ]
        assign_splits(songs)
        self.assertEqual(len({(song["split_group"], song["split"]) for song in songs}), 1)

    def test_shift_diagnostics_only_use_in_bounds_events(self):
        envelope = np.zeros(3200)
        frames = np.arange(30, 3100, 43)
        envelope[frames + 5] = 1
        report = assess(envelope, [-1, *(frames * FRAME_SECONDS), 40], 3200 * FRAME_SECONDS, 180)
        self.assertEqual(report["outside_audio"], 2)
        self.assertAlmostEqual(report["global"]["shift_ms"], 50, delta=1)
        self.assertFalse(report["global"]["edge"])
        self.assertTrue(all(item["shift_ms"] == report["global"]["shift_ms"]
                            for item in report["windows"]))

    def test_silent_audio_does_not_suggest_a_shift(self):
        report = assess(np.zeros(3200), np.arange(1, 30), 3200 * FRAME_SECONDS, 180)
        self.assertIsNone(report["global"]["shift_ms"])

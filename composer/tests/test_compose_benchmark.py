import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

from astrodx.chart.ir import ChartData, Hold, Path, Segment, Slide, Tap, Touch
from astrodx.chart.maidata import TimedChart
from astrodx.compose.benchmark import _partition, _profile, _reference_grid_coverage
from astrodx.compose.pipeline import _choose_timing


class BenchmarkTests(unittest.TestCase):
    def test_automatic_timing_checks_model_pacing_before_manual_edits(self):
        model = {"training_level_range": [13.5, 14.5]}
        overrides = ((1, 5, 0),)
        for level, trained_hits, automatic, expected in (
            (14, 160, True, "model_pacing"),
            (14, 120, True, None),
            (14, 160, False, None),
            (13, 120, True, "outside_training_range"),
        ):
            with self.subTest(level=level, trained_hits=trained_hits, automatic=automatic):
                def plan(_, selected, *args, density_windows=(), **kwargs):
                    hits = trained_hits if selected is model else 100
                    return {"moments": [{"phrase": "active"}] * hits, "edits": density_windows}

                with patch("astrodx.compose.pipeline.plan_audio_timing", side_effect=plan):
                    timed, selected, _, reason = _choose_timing(None, model, level, "song", overrides, (),
                                                               automatic=automatic)
                self.assertIs(selected, None if expected else model)
                self.assertEqual(reason, expected)
                self.assertEqual(timed["edits"], overrides)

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

    def test_paired_slides_and_hold_slide_chords_keep_distinct_patterns(self):
        route = Path((Segment("-", 4, length=Fraction(1, 2)),))
        timed = TimedChart(ChartData([(Fraction(0), 120)], [
            Slide(Fraction(0), 1, (route,)), Slide(Fraction(0), 6, (route,)),
            Slide(Fraction(10), 1, (route,)), Hold(Fraction(10), 2, Fraction(1)),
        ]), 0.0, {})
        _, profile = _profile(timed, 10)

        self.assertEqual(profile["chord_types"], {"slide+slide": 1, "hold+slide": 1})
        self.assertEqual(profile["chords_per_five_seconds"], {"slide+slide": [1, 0], "hold+slide": [0, 1]})
        self.assertEqual(profile["paired_slide_head_seconds"], [0.0])
        self.assertEqual(profile["slide_shapes_by_segment_beats"], {"-": {"1/2": 3}})

    def test_reference_grid_coverage_distinguishes_exact_and_nearby_hits(self):
        reference = TimedChart(ChartData([(Fraction(0), 120)], []), 0.0, {})
        self.assertEqual(_reference_grid_coverage(reference, [0.0, 0.1], 1), {
            "exact_matches": 1, "matches_within_25ms": 2, "reference_anchors": 2,
        })

    def test_rapid_ring_repeats_exclude_touch_and_headless_slides(self):
        route = Path((Segment("-", 4, length=Fraction(1, 2)),))
        timed = TimedChart(ChartData([(Fraction(0), 120)], [
            Tap(Fraction(19, 2), 1), Touch(Fraction(19, 2), "C"),
            Tap(Fraction(39, 4), 1), Touch(Fraction(39, 4), "C"),
            Slide(Fraction(10), 1, (route,), head="none"), Tap(Fraction(10), 2),
            Hold(Fraction(41, 4), 2, Fraction(1, 2)), Tap(Fraction(12), 2),
        ]), 0.0, {})
        _, profile = _profile(timed, 10)

        self.assertEqual(profile["rapid_ring_repeats"], 2)
        self.assertEqual(profile["rapid_ring_repeats_per_five_seconds"], [1, 1])

    def test_holdout_excludes_all_versions_in_the_same_song_group(self):
        examples = [SimpleNamespace(song=title, group=group) for title, group in [
            ("Example [DX]", "a"), ("Alternate title", "a"), ("Different song", "b"),
            ("Another song", "c"), ("Third song", "d"),
        ]]
        requested, training, excluded = _partition(examples, [" EXAMPLE "])
        self.assertEqual(requested, {"example"})
        self.assertEqual([song.group for song in training], ["b", "c", "d"])
        self.assertEqual(excluded, ["Alternate title", "Example [DX]"])

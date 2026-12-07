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
        model = {"training_level_range": [10, 15], "difficulty_step": 1.12}
        overrides = ((1, 5, 0),)
        for level, trained_hits, automatic, expected in (
            (14, 160, True, "model_pacing"),
            (14, 120, True, None),
            (14, 160, False, None),
            (9.5, 120, True, "outside_training_range"),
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

    def test_automatic_uses_the_same_pacing_decision_at_neighboring_levels(self):
        model = {"training_level_range": [13.5, 15], "difficulty_step": 1.12}
        simulated = {
            13: (450, 300),
            13.5: (540, 350),
            14: (590, 405),
        }

        def plan(_, selected, level, *args, **kwargs):
            audio, trained = simulated[level]
            return {"moments": [{"phrase": "active"}] * (trained if selected is model else audio)}

        with patch("astrodx.compose.pipeline.plan_audio_timing", side_effect=plan):
            for level, budget in ((13.5, 540), (14, 590)):
                timed, selected, _, reason = _choose_timing(None, model, level, "song", (), (), automatic=True)
                self.assertIsNone(selected)
                self.assertEqual(reason, "model_pacing")
                self.assertEqual(len(timed["moments"]), budget)

    def test_automatic_checks_both_training_range_boundaries(self):
        model = {"training_level_range": [11, 14.5], "difficulty_step": 1.12}
        for low, high, rejected in ((110, 290, True), (175, 390, True), (175, 290, False)):
            with self.subTest(low=low, high=high):
                simulated = {
                    10.5: (165, 100), 11: (180, low), 13.5: (284, 213),
                    14: (312, 242), 14.5: (341, high), 15: (374, 0),
                }

                def plan(_, selected, level, *args, **kwargs):
                    audio, trained = simulated[level]
                    return {"moments": [{"phrase": "active"}] * (trained if selected is model else audio)}

                with patch("astrodx.compose.pipeline.plan_audio_timing", side_effect=plan):
                    timed, selected, _, reason = _choose_timing(None, model, 14, "song", (), (), automatic=True)
                self.assertIs(selected, None if rejected else model)
                self.assertEqual(reason, "model_pacing" if rejected else None)
                self.assertEqual(len(timed["moments"]), 312 if rejected else 242)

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

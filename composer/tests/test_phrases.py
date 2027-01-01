import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np

from astrodx.chart.ir import ChartData, Path, Segment, Slide, Tap, Touch, TouchHold
from astrodx.phrases.repeats import copied_repeats, repeat_plan, repeated_bars
from astrodx.where.layout import (Layout, _LayoutTiming, _actions, _apply_reuse, _drop_blurred_stars, _drop_untriggered_landings,
                                  _finish_touch_holds, _finish_trigger_taps, _schedule, _slide_spans, EMPTY_HANDS,
                                  arrangeable)
from astrodx.where.rules import has_pad_conflict
from astrodx.chart.ir import Hold
from astrodx.where.transform import scale_note, transform_note

TEMPO = [(Fraction(0), 120)]


def timing():
    return _LayoutTiming(ChartData(TEMPO, []), 0.0, {})


def slide(beat, start, end, shape="-", wait=Fraction(1), length=Fraction(1, 2)):
    return Slide(Fraction(beat), start, (Path((Segment(shape, end, length=length),), wait),))


def layout(notes):
    ordered = ChartData(TEMPO, list(notes)).canonical().notes
    _, hands, schedule = _schedule(_actions(ordered, timing()), EMPTY_HANDS)[0]
    return Layout(notes=tuple(ordered), hands=hands, schedule=schedule)


class TransformTests(unittest.TestCase):
    def test_mirror_swaps_left_and_right_and_turning_direction(self):
        self.assertEqual(transform_note(Tap(Fraction(0), 1), mirror=True).button, 8)
        mirrored = transform_note(slide(0, 1, 3, shape="cw"), mirror=True)
        self.assertEqual((mirrored.start, mirrored.paths[0].segments[0].end, mirrored.paths[0].segments[0].shape),
                         (8, 6, "ccw"))
        self.assertEqual(transform_note(Touch(Fraction(0), "D2"), mirror=True).sensor, "D8")
        self.assertEqual(transform_note(Touch(Fraction(0), "D1"), mirror=True).sensor, "D1")
        self.assertEqual(transform_note(Touch(Fraction(0), "C"), mirror=True).sensor, "C")

    def test_rotation_and_shift(self):
        moved = transform_note(slide(1, 7, 1), rotation=4, shift=Fraction(8))
        self.assertEqual((moved.beat, moved.start, moved.paths[0].segments[0].end), (Fraction(9), 3, 5))
        self.assertEqual(transform_note(Touch(Fraction(0), "E8"), rotation=1).sensor, "E1")


class TriggerTapTests(unittest.TestCase):
    def test_a_tap_on_the_star_pad_at_launch_is_the_press_that_drags_it(self):
        notes = [slide(0, 1, 5), Tap(Fraction(1), 1)]
        actions = _actions(notes, timing())
        self.assertFalse(any(action.kind == "tap" for action in actions))
        self.assertFalse(has_pad_conflict(actions))
        self.assertTrue(_schedule(actions, EMPTY_HANDS))

    def test_the_lone_tap_at_launch_moves_onto_the_star_pad(self):
        start = layout([slide(0, 1, 5), Tap(Fraction(1, 2), 7), Tap(Fraction(1), 3), Tap(Fraction(2), 6)])
        result = _finish_trigger_taps(start, timing(), frozenset())
        self.assertIn(Tap(Fraction(1), 1), result.notes)
        self.assertNotIn(Tap(Fraction(1), 3), result.notes)
        self.assertIn((0, "trigger_tap"), result.adjustments)

    def test_no_trigger_that_would_make_a_jack_on_the_star_pad(self):
        # {16}8/4-7[8:1],,4,,4,,4b : the launch tap sits between taps on 4 already.
        start = layout([slide(0, 4, 7), Tap(Fraction(1, 2), 4), Tap(Fraction(1), 6), Tap(Fraction(3, 2), 2)])
        self.assertEqual(_finish_trigger_taps(start, timing(), frozenset()).notes, start.notes)

    def test_authored_phrases_keep_their_taps(self):
        start = layout([slide(0, 1, 5), Tap(Fraction(1, 2), 7), Tap(Fraction(1), 3), Tap(Fraction(2), 6)])
        locked = replace(start, locked=((Fraction(0), Fraction(4)),))
        self.assertEqual(_finish_trigger_taps(locked, timing(), frozenset()).notes, start.notes)

    def test_a_star_whose_button_is_hit_again_at_once_becomes_a_tap(self):
        fast = _LayoutTiming(ChartData([(Fraction(0), 150)], []), 0.0, {})         # a quarter beat is 0.1 s
        start = layout([slide(0, 4, 7), Tap(Fraction(1, 4), 4), Tap(Fraction(3), 2)])
        result = _drop_blurred_stars(start, fast, frozenset())
        self.assertIn(Tap(Fraction(0), 4), result.notes)
        self.assertIn((0, "blurred_star_to_tap"), result.adjustments)
        self.assertEqual(_drop_blurred_stars(start, timing(), frozenset()).notes, start.notes)     # 0.125 s is enough

    def test_a_slide_that_starts_on_its_own_and_lands_on_a_hit_becomes_a_tap(self):
        # {8}1^4[8:1],8,7,1 : the hit at the slide's end lands with it.
        start = layout([slide(0, 1, 4, shape="^"), Tap(Fraction(1, 2), 8),
                        Tap(Fraction(1), 7), Tap(Fraction(3, 2), 1)])
        dropped = _drop_untriggered_landings(start, timing(), frozenset())
        self.assertFalse(any(isinstance(note, Slide) for note in dropped.notes))
        self.assertIn(Tap(Fraction(0), 1), dropped.notes)

    def test_a_triggered_slide_keeps_its_landing_hit(self):
        start = layout([slide(0, 1, 4, shape="^"), Tap(Fraction(1), 1), Tap(Fraction(3, 2), 7)])
        self.assertEqual(_drop_untriggered_landings(start, timing(), frozenset()).notes, start.notes)


class ReuseTests(unittest.TestCase):
    def test_a_repeated_section_reuses_the_earlier_phrase_mirrored(self):
        phrase = [Tap(Fraction(beat), button) for beat, button in ((0, 1), (1, 2), (2, 3), (3, 4))]
        later = [Tap(Fraction(16 + beat), 5) for beat in (0, 1, 2, 3)]
        start = layout([*phrase, *later])
        reuse = [{"kind": "repeat", "target_bar": 4, "source_bar": 0, "bars": 1, "run": 0}]
        result, report = _apply_reuse(start, timing(), reuse, frozenset(), cutoff=60.0)
        copied = sorted((note.beat, note.button) for note in result.notes if note.beat >= 16)
        self.assertEqual(copied, [(Fraction(16), 8), (Fraction(17), 7), (Fraction(18), 6), (Fraction(19), 5)])
        self.assertEqual(report[0]["mirror"], True)

    def test_a_phrase_much_denser_than_the_plan_is_not_reused(self):
        start = layout([Tap(Fraction(beat, 2), 1 + beat % 2 * 4) for beat in range(8)]
                       + [Tap(Fraction(16), 5)])
        reuse = [{"kind": "repeat", "target_bar": 4, "source_bar": 0, "bars": 1, "run": 0}]
        result, report = _apply_reuse(start, timing(), reuse, frozenset(), cutoff=60.0)
        self.assertEqual(report, [])
        self.assertEqual(result.notes, start.notes)

    def test_retrieved_notes_are_placed_at_their_target_bar(self):
        start = layout([Tap(Fraction(beat), 2) for beat in (4, 5, 6, 7)])
        notes = [Tap(Fraction(beat), button) for beat, button in ((0, 1), (1, 3), (2, 5), (3, 7))]
        reuse = [{"kind": "retrieved", "target_bar": 1, "bars": 1, "notes": notes, "source": "Song bar 8"}]
        result, report = _apply_reuse(start, timing(), reuse, frozenset(), cutoff=60.0)
        self.assertEqual(sorted((note.beat, note.button) for note in result.notes),
                         [(Fraction(4), 1), (Fraction(5), 3), (Fraction(6), 5), (Fraction(7), 7)])
        self.assertEqual(report[0]["source"], "Song bar 8")


class RetrievedChoiceTests(unittest.TestCase):
    def test_the_next_choice_is_tried_and_each_reference_phrase_is_used_once(self):
        start = layout([Tap(Fraction(beat), 2 + beat % 2 * 4) for beat in (4, 5, 6, 7, 12, 13, 14, 15)])
        dense = [Tap(Fraction(beat, 4), 1 + beat % 2 * 4) for beat in range(16)]
        fitting = [Tap(Fraction(beat), button) for beat, button in ((0, 1), (1, 3), (2, 5), (3, 7))]
        choice = lambda notes, key: {"notes": notes, "source": f"{key[0]} bar {key[1]}", "source_key": key}
        reuse = [{"kind": "retrieved", "target_bar": 1, "bars": 1,
                  "choices": [choice(dense, ("A", 0)), choice(fitting, ("B", 8))]},
                 {"kind": "retrieved", "target_bar": 3, "bars": 1,
                  "choices": [choice(fitting, ("B", 9)), choice(fitting, ("C", 2))]}]
        _, report = _apply_reuse(start, timing(), reuse, frozenset(), cutoff=60.0)
        self.assertEqual([entry["source"] for entry in report], ["B bar 8", "C bar 2"])


class AuthoredSlideTests(unittest.TestCase):
    def test_authored_slides_keep_shapes_the_generator_avoids(self):
        circle = slide(0, 1, 1, shape="cw", length=Fraction(2))
        quick_across = slide(0, 1, 5, length=Fraction(1, 2))
        for note in (circle, quick_across):
            self.assertFalse(_slide_spans(note, timing()))
            self.assertTrue(_slide_spans(note, timing(), {(note.beat, note.start)}))
        self.assertTrue(_actions([circle], timing()))

    def test_scaling_keeps_times_in_seconds(self):
        doubled = scale_note(slide(1, 1, 5, wait=Fraction(1), length=Fraction(1, 2)), 2)
        self.assertEqual((doubled.beat, doubled.paths[0].wait, doubled.paths[0].segments[0].length),
                         (Fraction(2), Fraction(2), Fraction(1)))
        self.assertEqual(scale_note(Hold(Fraction(1), 3, Fraction(1)), Fraction(1, 2)).length, Fraction(1, 2))


class UnsupportedNoteTests(unittest.TestCase):
    def test_a_retrieved_phrase_with_notes_outside_the_hand_model_is_left_out(self):
        start = layout([Tap(Fraction(beat), 2) for beat in (4, 5, 6, 7)])
        two_paths = Slide(Fraction(3), 1, (Path((Segment("-", 5, length=Fraction(1, 2)),)),
                                           Path((Segment("-", 3, length=Fraction(1, 2)),))))
        notes = [Tap(Fraction(0), 1), Tap(Fraction(1), 3), Tap(Fraction(2), 5), two_paths]
        reuse = [{"kind": "retrieved", "target_bar": 1, "bars": 1, "notes": notes, "source": "Song bar 8"}]
        result, report = _apply_reuse(start, timing(), reuse, frozenset(), cutoff=60.0)
        self.assertEqual((result.notes, report), (start.notes, []))
        self.assertFalse(arrangeable(two_paths))
        self.assertTrue(arrangeable(slide(0, 1, 5)))

    def test_a_touch_hold_keeps_one_hand_on_its_sensor(self):
        hold = TouchHold(Fraction(0), "C", Fraction(2))
        self.assertTrue(arrangeable(hold))
        (action,) = _actions([hold], timing())
        self.assertAlmostEqual(action.end, 1.0)
        self.assertTrue(has_pad_conflict(_actions([hold, Touch(Fraction(1), "C")], timing())))
        self.assertTrue(_schedule(_actions([hold, Tap(Fraction(1), 3)], timing()), EMPTY_HANDS))


class RepeatDetectionTests(unittest.TestCase):
    def test_bars_that_repeat_a_passage_map_to_its_nearest_earlier_occurrence(self):
        rng = np.random.default_rng(1)
        verse, chorus = rng.normal(size=(8, 16)), rng.normal(size=(8, 16))
        song = np.vstack([verse, chorus, rng.normal(size=(8, 16)), chorus, chorus])
        matches = repeated_bars(song)
        self.assertEqual(matches[24], (8, matches[24][1]))
        self.assertEqual(matches[32][0], 24)
        plan = repeat_plan(song)
        self.assertEqual([(item["target_bar"], item["source_bar"], item["bars"]) for item in plan],
                         [(24, 8, 4), (28, 12, 4), (32, 24, 4), (36, 28, 4)])
        self.assertEqual(len({item["run"] for item in plan[:2]}), 1)


if __name__ == "__main__":
    unittest.main()


class TouchHoldPassTests(unittest.TestCase):
    def test_a_lone_hit_before_a_rest_becomes_a_touch_hold_on_c(self):
        notes = [Tap(Fraction(beat), 1 + beat % 8) for beat in range(0, 4)] +                 [Tap(Fraction(4), 3), Tap(Fraction(7), 5), Tap(Fraction(8), 6)]
        result = _finish_touch_holds(layout(notes), timing(), None, 1, frozenset())
        holds = [note for note in result.notes if isinstance(note, TouchHold)]
        self.assertEqual(len(holds), 1)
        self.assertEqual((holds[0].beat, holds[0].sensor, holds[0].length, holds[0].fw),
                         (Fraction(4), "C", Fraction(2), True))
        self.assertNotIn(Tap(Fraction(4), 3), result.notes)

    def test_no_touch_hold_without_room_or_inside_an_authored_phrase(self):
        busy = layout([Tap(Fraction(beat, 2), 1 + beat % 8) for beat in range(16)])
        self.assertEqual(_finish_touch_holds(busy, timing(), None, 2, frozenset()).notes, busy.notes)
        rest = layout([Tap(Fraction(4), 3), Tap(Fraction(7), 5)])
        locked = replace(rest, locked=((Fraction(4), Fraction(8)),))
        self.assertEqual(_finish_touch_holds(locked, timing(), None, 1, frozenset()).notes, rest.notes)


class CopiedRepeatTests(unittest.TestCase):
    def test_only_the_closest_quarter_of_repeats_is_copied(self):
        plan = [{"kind": "repeat", "target_bar": 8 * index, "source_bar": 0, "bars": 4, "similarity": value}
                for index, value in enumerate((0.95, 0.7, 0.85, 0.6, 0.9, 0.75, 0.82, 0.65))]
        self.assertEqual([item["similarity"] for item in copied_repeats(plan)], [0.95, 0.9])

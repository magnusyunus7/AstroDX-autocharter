import unittest
from unittest import mock
from fractions import Fraction

from astrodx.chart.ir import ChartData, Path, Segment, Slide, Tap
from astrodx.where.layout import (EMPTY_HANDS, Action, Hand, Layout, _LayoutTiming, _actions, _easiest_first,
                                  _finish_spaced_slides, _hand_cost, _schedule, arrange)

from test_where import document, tap, window

LEFT, RIGHT = 0, 1


def timing(linked=True):
    made = _LayoutTiming(ChartData([(Fraction(0), 120.0)], []), 0.0, {})
    made.linked_hands = linked
    return made


def act(start, button, kind="tap", destination=None, length=0.09):
    return Action(start, start + length, button - 1, (destination or button) - 1, kind, linked=True)


class HandOverTests(unittest.TestCase):
    def crossed(self, action, side=RIGHT, now=1.0):
        """The right hand ended a slide on button 6 just now; the left hand has been on 7 for a while."""
        return _hand_cost((Hand(now - 2, 6), Hand(now - 0.1, 5, slid=True)), action, side)

    def test_a_crossed_hand_goes_on_best_with_a_slide_from_where_it_is(self):
        home = self.crossed(act(1.0, 6, "star"))
        self.assertLess(home, self.crossed(act(1.0, 6)))
        self.assertLess(home, self.crossed(act(1.0, 2)))
        self.assertLess(self.crossed(act(1.0, 5, "star")), self.crossed(act(1.0, 7)))
        tapped = _hand_cost((Hand(-1.0, 6), Hand(0.9, 5)), act(1.0, 6, "star"), RIGHT)
        self.assertLess(home, tapped)       # only a slide makes the far side the place to be

    def test_a_crossed_hand_that_gets_time_is_home_again(self):
        soon = _hand_cost((Hand(0.0, 6), Hand(1.0, 5)), act(1.2, 2), RIGHT)
        later = _hand_cost((Hand(0.0, 6), Hand(1.0, 5)), act(1.8, 2), RIGHT)
        self.assertLess(later, soon / 3)

    def test_the_other_hand_does_not_reach_over_a_hand_that_is_still_there(self):
        over = _hand_cost((Hand(0.9, 6), Hand(1.0, 4)), act(1.1, 4), LEFT)
        beside = _hand_cost((Hand(0.9, 6), Hand(1.0, 4)), act(1.1, 7), LEFT)
        self.assertGreater(over, beside + 0.5)
        long_gone = _hand_cost((Hand(0.9, 6), Hand(-1.0, 4)), act(1.1, 4), LEFT)
        self.assertLess(long_gone, over - 0.4)

    def test_each_hand_prefers_its_own_half(self):
        for button in range(1, 9):
            left, right = (_hand_cost(EMPTY_HANDS, act(1.0, button), side) for side in (LEFT, RIGHT))
            (self.assertLess if button >= 5 else self.assertGreater)(left, right)

    def test_moves_out_of_reach_stay_impossible(self):
        self.assertIsNone(_hand_cost((Hand(), Hand(1.02, 0)), act(1.0, 5), RIGHT))
        self.assertIsNone(_hand_cost((Hand(2.0, 5), Hand()), act(1.0, 6), RIGHT))

    def test_only_linked_timing_marks_actions(self):
        notes = [Tap(Fraction(0), 1), Tap(Fraction(1), 2)]
        self.assertTrue(all(action.linked for action in _actions(notes, timing())))
        self.assertFalse(any(action.linked for action in _actions(notes, timing(False))))

    def test_an_added_slide_takes_the_route_that_suits_the_next_hits(self):
        def slide(end):
            return [Slide(Fraction(0), 2, (Path((Segment("-", end, length=Fraction(1, 2)),), Fraction(1)),))]
        following = [Tap(Fraction(7, 4), 8), Tap(Fraction(2), 1), Tap(Fraction(9, 4), 2), Tap(Fraction(5, 2), 1)]
        clock = timing()
        routes = [slide(6), slide(4), slide(5)]
        found = list(_easiest_first(iter(routes), following, clock))
        self.assertCountEqual([item[0].paths[0].segments[0].end for item in found], [4, 5, 6])
        cost = [_schedule(_actions([*item, *following], clock), EMPTY_HANDS)[0][0] for item in found]
        self.assertEqual(cost, sorted(cost))

    def test_a_pair_of_slides_is_not_traded_for_a_lone_one(self):
        def star(button, end):
            return Slide(Fraction(0), button, (Path((Segment("-", end, length=Fraction(1, 2)),), Fraction(1)),))
        pair, lone = [star(2, 6), star(7, 3)], [star(2, 4), Tap(Fraction(0), 7)]
        found = list(_easiest_first(iter([pair, lone]), [Tap(Fraction(2), 2)], timing()))
        self.assertEqual(found, [pair, lone])

    def test_a_little_ease_does_not_outweigh_the_authored_order(self):
        def slide(end):
            return [Slide(Fraction(0), 2, (Path((Segment("-", end, length=Fraction(1, 2)),), Fraction(1)),))]
        routes = [slide(6), slide(4), slide(5)]
        self.assertEqual(list(_easiest_first(iter(routes), [], timing())), routes)

    def test_section_paced_placement_weighs_hand_overs_everywhere(self):
        anchors = [[(tick + 192 * bar, tick / 96 + 2 * bar) for tick in (0, 48, 96, 144)] for bar in range(3)]
        plan = document(window(0, anchors[0], [[tap(n)] for n in (6, 5, 6, 5)]),
                        window(1, anchors[1]),                  # no pattern fits: single taps
                        window(2, anchors[2], [[tap(n)] for n in (0, 1, 2, 3)]))
        for paced in (True, False):
            seen = []

            def spy(hands, action, side, floors=None):
                seen.append(action.linked)
                return _hand_cost(hands, action, side, floors)
            with mock.patch("astrodx.where.layout._hand_cost", spy):
                arrange(plan, [(Fraction(0), 120)], 0, 8, paced=paced)
            self.assertEqual(set(seen), {paced})

    def test_added_slides_are_weighed_by_hand_overs(self):
        notes = tuple(Tap(Fraction(beat), 1 + beat % 8) for beat in range(0, 16, 2))
        with mock.patch("astrodx.where.layout._easiest_first", side_effect=_easiest_first) as weighed:
            _finish_spaced_slides(Layout(notes=notes), timing(), set(), lambda *_: 0.5, 0.5, 60.0, failed=set())
            self.assertTrue(weighed.called)


if __name__ == "__main__":
    unittest.main()

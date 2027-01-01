import unittest
from collections import Counter
from fractions import Fraction

from astrodx.chart.ir import Path, Segment, Slide, Tap
from astrodx.chart.maidata import read_maidata
from astrodx.where.layout import Layout, _finish_spaced_slides, _LayoutTiming
from astrodx.where.slide_style import group_preference, ranked_routes, route_of, star_preference

HALF = Fraction(1, 2)


def slide(beat, start, end, shape="-"):
    return Slide(Fraction(beat), start, (Path((Segment(shape, end, length=HALF),), Fraction(1)),))


def first_routes(others, count=400):
    """How often each route comes first for a star on button 1, over many beats far apart."""
    found = Counter()
    for n in range(count):
        beat = Fraction(20 * n)
        found[ranked_routes(beat, 1, Fraction(1), HALF, others(beat))[0]] += 1
    return found


class SlideStyleTests(unittest.TestCase):
    def test_routes_come_as_often_as_in_authored_charts(self):
        found = first_routes(lambda beat: [])
        self.assertAlmostEqual(found[4, "-"] / 400, 0.32, delta=0.08)
        self.assertGreater(found[3, "-"] + found[-3, "-"], found[2, "-"] + found[-2, "-"])
        self.assertLess(found[2, "cw"] + found[-2, "ccw"], 40)

    def test_a_slide_answers_the_one_before_it(self):
        found = first_routes(lambda beat: [slide(beat - 1, 5, 8)])       # three buttons clockwise
        self.assertGreater((found[3, "-"] + found[-3, "-"]) / 400, 0.6)
        self.assertGreater(found[-3, "-"], found[3, "-"])                 # the mirror image more than the same
        far = first_routes(lambda beat: [slide(beat - 6, 5, 8)])
        self.assertLess((far[3, "-"] + far[-3, "-"]) / 400, 0.45)

    def test_no_slide_ends_on_a_button_hit_at_that_moment(self):
        found = first_routes(lambda beat: [Tap(beat + Fraction(3, 2), 5)])
        self.assertLess(found[4, "-"], 8)
        beside = first_routes(lambda beat: [Tap(beat + Fraction(3, 2), 2)])
        self.assertGreater(beside[-3, "-"], beside[3, "-"])              # the star stays off the free hand's side

    def test_the_draw_is_the_same_every_time(self):
        once, again = (ranked_routes(Fraction(8), 3, Fraction(1), HALF, []) for _ in range(2))
        self.assertEqual(once, again)
        self.assertEqual(len(set(once)), len(once))

    def test_route_of_reads_direction(self):
        self.assertEqual(route_of(slide(0, 8, 3)), (3, "-"))
        self.assertEqual(route_of(slide(0, 2, 7, "ccw")), (-3, "ccw"))
        self.assertEqual(route_of(slide(0, 2, 7, "cw")), (5, "cw"))

    def test_stars_prefer_beats_groups_and_free_landings(self):
        beat, landing = Fraction(4), Fraction(11, 2)
        self.assertGreater(star_preference(beat, landing, []), star_preference(beat + HALF, landing + HALF, []))
        self.assertGreater(star_preference(beat, landing, [Fraction(5)]), star_preference(beat, landing, [landing]))
        self.assertGreater(group_preference(4.0, [2.0]), group_preference(4.0, [1.0]))
        self.assertGreater(group_preference(4.0, [2.0]), group_preference(4.0, [0.0, 2.0, 3.0, 6.0]))

    def test_paced_charts_cross_the_ring_in_half_a_beat(self):
        text = ",".join("15263748"[n % 8] + ",," for n in range(40))
        timed = read_maidata("&inote_5=(120){4}" + text + ",\nE\n")
        chart = timed.parse(timed.difficulties[0]).chart
        timing = _LayoutTiming(chart, 0, {})
        layout = Layout(notes=tuple(chart.notes))
        plain = _finish_spaced_slides(layout, timing, set(), lambda *_: 0.5, 0.5, 200.0)
        styled = _finish_spaced_slides(layout, timing, set(), lambda *_: 0.5, 0.5, 200.0, failed=set())
        routes = [Counter(route_of(note) for note in result.notes if isinstance(note, Slide)) for result in (plain, styled)]
        self.assertFalse(routes[0][4, "-"])
        self.assertTrue(routes[1][4, "-"])


if __name__ == "__main__":
    unittest.main()

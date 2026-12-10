import unittest

import numpy as np

from astrodx.compose import hype


def part(start, end, name):
    return {"start_bar": start, "end_bar": end, "name": name, "tier": hype.TIER.get(name, name)}


class HypeTests(unittest.TestCase):
    def test_marks_fill_short_gaps_and_drop_short_runs(self):
        marked = np.array([0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0], bool)
        self.assertEqual(hype.smooth_marks(marked).tolist(), [0] + [1] * 6 + [0] * 9)

    def test_marks_decide_peaks(self):
        sections = [part(0, 4, "intro"), part(4, 12, "mid"), part(12, 20, "peak"), part(20, 36, "high"), part(36, 40, "outro")]
        marked = np.zeros(40, bool)
        marked[0:4] = marked[4:12] = marked[28:40] = True
        named = hype.name_with_marks(sections, marked)
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in named],
                         [(0, 4, "intro"), (4, 12, "peak"), (12, 20, "high"), (20, 28, "high"), (28, 36, "peak"),
                          (36, 40, "outro")])
        whole = hype.name_with_marks([part(0, 16, "peak")], np.array([1] * 6 + [0] * 5 + [1] * 5, bool))
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in whole], [(0, 6, "peak"), (6, 11, "high"), (11, 16, "peak")])
        outro = hype.name_with_marks([part(0, 8, "mid"), part(8, 16, "outro")], np.array([0] * 12 + [1] * 4, bool))
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in outro], [(0, 8, "mid"), (8, 16, "outro")])
        self.assertEqual(named[2]["tier"], "high")
        self.assertIs(hype.name_with_marks(sections, np.zeros(40, bool)), sections)

    def test_a_rise_into_a_peak_is_a_build(self):
        sections = [part(0, 8, "low"), part(8, 16, "mid"), part(16, 24, "peak"), part(24, 32, "mid"), part(32, 40, "peak")]
        shape = np.concatenate([np.full(8, 0.2), np.linspace(0.3, 0.8, 8), np.full(8, 1.0), np.linspace(0.8, 0.3, 8),
                                np.full(8, 1.0)])
        named = hype.rising_builds(sections, shape)
        self.assertEqual([s["name"] for s in named], ["low", "build", "peak", "mid", "peak"])
        self.assertEqual(named[1]["tier"], "high")
        after = hype.rising_builds([part(0, 8, "build"), part(8, 16, "mid"), part(16, 24, "peak")], shape)
        self.assertEqual([s["name"] for s in after], ["build", "mid", "peak"])

    def test_starts_are_picked_likeliest_first_and_recut_the_song(self):
        chances = np.array([0.9, 0.1, 0.1, 0.1, 0.8, 0.7, 0.1, 0.1, 0.6, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1])
        self.assertEqual(hype.pick_starts(chances, 0.5), [4, 8])         # bar 0 never; bar 5 is too close to 4
        sections = [part(0, 2, "intro"), part(2, 7, "mid"), part(7, 14, "high"), part(14, 16, "outro")]
        recut = hype.resegment(sections, [1, 3, 4, 8, 13, 15])
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in recut],
                         [(0, 2, "intro"), (2, 4, "mid"), (4, 8, "mid"), (8, 14, "high"), (14, 16, "outro")])

        whole = hype.joined(recut)
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in whole],
                         [(0, 2, "intro"), (2, 8, "mid"), (8, 14, "high"), (14, 16, "outro")])

    def test_bookmarks_mark_the_bars_they_start(self):
        bounds = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0)]
        self.assertEqual(hype.bookmark_bars([2.1, 5.0, 6.7], bounds).tolist(), [False, True, False, True])

    def test_bars_follow_tempo_lines(self):
        lines = [(1000.0, 500.0, 4, 1, 0), (9500.0, 250.0, 4, 1, 0)]
        bars = hype.osu_bars(lines, 12.0)
        self.assertEqual(bars[:4], [(-1.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 7.0)][1:] + [(7.0, 9.5)])
        self.assertEqual(bars[4:6], [(9.5, 10.5), (10.5, 11.5)])

    def test_kiai_follows_the_last_timing_line(self):
        timing = [(0.0, 500.0, 4, 1, 0), (4000.0, -100.0, 4, 0, 1), (8000.0, -100.0, 4, 0, 0)]
        self.assertEqual(hype.kiai_at(timing, np.array([1.0, 4.0, 7.9, 8.0])).tolist(), [False, True, True, False])


if __name__ == "__main__":
    unittest.main()

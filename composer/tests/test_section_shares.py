import unittest

import numpy as np

from astrodx.compose.sections import level_notes_per_second, paced_notes_per_second
from astrodx.when.command import _shared_budgets


class SectionShareTests(unittest.TestCase):
    def test_hits_follow_weights_and_full_bars_pass_theirs_on(self):
        budgets = _shared_budgets(30, np.array([1.0, 1.0, 2.0, 0.0]), np.array([16, 16, 8, 16]))
        self.assertEqual(budgets[2:].tolist(), [8, 0])       # the heavy bar fills its 8 places; no hits at weight 0
        self.assertEqual(budgets[:2].tolist(), [9, 9])       # the others take a fifth more than their 7.5, not all
        self.assertEqual(_shared_budgets(12, np.array([1.0, 3.0]), np.array([16, 16])).tolist(), [3, 9])

    def test_quiet_bars_do_not_fill_up_with_the_hits_of_a_full_climax(self):
        weights = np.repeat([0.3, 1.4], 20)
        budgets = _shared_budgets(800, weights, np.full(40, 16))        # a slow song: 40 a bar would be wanted
        self.assertEqual(set(budgets[20:].tolist()), {16})
        self.assertLessEqual(budgets[:20].max(), 9)

    def test_equal_bars_of_a_phrase_get_equal_hits_and_the_total_holds(self):
        phrases = np.arange(300) // 4
        for each in (2.49, 2.5, 10.3):
            budgets = _shared_budgets(round(300 * each), np.ones(300), np.full(300, 16), phrases)
            self.assertTrue(all(len(set(budgets[phrases == n].tolist())) == 1 for n in range(75)))
            self.assertLessEqual(abs(int(budgets.sum()) - round(300 * each)), 4)

    @staticmethod
    def grid(thirds):
        """Phrases of four bars whose attacks on the thirds of a beat are `thirds` times those on its quarters."""
        from types import SimpleNamespace
        places = np.array([0, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4])
        beats = (np.arange(16 * len(thirds))[:, None] + places).ravel()
        phrase = (beats // 16).astype(int)
        third = np.isclose(beats % 1, 1 / 3) | np.isclose(beats % 1, 2 / 3)
        return SimpleNamespace(beats=beats, bars=(beats // 4).astype(int),
                               onset=np.where(third, np.array(thirds)[phrase], 1.0)), phrase, third

    def test_a_phrase_keeps_one_feel_and_the_song_decides_when_unsure(self):
        from astrodx.when.command import _one_feel
        quarters = lambda grid: np.isclose(grid.beats % 0.5, 0.25)
        straight, phrase, third = self.grid([0.9, 1.4, 0.8, 2.0])
        allowed = _one_feel(straight, phrase)               # a few louder thirds do not make a triplet phrase
        self.assertEqual([bool(allowed[third & (phrase == n)].any()) for n in range(4)], [False, False, False, True])
        self.assertFalse(allowed[quarters(straight) & (phrase == 3)].any())
        swung, phrase, third = self.grid([1.8, 1.1, 1.9, 0.5])
        allowed = _one_feel(swung, phrase)
        self.assertEqual([bool(allowed[third & (phrase == n)].any()) for n in range(4)], [True, True, True, False])

    def test_strong_half_beats_and_silence_do_not_make_triplets(self):
        from astrodx.when.command import _one_feel
        grid, phrase, third = self.grid([1.8] * 4)
        grid.onset[np.isclose(grid.beats % 1, 0.5)] = 3.0       # plain eighths over weak quarters
        self.assertFalse(_one_feel(grid, phrase)[third].any())
        grid, phrase, third = self.grid([1.8] * 4)
        grid.onset[np.isclose(grid.beats % 1, 0)] = 20.0        # only the beat sounds; the rest is noise
        self.assertFalse(_one_feel(grid, phrase)[third].any())
        grid, phrase, third = self.grid([1.8] * 6)
        grid.onset[phrase >= 2] = 0.0                           # silence has no say
        self.assertTrue(_one_feel(grid, phrase)[third].all())

    def test_bars_of_a_phrase_share_their_rhythm(self):
        from astrodx.when.command import _phrase_ids, _shared_rhythm
        grid, _, _ = self.grid([1.0, 1.0])
        phrases = _phrase_ids(grid.bars, frozenset({0, 4, 8}))
        ranking = np.random.default_rng(1).random(len(grid.beats))
        blended = _shared_rhythm(grid, ranking, phrases)
        rows, before = blended.reshape(8, -1), ranking.reshape(8, -1)
        spread = lambda table: table.std(axis=0).mean()
        self.assertLess(spread(rows[:4]), 0.6 * spread(before[:4]))
        np.testing.assert_allclose(rows[:4].mean(axis=0), before[:4].mean(axis=0))     # phrases stay apart

    def test_light_beats_show_in_builds_and_your_own_pacing_wins(self):
        from astrodx.compose.pipeline import _layered_pacing
        from astrodx.when.density import override_density
        layers = _layered_pacing([(0, 10, 1.0)], [(10, 20, 0.5, 1.0)], [(14, 16, 0.4)], [(12, 13, 0.0)], [(15, 18, 2, 2)])
        scale = override_density(np.array([5.0, 10.0, 12.5, 14.5, 15.5, 19.0]), np.ones(6), (), layers)
        np.testing.assert_allclose(scale, [1.0, 0.5, 0.0, 0.4, 2.0, 0.95])

    def test_level_density_rises_with_level(self):
        self.assertAlmostEqual(level_notes_per_second(14.0), 6.7)
        self.assertLess(level_notes_per_second(12.5), level_notes_per_second(13.5))
        self.assertLess(paced_notes_per_second(14.0), level_notes_per_second(14.0))
        self.assertAlmostEqual(level_notes_per_second(9.0), level_notes_per_second(11.0))


if __name__ == "__main__":
    unittest.main()

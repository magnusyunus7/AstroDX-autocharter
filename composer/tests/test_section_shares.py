import unittest

import numpy as np

from astrodx.compose.sections import level_notes_per_second
from astrodx.when.command import _shared_budgets


class SectionShareTests(unittest.TestCase):
    def test_hits_follow_weights_and_full_bars_pass_theirs_on(self):
        budgets = _shared_budgets(30, np.array([1.0, 1.0, 2.0, 0.0]), np.array([16, 16, 8, 16]))
        self.assertEqual(budgets.sum(), 30)
        self.assertEqual(budgets[2:].tolist(), [8, 0])       # the heavy bar fills its 8 places; no hits at weight 0
        self.assertLessEqual(abs(int(budgets[0]) - int(budgets[1])), 2)
        self.assertEqual(_shared_budgets(12, np.array([1.0, 3.0]), np.array([16, 16])).tolist(), [3, 9])

    def test_a_beat_keeps_one_rhythm(self):
        from types import SimpleNamespace
        from astrodx.when.command import _even_beats
        beats = np.array([0, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1, 1 + 1 / 3, 1 + 2 / 3])
        grid = SimpleNamespace(beats=beats, density_scale=np.ones(len(beats)))
        ranking = np.array([1.0, 0.95, 0.1, 0.9, 0.8, 0.3, 0.2, 1.0, 0.5, 0.4])
        # beat 0 picked a sixth, a third and a half: the straight half and downbeat outvote the triplet
        kept = _even_beats(grid, ranking, np.array([0, 1, 3, 4, 7, 8, 9]))
        self.assertEqual(beats[kept].tolist(), [0, 1 / 4, 1 / 2, 3 / 4, 1, 1 + 1 / 3, 1 + 2 / 3])

    def test_light_beats_show_in_builds_and_your_own_pacing_wins(self):
        from astrodx.compose.pipeline import _layered_pacing
        from astrodx.when.density import override_density
        layers = _layered_pacing([(0, 10, 1.0)], [(10, 20, 0.5, 1.0)], [(14, 16, 0.4)], [(12, 13, 0.0)], [(15, 18, 2, 2)])
        scale = override_density(np.array([5.0, 10.0, 12.5, 14.5, 15.5, 19.0]), np.ones(6), (), layers)
        np.testing.assert_allclose(scale, [1.0, 0.5, 0.0, 0.4, 2.0, 0.95])

    def test_level_density_rises_with_level(self):
        self.assertAlmostEqual(level_notes_per_second(14.0), 6.7)
        self.assertLess(level_notes_per_second(12.5), level_notes_per_second(13.5))
        self.assertAlmostEqual(level_notes_per_second(9.0), level_notes_per_second(11.0))


if __name__ == "__main__":
    unittest.main()

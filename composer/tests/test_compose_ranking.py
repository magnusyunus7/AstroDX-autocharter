
import unittest
from fractions import Fraction

from astrodx.compose.pipeline import _candidate_modes, _chord_accents, _rank


class DraftRankingTests(unittest.TestCase):
    def test_enabled_techniques_get_a_plain_comparison_even_with_one_candidate(self):
        self.assertEqual(_candidate_modes(1, False, True), [(False, False), (False, True)])
        self.assertEqual(_candidate_modes(3, True, True), [(False, False), (True, True), (True, True)])
        self.assertEqual(_candidate_modes(3, False, False), [(False, False)] * 3)

    def test_intermediate_chord_accents_follow_the_tempo_at_each_beat(self):
        when = {"ticks_per_beat": 48, "moments": [
            {"beat_tick": 0, "seconds": 0.0},
            {"beat_tick": 48, "seconds": 0.5},
            {"beat_tick": 72, "seconds": 1.0},
        ]}
        tempo = [(Fraction(0), 120), (Fraction(1), 60)]
        def confidence(seconds):
            return 1.75 if seconds < 1 else 0.0

        self.assertEqual(_chord_accents(when, tempo, 10.5, confidence), {})
        self.assertEqual(_chord_accents(when, tempo, 12, confidence), {Fraction(0): 1.75})
        self.assertEqual(_chord_accents(when, tempo, 13, confidence), {Fraction(0): 1.75, Fraction(1): 1.75})

    def test_techniques_do_not_change_the_rank_by_their_presence(self):
        diagnostics = {"requested_anchors": 2, "placed_anchors": 2, "trimmed_tail_anchors": 0,
                       "adjustments": [], "festival_slides": 0, "slide_patterns": []}
        advanced = {**diagnostics, "festival_slides": 3, "slide_patterns": [{"name": "continuous", "stars": 3}]}
        clean = [{"t": 0.0, "buttons": [1]}, {"t": 0.12, "buttons": [8]}]
        repeated = [{"t": 0.0, "buttons": [1]}, {"t": 0.12, "buttons": [1]}]
        self.assertEqual(_rank(diagnostics, clean), _rank(advanced, clean))
        self.assertLess(_rank(diagnostics, clean), _rank(advanced, repeated))
        self.assertLess(_rank(advanced, clean), _rank(diagnostics, repeated))

    def test_paired_slide_rephrasing_preserves_coverage_of_other_anchors(self):
        diagnostics = {"requested_anchors": 14, "placed_anchors": 10, "trimmed_tail_anchors": 1,
                       "adjustments": [], "slide_patterns": [
                           {"name": "paired_slides", "released_anchors": ["1", "3", "5", "7"],
                            "added_anchors": ["1/3", "5/3"]},
                       ]}
        self.assertEqual(_rank(diagnostics, [])[0], 1)

    def test_motif_reuse_breaks_a_tie_after_coverage_contact_loss_and_rapid_repeats(self):
        fresh = {"requested_anchors": 2, "placed_anchors": 2, "trimmed_tail_anchors": 0,
                 "adjustments": [], "simplified_contacts": 0, "recent_movement_reuses": 0}
        reused = {**fresh, "recent_movement_reuses": 4}
        spread = [{"t": 0.0, "buttons": [1]}, {"t": 0.12, "buttons": [8]}]
        rapid = [{"t": 0.0, "buttons": [1]}, {"t": 0.12, "buttons": [1]}]
        self.assertEqual(_rank(reused, spread), (0, 0, 0, 4))
        self.assertLess(_rank(fresh, spread), _rank(reused, spread))
        self.assertLess(_rank(reused, spread), _rank(fresh, rapid))
        self.assertLess(_rank(reused, spread), _rank({**fresh, "simplified_contacts": 1}, spread))
        self.assertLess(_rank(reused, spread), _rank({**fresh, "placed_anchors": 1}, spread))

    def test_an_alternate_that_preserves_the_pattern_is_not_a_simplification(self):
        diagnostics = {"requested_anchors": 1, "placed_anchors": 1, "trimmed_tail_anchors": 0,
                       "adjustments": []}
        alternate = {**diagnostics, "adjustments": [{"reason": "alternate_motif"}]}
        simplified = {**diagnostics, "adjustments": [{"reason": "sustains_to_taps"}]}
        preview = [{"t": 0.0, "buttons": [1]}]
        self.assertEqual(_rank(diagnostics, preview), _rank(alternate, preview))
        self.assertLess(_rank(alternate, preview), _rank(simplified, preview))

    def test_ranks_by_contacts_lost_before_considering_repetition(self):
        diagnostics = {"requested_anchors": 2, "placed_anchors": 2, "trimmed_tail_anchors": 0,
                       "adjustments": [{"reason": "single_tap_fallback"}]}
        one_lost = {**diagnostics, "simplified_contacts": 1}
        three_lost = {**diagnostics, "simplified_contacts": 3}
        clean = [{"t": 0.0, "buttons": [1]}, {"t": 0.12, "buttons": [8]}]
        repeated = [{"t": 0.0, "buttons": [1]}, {"t": 0.12, "buttons": [1]}]
        self.assertLess(_rank(one_lost, repeated), _rank(three_lost, clean))
        self.assertLess(_rank(three_lost, clean), _rank({**one_lost, "placed_anchors": 1}, clean))

import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np

from astrodx.when.data import CandidateGrid, TimingExample, _timeline, count_reference_bars, difficulty_grid, label_candidates
from astrodx.when.density import (BREAK_FACTOR, SPARSE_REST_FACTOR, active_density_multiplier, break_density,
                                  difficulty_settings, override_density, timing_feature_level)
from astrodx.when.command import plan_audio_timing
from astrodx.when.model import (bar_budget, evaluate, fit, keep_unedited_timing, matching_metrics,
                                probabilities, rank_slow_attacks, select)

from astrodx.when.rules import _faster_binary_pulse, _slower_pulse_offsets, audio_rule_timing, guided_ranking

def make_grid(times, bars=None, features=None):
    times = np.asarray(times, dtype=np.float64)
    matrix = np.zeros((len(times), 1), dtype=np.float32) if features is None else np.asarray(features, dtype=np.float32)
    return CandidateGrid(
        times, times, np.zeros(len(times), dtype=int) if bars is None else np.asarray(bars),
        np.arange(len(times), dtype=float),
        matrix, matrix,
    )


class WhenTests(unittest.TestCase):
    def test_subbeat_candidates_preserve_fractional_tempo_change(self):
        tempo = [(Fraction(0), 120), (Fraction(3, 2), 60)]
        ticks, seconds, bpm = _timeline(tempo, -0.25, 4)
        np.testing.assert_array_equal(bpm[ticks < 72], 120)
        np.testing.assert_array_equal(bpm[ticks >= 72], 60)
        for tick, expected in ((48, 0.25), (72, 0.5), (96, 1.0), (112, 4 / 3)):
            self.assertAlmostEqual(seconds[np.flatnonzero(ticks == tick)[0]], expected)

    def test_tempo_marker_outside_the_regular_subdivisions_is_a_candidate(self):
        marker = Fraction(49, 48)
        ticks, seconds, bpm = _timeline([(Fraction(0), 120), (marker, 90)], -0.25, 3)
        index, = np.flatnonzero(ticks == 49)
        self.assertAlmostEqual(seconds[index], float(marker) / 2 - 0.25)
        self.assertEqual(bpm[index], 90)
        self.assertTrue(np.all(np.diff(ticks) > 0))

    def test_attack_ranking_only_changes_active_slow_sections(self):
        grid = make_grid([0.0, 0.25, 0.5, 0.75], features=[[0.1], [0.9], [0.9], [0.9]])
        grid = replace(grid, tempo_bpm=np.array([60, 60, 60, 120]), density_scale=np.array([1, 1, 0.5, 1]))
        scores = np.array([0.45, 0.35, 0.2, 0.2])
        ranked = rank_slow_attacks(grid, scores)
        self.assertGreater(ranked[1], ranked[0])
        np.testing.assert_array_equal(ranked[2:], scores[2:])
        np.testing.assert_array_equal(scores, [0.45, 0.35, 0.2, 0.2])

    def test_triplet_audio_strength_guides_only_the_slow_active_grid(self):
        phases = np.tile([0, 1 / 3, 1 / 2, 2 / 3], 3)
        beats = np.repeat(np.arange(3), 4) + phases
        salience = np.tile([1.0, 0.9, 0.15, 0.9], 3)
        grid = make_grid(beats, features=salience[:, None])
        grid = replace(grid, tempo_bpm=np.full(len(beats), 60), density_scale=np.ones(len(beats)))
        scores = np.full(len(beats), 0.5)
        ordinary = 0.75 * scores + 0.25 * salience
        boosted = rank_slow_attacks(grid, scores)
        thirds = np.isin(phases, [1 / 3, 2 / 3])
        self.assertTrue(np.all(boosted[thirds] > ordinary[thirds]))
        np.testing.assert_allclose(boosted[~thirds], ordinary[~thirds])
        np.testing.assert_array_equal(rank_slow_attacks(replace(grid, tempo_bpm=np.full(len(beats), 120)), scores),
                                      scores)
        np.testing.assert_array_equal(rank_slow_attacks(replace(grid, density_scale=np.full(len(beats), 0.45)), scores),
                                      scores)

    def test_doubled_triplet_grid_uses_slower_pacing_without_touching_straight_sections(self):
        phases = np.array([0, 12, 16, 24, 32, 36])
        ticks = (48 * np.arange(96)[:, None] + phases).ravel()
        triplets = np.tile([0.8, 0.12, 0.9, 0.12, 0.9, 0.12], (48, 1))
        triplets[1::2, 0] = 0.45
        straight = np.tile([0.8, 0.55, 0.15, 0.75, 0.15, 0.55], (48, 1))
        straight[1::2, 0] = 0.45
        values = np.vstack([triplets, straight]).ravel()
        bpm = np.repeat([114, 115], 48 * len(phases))
        offsets = _slower_pulse_offsets(ticks, bpm, values)
        np.testing.assert_array_equal(offsets, np.where(bpm == 114, 0, -1))
        self.assertTrue((_slower_pulse_offsets(ticks[:96], bpm[:96], values[:96]) == -1).all())
        self.assertTrue((_slower_pulse_offsets(ticks, np.full(len(ticks), 150), values) == -1).all())
        shifted = np.vstack([np.roll(triplets, 1, axis=0), straight]).ravel()
        np.testing.assert_array_equal(_slower_pulse_offsets(ticks, bpm, shifted), np.where(bpm == 114, 48, -1))
        slower = offsets >= 0

        beats = ticks / 48
        grid = make_grid(beats, features=values[:, None])
        grid = replace(grid, tempo_bpm=bpm)
        scores, _ = audio_rule_timing(grid)
        self.assertLess(scores[slower].sum(), 0.60 * scores[~slower].sum())

    def test_half_tempo_grid_follows_sustained_binary_pulse(self):
        phases = np.array([0, 6, 12, 18, 24, 30, 36, 42])
        ticks = (48 * np.arange(96)[:, None] + phases).ravel()
        bpm = np.repeat([81.5, 85], len(ticks) // 2)
        pulse = np.tile([1.0, 0.2, 0.45, 0.2, 0.95, 0.2, 0.45, 0.2], (48, 1))
        slow = np.tile([1.0, 0.2, 0.45, 0.2, 0.25, 0.2, 0.45, 0.2], (48, 1))
        attacks = np.vstack([pulse, slow]).ravel()
        np.testing.assert_array_equal(_faster_binary_pulse(ticks, bpm, attacks), bpm == 81.5)
        self.assertFalse(_faster_binary_pulse(ticks[:128], bpm[:128], attacks[:128]).any())
        self.assertFalse(_faster_binary_pulse(ticks, bpm, np.ones(len(ticks))).any())
        grid = replace(make_grid(ticks / 48, features=attacks[:, None]), onset=attacks, tempo_bpm=bpm)
        baseline = replace(grid, onset=np.zeros(len(ticks)))
        scores, _ = audio_rule_timing(grid)
        unadjusted, _ = audio_rule_timing(baseline)
        active = bpm == 81.5
        self.assertGreater(scores[active].sum(), 1.25 * unadjusted[active].sum())
        np.testing.assert_array_equal(scores[~active], unadjusted[~active])
        np.testing.assert_array_equal(grid.tempo_bpm, bpm)

    def test_sustained_fast_attacks_become_an_even_master_stream(self):
        phases = np.array([0, 12, 16, 24, 32, 36])
        ticks = (48 * np.arange(32)[:, None] + phases).ravel()
        beats = ticks // 48
        streaming = beats % 4 == 0
        sixteenth = np.isin(ticks % 48, (12, 36))
        attacks = np.where(ticks % 24 == 0, 1.0, 0.25)
        attacks = np.where(sixteenth & streaming, 0.9, np.where(sixteenth, 0.1, attacks))
        grid = replace(make_grid(ticks / 48 * 60 / 170, features=attacks[:, None]),
                       beats=ticks / 48, tempo_bpm=np.full(len(ticks), 170.0))
        plain, plain_rank = audio_rule_timing(grid)
        scores, ranking = audio_rule_timing(grid, stream_level=14)
        np.testing.assert_array_equal(audio_rule_timing(grid, stream_level=11)[0], plain)
        self.assertGreater(scores[streaming].sum(), 1.5 * plain[streaming].sum())
        # Calmer beats pay for the stream, so the song's total pace stays close.
        self.assertLess(scores[~streaming].sum(), plain[~streaming].sum())
        self.assertGreaterEqual(scores[~streaming].sum(), 0.6 * plain[~streaming].sum() - 1e-9)
        self.assertLess(scores.sum(), 1.1 * plain.sum())
        triplet = np.isin(ticks % 48, (16, 32))
        self.assertGreater(ranking[streaming & sixteenth].min(), ranking[streaming & triplet].max())

    def test_trained_guide_reorders_straight_positions_and_leaves_triplets(self):
        ticks = np.array([0, 12, 16, 24, 32, 36])
        grid = make_grid(ticks / 48)
        ranking = np.array([1.0, 0.5, 0.6, 0.8, 0.6, 0.5])
        learned = np.array([0.1, 1.0, 0.0, 0.1, 0.0, 0.1])
        guided = guided_ranking(grid, ranking, learned)
        scale = np.quantile(ranking, 0.95)
        triplet = np.isin(ticks, (16, 32))
        np.testing.assert_allclose(guided[triplet], ranking[triplet] / scale)
        # The sixteenth the model favours moves above its unsupported neighbour.
        self.assertGreater(guided[1], guided[5])
        self.assertGreater(guided[0], guided[1])

    def test_audio_rules_scale_difficulty_and_preserve_manual_rests_without_a_model(self):
        seconds = np.arange(128) / 16
        grid = make_grid(seconds, bars=np.repeat(np.arange(4), 32),
                         features=np.tile([1, 0.1, 0.6, 0.2], 32)[:, None])
        grid = replace(grid, beats=seconds * 2, tempo_bpm=np.full(len(seconds), 120),
                       density_scale=np.ones(len(seconds)))
        def plan(level, **pacing):
            feature_level, multiplier = difficulty_settings(level, None)
            return plan_audio_timing(grid, None, level, feature_level, source="test",
                                     active_multiplier=multiplier, **pacing)
        easier = plan(10)
        harder = plan(14)
        rested = plan(14, density_windows=((2.25, 4.5, 0),))
        self.assertEqual(harder["ranking"], "audio_rules")
        self.assertGreater(len(harder["moments"]), len(easier["moments"]))
        self.assertFalse(any(2.25 <= moment["seconds"] < 4.5 for moment in rested["moments"]))
        self.assertEqual([m for m in harder["moments"] if not 2.25 <= m["seconds"] < 4.5], rested["moments"])

        grid = replace(grid, density_scale=np.where((seconds >= 2.25) & (seconds < 5.5), 0.45, 1.0))
        drafts = [plan(level)["moments"] for level in (12.5, 13.5, 14)]
        quiet = [[m["beat_tick"] for m in notes if m["phrase"] != "active"] for notes in drafts]
        self.assertTrue(quiet[0])
        self.assertEqual(quiet, quiet[:1] * len(quiet))
        counts = list(map(len, drafts))
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])

    def test_audio_rule_pacing_remains_increasing_at_intermediate_levels(self):
        levels = np.arange(10, 15.125, 0.125)
        multipliers = [difficulty_settings(level, None)[1] for level in levels]
        self.assertTrue(np.all(np.diff(multipliers) > 0))
        for level in (11.5, 13.5, 14):
            self.assertAlmostEqual(difficulty_settings(level, None)[1], 1.1 ** ((level - 13.5) / 0.5))
        self.assertLess(difficulty_settings(13, None)[1], 1 / 1.1)

    def test_reference_cannot_label_one_candidate_twice(self):
        grid = make_grid([0.1, 0.2, 0.3])
        truth = np.array([0.102, 0.105, 0.203, 0.36])
        np.testing.assert_array_equal(label_candidates(grid, truth), [1, 1, 0])
        self.assertEqual(matching_metrics(grid.seconds, truth, tolerance=0.01)["matches"], 2)

    def test_budgets_round_cumulatively_and_baseline_uses_same_counts(self):
        grid = make_grid([0, 1, 2, 3, 4, 5], bars=[0, 0, 1, 1, 2, 2])
        scores = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        bars, offsets, budgets = bar_budget(grid, scores)
        np.testing.assert_array_equal(bars, [0, 1, 2])
        np.testing.assert_array_equal(budgets, [0, 1, 0])
        np.testing.assert_array_equal(select(grid, grid.onset, offsets, budgets), [3])

    def test_thinning_a_break_keeps_unadjusted_bar_budgets(self):
        grid = make_grid(np.arange(6), bars=np.repeat(np.arange(3), 2))
        reference = np.ones(6)
        paced = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        grid = replace(grid, density_scale=paced, reference_density=reference)
        scores = np.array([0.33, 0.33, 0.3, 0.3, 0.33, 0.33])
        _, _, full = bar_budget(replace(grid, density_scale=reference), scores)
        _, _, thinned = bar_budget(grid, scores)
        self.assertEqual(thinned[0], 0)
        np.testing.assert_array_equal(thinned[1:], full[1:])

    def test_level_progression_edits_active_anchors_and_preserves_quiet_ones(self):
        grid = make_grid(np.arange(90) / 16, bars=np.repeat(np.arange(3), 30))
        scales = np.r_[np.full(15, 0.6), np.ones(15), np.full(30, 0.6), np.zeros(15), np.ones(15)]
        grid = replace(grid, density_scale=scales)
        scores = np.where(scales < 1, 0.99, 0.54)
        _, offsets, reference = bar_budget(grid, scores)
        baseline = set(select(grid, scores, offsets, reference))
        quiet = set(np.flatnonzero(scales < 1))
        counts = []
        for level in (12.5, 13, 13.5, 14, 14.5):
            self.assertEqual(timing_feature_level(level), 13.5)
            _, _, budgets = bar_budget(grid, scores, active_multiplier=active_density_multiplier(level))
            chosen = set(select(grid, scores, offsets, budgets, reference_budgets=reference))
            self.assertEqual(chosen & quiet, baseline & quiet)
            counts.append(len(chosen))
        self.assertEqual(counts, sorted(counts))
        self.assertLess(counts[0], counts[2])
        self.assertGreater(counts[3], counts[2])

    def test_broad_level_model_conditions_only_active_candidates(self):
        model = {"difficulty_step": 1.1, "training_level_range": [11, 14.5]}
        self.assertEqual(difficulty_settings(11.5, model)[0], 11.5)
        self.assertLess(difficulty_settings(11.5, model)[1], 1)
        self.assertEqual(difficulty_settings(15, model)[0], 14.5)
        self.assertGreater(difficulty_settings(15, model)[1], 1)
        self.assertEqual(difficulty_settings(13, {})[0], 13.5)
        grid = make_grid([0.0, 0.25, 0.5])
        grid = replace(grid, density_scale=np.array([1.0, 0.4, 0.7]),
                       features=np.ones((3, 4)), structure=np.ones((3, 3)))
        adjusted = difficulty_grid(grid, 11.5)
        np.testing.assert_array_equal(adjusted.features[:, -3], [-2, 0, 0])
        np.testing.assert_array_equal(adjusted.structure[:, -2], [-2, 0, 0])
        np.testing.assert_array_equal(grid.features[:, -3], [1, 1, 1])

    def test_calibrated_levels_keep_reference_quiet_hits_in_mixed_bars(self):
        seconds = np.arange(160, dtype=float) / 16
        grid = make_grid(seconds, bars=np.repeat(np.arange(5), 32), features=np.zeros((160, 4)))
        scales = np.where((seconds >= 2.3) & (seconds < 5.3), 0.7, 1.0)
        grid = replace(grid, density_scale=scales)
        model = {"version": 1, "mean": [0] * 4, "scale": [1] * 4, "weights": [0, 1, 0, 0],
                 "bias": -1.0, "difficulty_step": 1.10, "training_level_range": [11, 15]}

        def plan(level, **pacing):
            feature_level, multiplier = difficulty_settings(level, model)
            return plan_audio_timing(grid, model, level, feature_level, source="test",
                                     active_multiplier=multiplier, **pacing)["moments"]

        reference, harder = (plan(level) for level in (13.5, 14))
        quiet = [[m["beat_tick"] for m in notes if m["phrase"] != "active"] for notes in (reference, harder)]
        self.assertTrue(quiet[0])
        self.assertEqual(quiet[0], quiet[1])
        self.assertGreater(len(harder), len(reference))
        muted = plan(14, density_windows=((1.3, 3.5, 0),))
        self.assertEqual([m for m in harder if not 1.3 <= m["seconds"] < 3.5], muted)

    def test_level_scaling_accepts_an_empty_grid(self):
        grid = make_grid([])
        scores = np.array([])
        _, offsets, budgets = bar_budget(grid, scores, active_multiplier=1.12)
        self.assertEqual(select(grid, scores, offsets, budgets, reference_budgets=budgets).size, 0)

    def test_high_density_triples_move_to_reachable_anchors(self):
        grid = make_grid([0, 0.04, 0.055, 0.13, 0.2], bars=[0, 0, 1, 1, 1])
        grid = replace(grid, density_scale=np.array([0.45, 0.45, 1, 1, 1]))
        ranking = np.array([0.75, 0.8, 0.95, 0.6, 0.55])
        selected = select(grid, ranking, [0, 2], [2, 2])
        np.testing.assert_array_equal(selected, [0, 1, 3, 4])

    def test_plans_use_two_hits_when_three_do_not_fit_on_the_grid(self):
        grid = make_grid([0.0, 0.015, 0.08])
        selected = select(grid, np.array([0.8, 0.2, 0.9]), np.array([0]), np.array([3]))
        np.testing.assert_array_equal(selected, [0, 2])

    def test_reference_at_tempo_change_stays_in_its_bar(self):
        tempo = [(Fraction(0), 120), (Fraction(4), 80)]
        counts = count_reference_bars(np.array([0.0, 1.5, 2.0, 2.75]), tempo, 0, np.array([0, 1]))
        np.testing.assert_array_equal(counts, [2, 2])

    def test_grouped_benchmark_never_trains_on_another_chart_of_held_out_song(self):
        grid = make_grid([0, 0.2, 0.4, 0.6], features=[[-1], [1], [-1], [1]])
        truth = np.array([0.2, 0.6])
        examples = [
            TimingExample(str(index), group, 13.5, grid, truth, label_candidates(grid, truth), np.array([2]))
            for index, group in enumerate(("a", "a", "b", "c"))
        ]
        model = fit(examples)
        scores = probabilities(grid, model)
        self.assertGreater(scores[1], scores[0])
        report, predictions = evaluate(examples, 3)
        self.assertEqual(len(report["songs"]), 4)
        for item, used, _ in predictions:
            self.assertNotIn(item.group, used["training_song_groups"])

    def test_sustained_bass_and_energy_drop_thins_density(self):
        frames = np.arange(1800) / 100
        rms = np.ones(len(frames))
        bass = np.ones(len(frames))
        rms[450:550] = bass[450:550] = 0.15
        rms[800:1250] = bass[800:1250] = 0.35
        scale = break_density(frames, rms, bass)
        self.assertEqual(scale[500], 1)
        self.assertEqual(scale[1000], BREAK_FACTOR)
        self.assertEqual(scale[1450], 1)

    def test_bass_light_early_rest_stays_sparse_under_an_audible_melody(self):
        frames = np.arange(0, 40, 0.01)
        intro = frames < 14
        silent = frames < 1.5
        rms = np.where(silent, 0.0, np.where(intro, 0.71, 1.0))
        bass = np.where(silent, 0.0, np.where(intro, 0.35, 1.0))
        onset = np.where(silent, 0.0, np.where(intro, 0.82, 1.0))

        scale = break_density(frames, rms, bass, onset)

        self.assertEqual(scale[50], 0.0)
        self.assertEqual(scale[800], SPARSE_REST_FACTOR)
        self.assertEqual(scale[1900], 1.0)

    def test_break_exit_rebuilds_gradually_and_allows_a_strong_drop(self):
        frames = np.arange(3000) / 100
        energy = np.ones(len(frames))
        bass = np.ones(len(frames))
        energy[900:1500] = bass[900:1500] = 0.40
        energy[1500:1800] = bass[1500:1800] = np.linspace(0.42, 0.98, 300)
        gentle = break_density(frames, energy, bass)
        self.assertEqual(gentle[1200], BREAK_FACTOR)
        self.assertLess(gentle[1600], gentle[1800])
        self.assertEqual(gentle[2400], 1.0)
        energy[1500:1700] = 1.0
        bass[1500:1700] = 1.4
        strong = break_density(frames, energy, bass)
        self.assertEqual(strong[1600], 1.0)
        self.assertLess(gentle[1600], strong[1600])

    def test_deep_rest_waits_for_percussion_to_return(self):
        frames = np.arange(5500) / 100
        rms = np.ones(len(frames))
        bass = np.ones(len(frames))
        onset = np.ones(len(frames))
        rms[3000:3700], bass[3000:3700], onset[3000:3700] = 0.76, 0.42, 0.65
        rms[3700:4000], bass[3700:4000], onset[3700:4000] = 0.93, 0.86, 0.84
        slow_build = break_density(frames, rms, bass, onset)
        self.assertLess(slow_build[3400], BREAK_FACTOR)
        self.assertLess(slow_build[3800], slow_build[4100])
        onset[3700:4000] = 1.4
        clear_return = break_density(frames, rms, bass, onset)
        self.assertEqual(clear_return[3800], 1.0)

    def test_long_rest_can_start_after_the_last_clear_attack(self):
        frames = np.arange(6000) / 100
        rms = np.ones(len(frames))
        bass = np.ones(len(frames))
        onset = np.ones(len(frames))
        rms[3200:4200] = 0.70
        bass[3200:4200] = 0.48
        onset[3050:4200] = 0.70
        without_onsets = break_density(frames, rms, bass)
        reduced = break_density(frames, rms, bass, onset)
        self.assertEqual(without_onsets[3125], 1)
        self.assertLess(reduced[3125], 0.5)
        self.assertEqual(reduced[2950], 1)
        self.assertEqual(reduced[4900], 1)

    def test_leading_silence_leaves_room_for_the_first_pickup(self):
        frames = np.arange(500) / 100
        rms = (frames >= 1).astype(float)
        density = break_density(frames, rms, np.zeros(len(frames)), rms)
        self.assertFalse(density[:96].any())
        self.assertEqual(density[96], 1)
        self.assertEqual(density[100], 1)

    def test_zero_density_window_mutes_candidates_inside_a_shared_bar(self):
        grid = make_grid([0.0, 0.5, 1.0, 1.5])
        manual = override_density(grid.seconds, np.ones(4), [(0.5, 1.5, 0.0)])
        grid = replace(grid, density_scale=manual)
        _, offsets, budgets = bar_budget(grid, np.ones(4))
        selected = select(grid, np.array([0.1, 0.9, 0.8, 0.2]), offsets, budgets)
        np.testing.assert_array_equal(selected, [0, 3])

    def test_edit_keeps_the_original_taps_outside_its_range_in_the_same_bar(self):
        seconds = np.arange(6) * 0.25
        grid = make_grid(seconds, features=[[0.75], [0.55], [0.45], [0.4], [0.65], [0.7]])
        grid = replace(grid, density_scale=np.ones(len(seconds)))
        model = {"version": 1, "mean": [0.5], "scale": [0.25], "weights": [1], "bias": 0}
        baseline = plan_audio_timing(grid, model, 13.5, 13.5, source="test", active_multiplier=1)
        paced = plan_audio_timing(
            grid, model, 13.5, 13.5, source="test", active_multiplier=1, density_windows=((0.25, 0.75, 2),),
        )
        baseline_times = {moment["seconds"] for moment in baseline["moments"]}
        paced_times = {moment["seconds"] for moment in paced["moments"]}
        self.assertEqual({t for t in paced_times if not 0.25 <= t < 0.75},
                         {t for t in baseline_times if not 0.25 <= t < 0.75})
        self.assertIn(0.25, paced_times)
        self.assertGreater(len(paced_times), len(baseline_times))

    def test_edit_cannot_displace_outside_hits_to_resolve_a_three_hand_boundary(self):
        seconds = np.array([0.0, 0.03, 0.06, 0.2])
        original = np.array([0, 2])
        edited = np.array([1, 3])
        protected = keep_unedited_timing(seconds, original, edited, np.array([False, True, False, True]))
        np.testing.assert_array_equal(protected, [0, 2, 3])

    def test_manual_boost_only_increases_the_selected_bar_budget(self):
        grid = make_grid(np.arange(12) / 2, bars=np.repeat(np.arange(3), 4))
        standard = np.ones(12)
        boosted = override_density(grid.seconds, standard, windows=[(2, 4, 2)])
        adjusted = replace(grid, density_scale=boosted, reference_density=standard)
        scores = np.full(12, 0.25)
        _, offsets, budgets = bar_budget(adjusted, scores)
        np.testing.assert_array_equal(budgets, [1, 2, 1])
        self.assertEqual(len(select(adjusted, scores, offsets, budgets)), 4)
        with self.assertRaises(ValueError):
            override_density(grid.seconds, standard, windows=[(2, 4, 2.01)])

    def test_density_ramp_preserves_the_break_and_reaches_the_requested_scale(self):
        seconds = np.array([74, 75, 88, 90, 92, 94, 96, 98], dtype=float)
        ramp = override_density(seconds, np.ones(len(seconds)), [(75, 88, 0.08)], [(88, 96, 0.2, 1)])
        np.testing.assert_allclose(ramp, [1, 0.08, 0.2, 0.4, 0.6, 0.8, 1, 1])
        with self.assertRaises(ValueError):
            override_density(seconds, np.ones(len(seconds)), ramps=[(96, 88, 0.2, 1)])

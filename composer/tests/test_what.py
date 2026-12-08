import unittest
from fractions import Fraction

from astrodx.where.layout import check_retrieved_motifs
from collections import Counter

from astrodx.what.select import MASTER_CHORD_RATE, Directive, _mix_cost, select_patterns


def tap(lane):
    return {"kind": "tap", "ring_offset": lane}


def candidate(identifier, moves, shift=0.0):
    return {
        "motif_id": identifier, "family": "tap", "mean_shift_beats": shift,
        "max_shift_beats": shift, "example_source": {"title": "Reference", "level": 13.5},
        "gestures_by_anchor": moves,
    }


def window(bar, anchors, alternatives, status="matched"):
    return {"start_bar": bar, "span_bars": 1, "status": status,
            "anchors": [{"beat_tick": tick, "seconds": time} for tick, time in anchors],
            "alternatives": alternatives}


def retrieval(*windows):
    return {"schema_version": 1, "source": "Example", "level": 13.5,
            "when_ticks_per_beat": 48, "motif_ticks_per_beat": 192, "windows": list(windows)}


class WhatTests(unittest.TestCase):
    def test_chord_on_a_strong_accent_wins_only_in_a_spaced_active_phrase(self):
        early = candidate(1, [[tap(0), tap(4)], [tap(2)], [tap(6)]])
        late = candidate(2, [[tap(0)], [tap(2)], [tap(1), tap(6)]], 0.02)
        anchors = [(0, 0.0), (24, 0.15), (48, 0.30)]
        for phase, last, expected in (("active", 0.30, 2), ("break", 0.30, 1), ("active", 0.20, 1)):
            with self.subTest(phase=phase, last=last):
                section = window(0, [*anchors[:2], (48, last)], [early, late])
                for anchor in section["anchors"]:
                    anchor["phrase"] = phase
                chosen, = select_patterns(retrieval(section), chord_strength={48: 2.0})["windows"]
                self.assertEqual(chosen["selected"]["motif_id"], expected)
                self.assertEqual(chosen["anchors"], section["anchors"])

    def test_phrase_applies_at_each_anchor_and_preserves_approved_timing(self):
        pair = candidate(1, [[tap(0), tap(2)], [tap(1), tap(4)]])
        sparse = candidate(2, [[tap(0)], [tap(1), tap(4)]], 0.03)
        section = window(0, [(0, 74.9), (48, 75.0)], [pair, sparse])
        rest = window(1, [], [], "rest")
        result = select_patterns(retrieval(section, rest), [Directive(74, 75, "pre-drop")])
        first, second = result["windows"]
        self.assertEqual(first["phrase_by_anchor"], ["pre-drop", "active"])
        self.assertEqual(first["selected"]["motif_id"], 2)
        self.assertEqual(first["anchors"], section["anchors"])
        self.assertEqual(second["status"], "rest")
        self.assertIsNone(second["selected"])

    def test_avoids_crowding_over_a_sustained_hold(self):
        busy = candidate(1, [[{"kind": "hold", "ring_offset": 0, "duration_ticks": 192}],
                             [tap(2), tap(6)]])
        simple = candidate(2, [[tap(0)], [tap(2), tap(6)]], 0.03)
        result = select_patterns(retrieval(window(0, [(0, 0), (24, 0.25)], [busy, simple])))
        self.assertEqual(result["windows"][0]["selected"]["motif_id"], 2)
        self.assertGreater(result["metrics"]["retrieval_first"]["crowded_anchors"],
                           result["metrics"]["selected"]["crowded_anchors"])

    def test_audio_can_prefer_an_ordinary_slide_only_in_an_active_passage(self):
        basic = candidate(1, [[tap(0)], [tap(2)]])
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "^",
                 "duration_ticks": 96, "wait_ticks": 192}
        sustained = candidate(2, [[slide], [tap(2)]], 0.10)
        section = window(0, [(0, 1.0), (48, 1.5)], [basic, sustained])
        plan = retrieval(section)
        self.assertEqual(select_patterns(plan)["windows"][0]["selected"]["motif_id"], 1)
        calls = []

        def support(*args):
            calls.append(args)
            return 1.0

        active = select_patterns(plan, slide_support=support)
        self.assertEqual(active["windows"][0]["selected"]["motif_id"], 2)
        self.assertEqual(active["windows"][0]["anchors"], section["anchors"])
        self.assertEqual(calls, [(0.0, 1.0, 1.0, 0.5)])
        calls.clear()
        quiet = select_patterns(plan, [Directive(0, 2, "break")], slide_support=support)
        self.assertEqual(quiet["windows"][0]["selected"]["motif_id"], 1)
        self.assertEqual(calls, [])

    def test_intermediate_level_can_prefer_a_mix_of_holds_and_slides(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 96}
        dense = candidate(1, [[slide], [tap(1)], [slide], [tap(3)], [slide], [tap(6)]])
        mixed = candidate(2, [[slide], [tap(1)], [hold], [tap(3)], [hold], [tap(6)]])
        anchors = [(tick, tick / 96) for tick in (0, 24, 48, 72, 96, 120)]
        plan = retrieval(window(0, anchors, [dense, mixed]))
        for level, expected in ((12.5, 2), (13.5, 1)):
            with self.subTest(level=level):
                plan["level"] = level
                result = select_patterns(plan, slide_support=lambda *_: 0.3, hold_support=lambda *_: 0.25)
                selected, = result["windows"]
                self.assertEqual(selected["selected"]["motif_id"], expected)
                self.assertEqual(selected["anchors"], plan["windows"][0]["anchors"])

    def test_a_playable_touch_motif_outweighs_a_clashing_slide_before_layout(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        clashing = candidate(1, [[slide], [tap(3)]])
        touch = {"kind": "touch", "ring_offset": 0, "sensor_group": "C"}
        playable = candidate(2, [[tap(0)], [touch]], 0.05)
        section = window(0, [(0, 0), (72, 0.75)], [clashing, playable])
        plan = retrieval(section)
        check_retrieved_motifs(plan, [(Fraction(0), 120)], 0)
        self.assertFalse(clashing["playable_on_its_own"])
        self.assertTrue(playable["playable_on_its_own"])

        chosen = select_patterns(plan)["windows"][0]

        self.assertEqual(chosen["selected"]["motif_id"], 2)
        self.assertEqual(chosen["anchors"], section["anchors"])
        self.assertEqual([option["motif_id"] for option in chosen["fallbacks"]], [1])

    def test_touch_gesture_mix_tracks_a_percussive_phrase(self):
        anchors = [(0, 0.0), (48, 0.5), (96, 1.0), (144, 1.5)]
        touch = {"kind": "touch", "ring_offset": 0, "sensor_group": "C"}
        touches = candidate(1, [[touch] for _ in anchors])
        mixed = candidate(2, [[touch], [tap(1)], [tap(3)], [tap(5)]], 0.05)
        plan = retrieval(window(0, anchors, [touches, mixed]))
        unaccented = select_patterns(plan)["windows"][0]
        driving = select_patterns(plan, driving_ticks={tick for tick, _ in anchors})["windows"][0]

        self.assertEqual(unaccented["selected"]["motif_id"], 1)
        self.assertEqual(driving["selected"]["motif_id"], 2)
        self.assertEqual(driving["anchors"], unaccented["anchors"])

    def test_fast_active_window_preserves_a_mix_of_hold_touch_and_ring_taps(self):
        holds = [{"kind": "hold", "ring_offset": i, "duration_ticks": 48} for i in range(4)]
        touches = [{"kind": "touch", "ring_offset": i, "sensor_group": "B"} for i in range(4)]
        mixed = candidate(2, [[holds[0]], [tap(1)], [touches[2]], [tap(3)]], 0.12)
        # At Master levels a window made only of holds exceeds the authored hold share
        # even with audible support, so the mix wins at either tempo.
        for dense, slow in ((holds, 2), (touches, 1)):
            for seconds_per_beat, expected in ((0.20, 2), (0.45, slow)):
                with self.subTest(kind=dense[0]["kind"], seconds_per_beat=seconds_per_beat):
                    concentrated = candidate(1, [[note] for note in dense])
                    anchors = [(48 * i, seconds_per_beat * i) for i in range(4)]
                    plan = retrieval(window(0, anchors, [concentrated, mixed]))
                    support = (lambda *_: 1.0) if dense is holds else None
                    selected, = select_patterns(plan, hold_support=support)["windows"]
                    self.assertEqual(selected["selected"]["motif_id"], expected)
                    self.assertEqual(selected["anchors"], plan["windows"][0]["anchors"])

    def test_audible_hold_can_win_in_an_active_passage(self):
        basic = candidate(1, [[tap(0)], [tap(2)]])
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 96}
        held = candidate(2, [[hold], [tap(2)]], 0.10)
        section = window(0, [(0, 1.0), (48, 1.5)], [basic, held])
        plan = retrieval(section)
        self.assertEqual(select_patterns(plan)["windows"][0]["selected"]["motif_id"], 1)
        active = select_patterns(plan, hold_support=lambda *_: 1.0)
        self.assertEqual(active["windows"][0]["selected"]["motif_id"], 2)
        self.assertEqual(active["windows"][0]["anchors"], section["anchors"])
        quiet = select_patterns(plan, [Directive(0, 2, "break")], hold_support=lambda *_: 1.0)
        self.assertEqual(quiet["windows"][0]["selected"]["motif_id"], 1)

    def test_chord_preference_requires_time_to_free_both_hands(self):
        pair = candidate(1, [[tap(0), tap(4)]])
        single = candidate(2, [[tap(0)]])
        payload = retrieval(window(0, [(0, 0)], [single, pair]))
        payload["level"] = 10
        for option in (single, pair):
            option["example_source"]["level"] = 10
        result = select_patterns(payload)
        self.assertEqual(result["windows"][0]["selected"]["motif_id"], 1)

        crowded_pair = candidate(3, [[tap(0)], [tap(1), tap(4)], [tap(3)]])
        crowded = retrieval(window(0, [(0, 0), (4, 0.05), (8, 0.1)], [crowded_pair]))
        selected = select_patterns(crowded)
        self.assertEqual(selected["metrics"]["selected"].get("active_chords", 0), 0)

    def test_master_levels_keep_rewarding_chords_at_the_authored_rate(self):
        def reward(level, chords):
            counts = Counter(active_chord_slots=8, active_chords=chords)
            return -_mix_cost(0.0, level, 8, counts)

        self.assertEqual(MASTER_CHORD_RATE * 8, 2)
        for level in (13.7, 14, 14.5):
            with self.subTest(level=level):
                self.assertGreater(reward(level, 2), reward(level, 1))
                self.assertAlmostEqual(reward(level, 3), reward(level, 2))

    def test_master_levels_prefer_motifs_that_move_across_the_ring(self):
        anchors = [(i * 6, i * 0.15) for i in range(6)]
        stepping = candidate(1, [[tap(i % 2)] for i in range(6)])
        crossing = candidate(2, [[tap(i % 2 * 4)] for i in range(6)])
        for level, expected in ((12, None), (14, 2)):
            with self.subTest(level=level):
                payload = retrieval(window(0, anchors, [stepping, crossing]))
                payload["level"] = level
                selected = select_patterns(payload)["windows"][0]["selected"]["motif_id"]
                if expected is not None:
                    self.assertEqual(selected, expected)

    def test_automatic_phrases_yield_to_manual_directives(self):
        section = window(0, [(0, 0), (48, 0.5)], [])
        section["anchors"][0]["phrase"] = "break"
        section["anchors"][1]["phrase"] = "pre-drop"
        result = select_patterns(retrieval(section), [Directive(0, 0.4, "active")])
        self.assertEqual(result["windows"][0]["phrase_by_anchor"], ["active", "pre-drop"])

    def test_festival_slides_stay_out_of_quiet_phrases_and_are_spaced(self):
        basic = candidate(1, [[tap(0)]])
        slide = {"kind": "slide", "ring_offset": 0, "duration_ticks": 192,
                 "wait_ticks": 192, "segments": [{}, {}]}
        chain = {**candidate(2, [[slide]]), "family": "festival-slide"}
        sections = [window(bar, [(bar * 192, bar * 2)], [basic, chain]) for bar in range(8)]
        result = select_patterns(retrieval(*sections), [Directive(0, 1, "break"), Directive(8, 9, "pre-drop")])
        picked = [part["start_bar"] for part in result["windows"] if part["selected"]["family"] == "festival-slide"]
        self.assertTrue(picked)
        self.assertFalse(set(picked) & {0, 4})
        self.assertTrue(all(b - a >= 3 for a, b in zip(picked, picked[1:])))
        self.assertTrue(all(backup["family"] != "festival-slide" for part in result["windows"]
                            if part["start_bar"] not in picked for backup in part["fallbacks"]))

    def test_sequence_search_reduces_overlong_exact_repetitions(self):
        primary = candidate(1, [[tap(0)], [tap(1)]])
        secondary = candidate(2, [[tap(0)], [tap(2)]], 0.01)
        windows = [window(bar, [(bar * 192, bar * 2), (bar * 192 + 48, bar * 2 + 0.5)],
                          [primary, secondary]) for bar in range(5)]
        result = select_patterns(retrieval(*windows))
        metrics = result["metrics"]
        self.assertEqual(metrics["retrieval_first"]["repetitions_after_two"], 3)
        self.assertEqual(metrics["selected"]["repetitions_after_two"], 0)

    def test_recent_movement_is_varied_even_when_motif_ids_and_flags_differ(self):
        first = candidate(1, [[tap(0)], [tap(2)], [tap(3)], [tap(5)]])
        repeated = candidate(2, [[{**tap(0), "flags": "b"}], [tap(2)], [tap(3)], [tap(5)]])
        different = candidate(3, [[tap(0)], [tap(3)], [tap(2)], [tap(5)]], 0.03)

        def passage(bar, options):
            anchors = [(bar * 192 + i * 48, bar * 2 + i * 0.5) for i in range(4)]
            return window(bar, anchors, options)

        windows = [passage(0, [first]), passage(2, [repeated, different]),
                   passage(14, [repeated, different])]
        report = select_patterns(retrieval(*windows))
        self.assertEqual([w["selected"]["motif_id"] for w in report["windows"]], [1, 3, 2])
        self.assertEqual(report["metrics"]["retrieval_first"]["recent_pattern_reuses"], 1)
        self.assertEqual(report["metrics"]["selected"]["recent_pattern_reuses"], 0)
        self.assertEqual([w["anchors"] for w in report["windows"]], [w["anchors"] for w in windows])

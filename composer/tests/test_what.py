import unittest

from astrodx.what.select import Directive, select_patterns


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

    def test_sequence_search_reduces_overlong_exact_repetitions(self):
        primary = candidate(1, [[tap(0)], [tap(1)]])
        secondary = candidate(2, [[tap(0)], [tap(2)]], 0.01)
        windows = [window(bar, [(bar * 192, bar * 2), (bar * 192 + 48, bar * 2 + 0.5)],
                          [primary, secondary]) for bar in range(5)]
        result = select_patterns(retrieval(*windows))
        metrics = result["metrics"]
        self.assertEqual(metrics["retrieval_first"]["repetitions_after_two"], 3)
        self.assertEqual(metrics["selected"]["repetitions_after_two"], 0)

import io
import unittest
import zipfile
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from astrodx.chart.ir import Hold, Slide
from astrodx.chart.maidata import read_maidata
from astrodx.where.__main__ import export_text, pack
from astrodx.where.layout import Action, arrange
from astrodx.where.rules import (SLIDE_HAND_RECOVERY, forced_short_anchors, has_pad_conflict,
                                 musical_end, slide_duration, slide_landing_gap)


def document(*windows):
    return {"schema_version": 1, "when_ticks_per_beat": 48,
            "motif_ticks_per_beat": 192, "windows": list(windows)}


def window(bar, anchors, groups=None, span=1):
    return {"start_bar": bar, "span_bars": span,
            "anchors": [{"beat_tick": tick, "seconds": seconds} for tick, seconds in anchors],
            "selected": {"gestures_by_anchor": groups} if groups else None}


def tap(offset):
    return {"kind": "tap", "ring_offset": offset}


class ArrangementTests(unittest.TestCase):
    def test_exports_offsets_tempo_changes_and_simultaneous_hits(self):
        tempo = [(Fraction(0), 120.0), (Fraction(4), 180.0)]
        plan = document(window(0, [(0, 0.125)], [[tap(0), tap(4)]]),
                        window(1, [(192, 2.125), (240, 2.458333)], [[tap(1)], [tap(6)]]))
        timed, report = arrange(plan, tempo, 0.125, 5)
        text = export_text("Independent test draft", 5, 13.5, timed)
        output = read_maidata(text)
        self.assertEqual(output.first, 0.125)
        self.assertEqual(output.difficulties[0].level, "13+")
        parsed = output.parse(output.difficulties[0])
        self.assertEqual(parsed.chart.tempo, tempo)
        self.assertEqual(report["placed_anchors"], 3)
        self.assertEqual(len(parsed.chart.notes), 4)
        self.assertEqual(parsed.chart.notes[0].beat, parsed.chart.notes[1].beat)

    def test_simple_slide_and_hold_survive_arrangement(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                 "duration_ticks": 192, "wait_ticks": 192}
        hold = {"kind": "hold", "ring_offset": 5, "duration_ticks": 96}
        plan = document(window(0, [(0, 0), (120, 1.25)], [[slide], [hold]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 3)
        self.assertIsInstance(timed.chart.notes[0], Slide)
        self.assertIsInstance(timed.chart.notes[1], Hold)
        self.assertFalse(report["adjustments"])

    def test_infeasible_pair_over_a_hold_falls_back_to_taps(self):
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 192}
        plan = document(window(0, [(0, 0), (24, 0.25)], [[hold], [tap(3), tap(4)]]))
        timed, diagnostics = arrange(plan, [(Fraction(0), 120)], 0, 3)
        self.assertEqual(diagnostics["placed_anchors"], 2)
        self.assertNotIn("hold", diagnostics["note_types"])
        self.assertEqual(diagnostics["adjustments"], [{"bar": 0, "reason": "sustains_to_taps"}])

    def test_rejects_timing_from_a_different_audio_offset(self):
        plan = document(window(0, [(0, 0.125)], [[tap(0)]]))
        with self.assertRaisesRegex(ValueError, "anchors do not match"):
            arrange(plan, [(Fraction(0), 120)], 0, 3)

    def test_archives_chart_and_audio_under_one_folder(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "music.mp3"
            source.write_bytes(b"known audio bytes")
            path = root / "draft.zip"
            pack(path, "My Draft", source, "example chart")
            with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as archive:
                self.assertEqual(set(archive.namelist()), {"My Draft/maidata.txt", "My Draft/track.mp3"})
                self.assertEqual(archive.read("My Draft/track.mp3"), source.read_bytes())

    def test_selects_an_alternative_before_erasing_the_pattern(self):
        invalid = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 1, "shape": "-",
                   "duration_ticks": 192, "wait_ticks": 192}
        valid = {**invalid, "end_ring_offset": 4}
        section = window(0, [(0, 0)], [[invalid]])
        section["fallbacks"] = [{"gestures_by_anchor": [[valid]]}]
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 3)
        self.assertIsInstance(timed.chart.notes[0], Slide)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "alternate_motif"}])

    def test_a_hold_release_cannot_share_its_button_with_a_tap_or_hold(self):
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 768}
        for next_gesture in (tap(0), {**hold, "duration_ticks": 192}):
            second = window(1, [(192, 2.0)], [[next_gesture]])
            second["fallbacks"] = [{"gestures_by_anchor": [[tap(1)]]}]
            plan = document(window(0, [(0, 0)], [[hold]]), second)
            timed, report = arrange(plan, [(Fraction(0), 120)], 0, 5)
            self.assertIsInstance(timed.chart.notes[0], Hold)
            self.assertNotEqual(timed.chart.notes[0].button, timed.chart.notes[1].button)
            self.assertEqual(report["placed_anchors"], 2)
            prior = Action(0.0, 2.0, 5, 5, "hold")
            followup = Action(2.0, 2.5, 5, 5, next_gesture["kind"])
            self.assertTrue(has_pad_conflict((prior, followup)))
            elsewhere = Action(2.0, 2.5, 6, 6, next_gesture["kind"])
            self.assertFalse(has_pad_conflict((prior, elsewhere)))

    def test_landing_needs_half_beat_at_160_and_more_at_faster_tempos(self):
        for bpm in (160, 185):
            beat = 60 / bpm
            gap = slide_landing_gap(bpm)
            self.assertAlmostEqual(gap, beat * (0.5 if bpm == 160 else 1))
            slide = Action(0.2, 1.0, 2, 7, "slide", SLIDE_HAND_RECOVERY, gap)
            self.assertTrue(has_pad_conflict((slide, Action(1.0, 1.1, 7, 7, "tap"))))
            half_beat = 1.0 + beat / 2
            self.assertEqual(has_pad_conflict((slide, Action(half_beat, half_beat + 0.1, 7, 7, "tap"))),
                             bpm > 160)

    def test_a_pair_cannot_follow_a_slide_without_hand_recovery(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        plan = document(window(0, [(0, 0), (72, 0.75)], [[slide], [tap(1), tap(6)]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 3)
        self.assertFalse(any(isinstance(note, Slide) for note in timed.chart.notes))
        self.assertEqual(report["placed_anchors"], 2)

    def test_quick_slides_use_8th_normally_and_16th_below_120(self):
        for bpm, duration in ((119, Fraction(1, 4)), (120, Fraction(1, 2)), (185, Fraction(1, 2))):
            self.assertEqual(slide_duration(Fraction(1, 4), bpm), duration)
            note = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                    "duration_ticks": 48, "wait_ticks": 192}
            timed, _ = arrange(document(window(0, [(0, 0)], [[note]])), [(Fraction(0), bpm)], 0, 4)
            self.assertEqual(timed.chart.notes[0].paths[0].segments[0].length, duration)
        self.assertEqual(slide_duration(Fraction(3, 4), 185), Fraction(3, 4))

    def test_forced_16th_eligibility_requires_three_consecutive_3_16_starts(self):
        group = [{"kind": "slide", "duration_ticks": 96}]
        times = [(Fraction(0), 0), (Fraction(3, 4), 0.23), (Fraction(3, 2), 0.46)]
        self.assertEqual(forced_short_anchors(times, [group] * 3, 192), {beat for beat, _ in times})
        self.assertFalse(forced_short_anchors(times[:2], [group] * 2, 192))
        self.assertFalse(forced_short_anchors([(Fraction(i), 0.3 * i) for i in range(3)], [group] * 3, 192))

    def test_spaced_taps_in_breaks_vary_buttons(self):
        windows = [window(bar, [(bar * 192, bar * 2)], [[tap(0)]]) for bar in range(4)]
        for section in windows:
            section["phrase_by_anchor"] = ["break"]
        timed, _ = arrange(document(*windows), [(Fraction(0), 120)], 0, 9)
        buttons = [note.button for note in timed.chart.notes]
        self.assertTrue(all(a != b for a, b in zip(buttons, buttons[1:])))

    def test_silent_tail_trims_only_moments_after_the_song_end(self):
        rms = np.r_[np.full(200, 0.4), np.full(200, 0.0001)]
        cutoff = musical_end(np.arange(400) / 100, rms, 4.0)
        plan = document(window(0, [(0, 0), (96, 1)], [[tap(0)], [tap(1)]]),
                        window(1, [(240, 2.5)], [[tap(0)]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 4, song_end=cutoff)
        self.assertEqual([note.beat for note in timed.chart.notes], [0, 2])
        self.assertEqual(report["trimmed_tail_anchors"], 1)

    def test_forced_three_sixteenth_slides_shorten_only_when_the_normal_schedule_fails(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 168}
        second = {**slide, "ring_offset": 1, "end_ring_offset": 5, "wait_ticks": 240}
        third = {**slide, "ring_offset": 2, "end_ring_offset": 6, "wait_ticks": 192}
        plan = document(window(0, [(0, 0), (36, 0.3), (72, 0.6)],
                               [[slide], [second], [third, tap(7)]]))
        timed, report = arrange(plan, [(Fraction(0), 150)], 0, 2)
        durations = [note.paths[0].segments[0].length for note in timed.chart.notes if isinstance(note, Slide)]
        self.assertEqual(durations, [Fraction(1, 4)] * 3)
        self.assertEqual(report["adjustments"][0]["reason"], "forced_16th_slide")

    def test_exact_hold_release_leaves_only_one_free_hand_for_new_notes(self):
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 192}
        anchors = [(0, 0), (24, 0.25), (48, 0.5)]
        original = window(0, anchors, [[hold], [tap(3)], [tap(1), tap(4)]])
        backup = {"gestures_by_anchor": [[hold], [tap(3)], [tap(4)]]}
        original["fallbacks"] = [backup]
        timed, review = arrange(document(original), [(Fraction(0), 120)], 0, 3)
        self.assertIsInstance(timed.chart.notes[0], Hold)
        self.assertEqual(sum(note.beat == 1 for note in timed.chart.notes), 1)
        self.assertEqual(review["adjustments"][0]["reason"], "alternate_motif")

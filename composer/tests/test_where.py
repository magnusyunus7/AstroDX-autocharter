import io
import unittest
import zipfile
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from astrodx.chart.ir import Hold, Slide, Tap, Touch
from astrodx.chart.maidata import read_maidata
from astrodx.where.__main__ import export_text, pack
from astrodx.where.layout import (Action, EMPTY_HANDS, Hand, Layout, _actions, _LayoutTiming, _accented_slide_releases, _finish_chord_holds, _fit_repeats, _brushes, _finish_spaced_slides, _moment_actions, _paths_cross,
                                 _place_extra_taps,
                                 _schedule, _single_taps, arrange)
from astrodx.where.techniques import Technique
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
    def test_partial_motif_preserves_a_hold_before_an_unreachable_chord(self):
        ticks = (0, 24, 48, 72, 96, 100, 120, 144)
        short = {"kind": "hold", "ring_offset": 0, "duration_ticks": 48}
        section = window(0, [(tick, tick / 96) for tick in ticks],
                         [[short], [tap(1)], [tap(3), tap(7)], [tap(2)],
                          [tap(1), tap(5)], [tap(7)], [tap(3)], [tap(0)]])
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 3)
        self.assertEqual({note.beat for note in timed.chart.notes}, {Fraction(tick, 48) for tick in ticks})
        hold, = (note for note in timed.chart.notes if isinstance(note, Hold))
        self.assertEqual(hold.beat, 0)
        self.assertEqual(sum(note.beat == 1 for note in timed.chart.notes), 2)
        self.assertEqual(report["simplified_contacts"], 1)

    def test_fast_master_window_varies_a_uniform_touch_fallback(self):
        anchors = [(48 * i, 0.2 * i) for i in range(8)]
        primary = [[{"kind": "hold", "ring_offset": i, "duration_ticks": 1728}] for i in range(8)]
        backup = [[{"kind": "touch", "ring_offset": 0, "sensor_group": "C"}] for _ in anchors]
        for level, phase, mixed in ((13.5, "active", True), (12.5, "active", False), (13.5, "break", False)):
            with self.subTest(level=level, phase=phase):
                section = window(0, anchors, primary, span=2)
                section["fallbacks"] = [{"gestures_by_anchor": backup}]
                section["phrase_by_anchor"] = [phase] * len(anchors)
                plan = {**document(section), "level": level}
                timed, report = arrange(plan, [(Fraction(0), 300)], 0, 2)
                self.assertEqual([note.beat for note in timed.chart.notes], list(range(8)))
                self.assertEqual(report["note_types"], {"touch": 4, "tap": 4} if mixed else {"touch": 8})
                reason = "mixed_stationary_backup" if mixed else "alternate_motif"
                self.assertEqual(report["adjustments"], [{"bar": 0, "reason": reason}])

    def test_slow_accent_pair_keeps_the_head_and_leaves_a_rest_transition_untouched(self):
        tempo = [(Fraction(0), 60)]
        lead = window(0, [(168, 3.5)], [[tap(1)]])
        part = window(1, [(192, 4), (216, 4.5)], [[tap(0)], [tap(2)]])
        plan = document(lead, part)
        accents = {Fraction(4): 1.8}
        plain, _ = arrange(plan, tempo, 0, 6, chord_accents=accents)
        timed, report = arrange(plan, tempo, 0, 6, chord_accents=accents, slow_chords=True)
        partner, = set(timed.chart.notes) - set(plain.chart.notes)
        self.assertIsInstance(partner, Tap)
        self.assertEqual(partner.beat, 4)
        self.assertTrue(set(plain.chart.notes) <= set(timed.chart.notes))
        self.assertEqual(sum(n.beat == 4 for n in timed.chart.notes), 2)
        self.assertEqual(report["adjustments"], [{"bar": 1, "reason": "slow_accent_chord"}])
        lead["phrase_by_anchor"] = ["break"]
        protected, _ = arrange(plan, tempo, 0, 6, chord_accents=accents, slow_chords=True)
        self.assertEqual(sum(n.beat == 4 for n in protected.chart.notes), 1)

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

    def test_accented_slide_release_preserves_hits_and_leaves_clearance_for_a_chord(self):
        tempo = [(Fraction(0), 120)]

        def support(_, seconds, wait, length):
            return 2.0 if seconds == 0 else 0.0

        for tick, slide_count in ((72, 0), (96, 1)):
            with self.subTest(chord_tick=tick):
                floor = window(0, [(0, 0), (tick, tick / 96)], [[tap(0)], [tap(1), tap(5)]])
                plan = document(floor)
                plain, _ = arrange(plan, tempo, 0, 2)
                timed, report = arrange(plan, tempo, 0, 2, slide_support=support, landing_support=support)
                self.assertEqual(report["note_types"].get("slide", 0), slide_count)
                self.assertEqual(report["placed_anchors"], 2)
                self.assertEqual(timed.chart.notes[-2:], plain.chart.notes[-2:])
                self.assertEqual(len(timed.chart.notes), len(plain.chart.notes))
                floor["phrase_by_anchor"] = ["break", "active"]
                _, protected = arrange(plan, tempo, 0, 2, slide_support=support, landing_support=support)
                self.assertNotIn("slide", protected["note_types"])

    def test_paired_slide_burst_rephrases_only_an_active_passage(self):
        tempo = [(Fraction(0), 60)]
        ticks = (0, 12, 24, 48, 96, 108, 120, 144)
        passage = window(0, [(tick, tick / 48) for tick in ticks], [[tap(i % 4)] for i in range(len(ticks))])
        following = window(1, [(192, 4)], [[tap(1), tap(5)]])
        plan = document(passage, following)
        plain, _ = arrange(plan, tempo, 0, 6, paired_slide_starts=(Fraction(0),))
        timed, report = arrange(plan, tempo, 0, 6, slide_patterns=True, paired_slide_starts=(Fraction(0),))
        burst, = report["slide_patterns"]
        self.assertEqual((burst["name"], burst["stars"]), ("paired_slides", 12))
        self.assertEqual(burst["released_anchors"], ["1/4", "1/2", "1", "9/4", "5/2", "3"])
        self.assertEqual([n for n in timed.chart.notes if n.beat >= 4], plain.chart.notes[-2:])
        slides = [n for n in timed.chart.notes if isinstance(n, Slide)]
        self.assertEqual({n.paths[0].travel_beats for n in slides}, {Fraction(1, 4)})
        self.assertNotEqual([(n.start, n.paths) for n in slides[:6]], [(n.start, n.paths) for n in slides[6:]])
        self.assertTrue(timed.roundtrip())
        passage["phrase_by_anchor"] = ["pre-drop"] + ["active"] * (len(ticks) - 1)
        _, protected = arrange(plan, tempo, 0, 6, slide_patterns=True, paired_slide_starts=(Fraction(0),))
        self.assertFalse(protected["slide_patterns"])

    def test_paired_slides_follow_a_doubled_pulse_with_confirmed_grid_durations(self):
        beat_seconds = 60 / 114
        tempo = [(Fraction(0), 114)]
        ticks = (0, 24, 48, 96, 192, 216, 240, 288)
        windows = [window(bar, [(tick, tick / 48 * beat_seconds) for tick in part],
                          [[tap(i % 4)] for i in range(len(part))])
                   for bar, part in enumerate((ticks[:4], ticks[4:]))]
        windows.append(window(2, [(384, 8 * beat_seconds)], [[tap(1), tap(5)]]))
        timed, report = arrange(document(*windows), tempo, 0, 6, slide_patterns=True,
                                paired_slide_starts={Fraction(0): 2}, slide_support=lambda *args: 0)
        burst, = report["slide_patterns"]
        self.assertEqual(burst["stars"], 12)
        slides = [note for note in timed.chart.notes if isinstance(note, Slide)]
        self.assertEqual({note.beat for note in slides},
                         {Fraction(0), Fraction(2, 3), Fraction(4, 3), Fraction(4), Fraction(14, 3), Fraction(16, 3)})
        self.assertEqual({note.paths[0].travel_beats for note in slides}, {Fraction(1, 4)})
        self.assertEqual(timed.chart.tempo, tempo)
        self.assertTrue(timed.roundtrip())

    def test_sustained_cue_can_use_three_distinct_paired_slide_cells(self):
        tempo = [(Fraction(0), 60)]
        ticks = (0, 12, 24, 48, 96, 108, 120, 144, 192, 204, 216, 240)
        windows = []
        for bar, part in enumerate((ticks[:8], ticks[8:])):
            windows.append(window(bar, [(tick, tick / 48) for tick in part],
                                  [[tap(i % 4)] for i in range(len(part))]))
        windows.append(window(2, [(384, 8)], [[tap(1), tap(5)]]))
        timed, report = arrange(document(*windows), tempo, 0, 9, slide_patterns=True,
                                paired_slide_starts=(Fraction(0), Fraction(2)))
        burst, = report["slide_patterns"]
        self.assertEqual((burst["stars"], burst["end_seconds"]), (18, 6))
        self.assertEqual([note.beat for note in timed.chart.notes if isinstance(note, Tap)],
                         [Fraction(8), Fraction(8)])
        self.assertTrue(timed.roundtrip())

    def test_mid_bar_tempo_change_starts_a_line_with_the_current_divisor(self):
        for divisor in ("8", "1000"):
            with self.subTest(divisor=divisor):
                source = f"&inote_5=(172){{{divisor}}}1,,(57.333)3,2,\nE\n"
                document = read_maidata(source)
                chart = document.parse(document.difficulties[0])
                exported = export_text("Tempo marker", 5, 13.5, chart)
                self.assertIn(f"\n(57.333){{{divisor}}}", exported)
                parsed = read_maidata(exported)
                check = parsed.parse(parsed.difficulties[0])
                self.assertEqual(check.chart.tempo, chart.chart.tempo)
                self.assertEqual(check.chart.notes, chart.chart.notes)

    def test_simple_slide_and_hold_survive_arrangement(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                 "duration_ticks": 192, "wait_ticks": 192}
        hold = {"kind": "hold", "ring_offset": 5, "duration_ticks": 96}
        plan = document(window(0, [(0, 0), (120, 1.25)], [[slide], [hold]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 3)
        self.assertIsInstance(timed.chart.notes[0], Slide)
        self.assertIsInstance(timed.chart.notes[1], Hold)
        self.assertFalse(report["adjustments"])

    def test_grand_v_turn_survives_export_and_reserves_its_turning_pad(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 5,
                 "mid_ring_offset": 2, "shape": "V", "duration_ticks": 192, "wait_ticks": 192}
        plan = document(window(0, [(0, 0)], [[slide]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 3)
        text = export_text("Grand V example", 5, 13.5, timed)
        parsed = read_maidata(text)
        note, = parsed.parse(parsed.difficulties[0]).chart.notes
        segment, = note.paths[0].segments
        self.assertEqual(segment.shape, "V")
        self.assertIsNotNone(segment.mid)
        _, motion = _moment_actions(note, timed)
        turning_pad, start, end = next(hit for hit in motion.sweep if hit[0] == segment.mid - 1)
        self.assertTrue(has_pad_conflict([motion, Action(start, end, turning_pad, turning_pad, "tap")]))
        self.assertFalse(has_pad_conflict([motion, Action(end + 0.01, end + 0.1, turning_pad, turning_pad, "tap")]))
        self.assertEqual(report["note_types"], {"slide": 1})

    def test_grand_v_preserves_a_short_beat_duration_at_slow_tempo(self):
        route = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 5,
                 "mid_ring_offset": 2, "shape": "V", "duration_ticks": 64, "wait_ticks": 192}
        plan = document(window(0, [(0, 0)], [[route]]))
        timed, report = arrange(plan, [(Fraction(0), 57.333)], 0, 4)
        note, = timed.chart.notes
        self.assertEqual(note.paths[0].travel_beats, Fraction(1, 3))
        self.assertEqual(report["note_types"], {"slide": 1})

    def test_touch_chord_survives_arrangement_and_simai_round_trip(self):
        center = {"kind": "touch", "ring_offset": 0, "sensor_group": "C", "flags": "f"}
        edge = {"kind": "touch", "ring_offset": 0, "sensor_group": "E"}
        plan = document(window(0, [(0, 0), (48, 0.5)], [[tap(0), center], [edge]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 3)
        parsed = read_maidata(export_text("Touch example", 5, 13.5, timed))
        touches = [note for note in parsed.parse(parsed.difficulties[0]).chart.notes if isinstance(note, Touch)]
        self.assertEqual(report["note_types"], {"tap": 1, "touch": 2})
        self.assertEqual(touches[0], Touch(Fraction(0), "C", fw=True))
        self.assertTrue(touches[1].sensor.startswith("E"))

    def test_center_touch_clashes_with_diameter_slide_only_during_contact(self):
        chart = read_maidata("&inote_5=(120){8}1-5[2:1],,,,C,,,,\nE\n")
        timed = chart.parse(chart.difficulties[0])
        slide, touch = timed.chart.notes
        actions = _actions((slide,), timed)
        self.assertTrue(has_pad_conflict([*actions, *_moment_actions(touch, timed)]))
        self.assertFalse(has_pad_conflict([*actions, *_moment_actions(Touch(touch.beat, "E3"), timed)]))
        self.assertFalse(has_pad_conflict([*actions, *_moment_actions(Touch(Fraction(4), "C"), timed)]))

    def test_infeasible_pair_over_a_hold_falls_back_to_taps(self):
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 192}
        plan = document(window(0, [(0, 0), (24, 0.25)], [[hold], [tap(3), tap(4)]]))
        timed, diagnostics = arrange(plan, [(Fraction(0), 120)], 0, 3)
        self.assertEqual(diagnostics["placed_anchors"], 2)
        self.assertNotIn("hold", diagnostics["note_types"])
        self.assertEqual(diagnostics["adjustments"], [{"bar": 0, "reason": "sustains_to_taps"}])

    def test_festival_slide_round_trip_keeps_both_duration_forms(self):
        for first_length, last_length in ((None, 192), (96, 96)):
            with self.subTest(first_length=first_length):
                chain = {"kind": "slide", "ring_offset": 0, "duration_ticks": 192, "wait_ticks": 192,
                         "segments": [{"shape": "cw", "end_ring_offset": 3, "duration_ticks": first_length},
                                      {"shape": "-", "end_ring_offset": 6, "duration_ticks": last_length}]}
                timed, report = arrange(document(window(0, [(0, 0)], [[chain]])),
                                        [(Fraction(0), 120)], 0, 2)
                output = read_maidata(export_text("Festival example", 5, 13.5, timed))
                note, = output.parse(output.difficulties[0]).chart.notes
                path, = note.paths
                self.assertEqual(path.travel_beats, 1)
                self.assertEqual(path.segments[0].length, Fraction(1, 2) if first_length else None)
                self.assertEqual(report["festival_slides"], 1)
                _, action = _moment_actions(note, timed)
                button, start, end = action.waypoint
                self.assertEqual(action.end, 1.0)
                self.assertTrue(has_pad_conflict([action, Action(start - 0.04, start + 0.04, button, button, "tap")]))
                self.assertTrue(has_pad_conflict([action, Action(0.1, end + 0.04, button, button, "hold")]))
                self.assertFalse(has_pad_conflict([action, Action(start, end, (button + 1) % 8,
                                                                 (button + 1) % 8, "tap")]))

    def test_continuous_uses_distinct_stars_and_reserves_both_turns(self):
        moments = [(0, 0), (48, 0.4), (96, 0.8)]
        section = window(0, moments)
        plan = document(section)
        timed, report = arrange(plan, [(Fraction(0), 150)], 0, 2.0, slide_patterns=True)
        sample = read_maidata(export_text("Continuous handoff test", 5, 13.5, timed))
        parsed = sample.parse(sample.difficulties[0])
        notes = parsed.chart.notes
        self.assertEqual(len(notes), 3)
        for a, b in zip(notes, notes[1:]):
            self.assertEqual(len(a.paths[0].segments), 1)
            self.assertEqual(a.paths[0].segments[-1].end, b.start)
            self.assertEqual(a.beat + a.paths[0].wait + a.paths[0].travel_beats, b.beat + b.paths[0].wait)
        technique = Technique("continuous", tuple(n.beat for n in notes))
        actions = _actions(notes, parsed, (technique,))
        chain, = (a for a in actions if a.kind == "slide")
        pad, entry, exit = chain.handoffs[0]
        self.assertTrue(has_pad_conflict([*actions, Action(entry, exit, pad, pad, "tap")]))
        star = next(a for a in actions if a.kind == "star" and abs(a.start - 0.8) < 1e-6)
        third = next(p for p in range(8) if p not in (pad, star.button))
        tap = Action(star.start, star.end, third, third, "tap")
        self.assertFalse(_schedule(sorted([*actions, tap], key=lambda a: a.start), EMPTY_HANDS))
        self.assertEqual(report["slide_patterns"][0]["stars"], 3)

    def test_optional_handoffs_need_an_audible_opening_when_audio_is_available(self):
        moments = [(0, 0), (48, 0.4), (96, 0.8)]
        for support, expected in (({0: 0.45, 1: 0.8}, [0.0]), ({0: 0.12, 1: 0.8}, [0.4]),
                                  ({0: 0.12, 2: 0.8}, []), ({0: 0.40}, [])):
            with self.subTest(support=support):
                timed, report = arrange(
                    document(window(0, moments)), [(Fraction(0), 150)], 0, 2.0,
                    slide_patterns=True, slide_support=lambda beat, *_: support.get(beat, 0),
                )
                self.assertEqual([pattern["seconds"] for pattern in report["slide_patterns"]], expected)
                self.assertEqual(len({note.beat for note in timed.chart.notes}), len(moments))

    def test_continuous_keeps_a_playable_hold_after_its_slide_body_finishes(self):
        hold = {"kind": "hold", "ring_offset": 5, "duration_ticks": 192}
        moments = [(0, 0.0), (48, 0.4), (96, 0.8), (288, 2.4)]
        section = window(0, moments, [[tap(0)], [tap(4)], [tap(1)], [hold]], span=2)

        timed, report = arrange(document(section), [(Fraction(0), 150)], 0, 3.2, slide_patterns=True)

        self.assertEqual(report["slide_patterns"], [{"name": "continuous", "seconds": 0.0, "stars": 3}])
        self.assertEqual(report["placed_anchors"], 4)
        self.assertEqual([type(note) for note in timed.chart.notes], [Slide, Slide, Slide, Hold])
        self.assertEqual(timed.chart.notes[-1].length, 1)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "preserved_technique_surroundings"}])

    def test_continuous_arcs_keep_extra_taps_off_the_swept_pads(self):
        text = "&inote_5=(175){8}3<5[4:1],6,5<8[4:1],4,6,7,4,6,\nE\n"
        doc = read_maidata(text)
        timed = doc.parse(doc.difficulties[0])
        notes = timed.chart.notes
        technique = Technique("continuous", (Fraction(0), Fraction(1)))
        fixed = [note for note in notes if isinstance(note, Slide)]
        actions = _actions(fixed, timed, (technique,))
        chain, = (action for action in actions if action.kind == "slide")
        self.assertEqual({pad + 1 for pad, _, _ in chain.sweep}, {3, 4, 5, 6, 7, 8})
        on_path = next(note for note in notes if isinstance(note, Tap) and note.beat == Fraction(3, 2))
        away = Tap(on_path.beat, 1)
        late = Tap(Fraction(3), 4)
        self.assertTrue(has_pad_conflict([*actions, *_moment_actions(on_path, timed)]))
        self.assertFalse(has_pad_conflict([*actions, *_moment_actions(away, timed)]))
        self.assertFalse(has_pad_conflict([*actions, *_moment_actions(late, timed)]))
        relocated = _place_extra_taps(notes, technique, timed)
        self.assertEqual([note.beat for note in relocated], [note.beat for note in notes])
        self.assertNotEqual(relocated[3].button, on_path.button)
        self.assertFalse(has_pad_conflict(_actions(relocated, timed, (technique,))))

    def test_auto_curves_sweep_intermediate_pads_across_the_ring_wrap(self):
        doc = read_maidata("&inote_5=(120){8}7^2[4:1],,,,,,,,\nE\n")
        timed = doc.parse(doc.difficulties[0])
        _, slide = _moment_actions(timed.chart.notes[0], timed)
        self.assertEqual([pad + 1 for pad, _, _ in slide.sweep], [7, 8, 1, 2])
        _, start, end = slide.sweep[1]
        collision = Action(start, end, 7, 7, "star")
        late = Action(end + 0.020, end + 0.110, 7, 7, "tap")
        self.assertTrue(has_pad_conflict([slide, collision]))
        self.assertFalse(has_pad_conflict([slide, late]))

    def test_tap_just_behind_a_passing_star_is_a_splash(self):
        # 120 BPM: the star waits one beat (0.5 s), then crosses 8 a third of the way to 2.
        doc = read_maidata("&inote_5=(120){8}7^2[4:1],,,,,,,,\nE\n")
        timed = doc.parse(doc.difficulties[0])
        _, slide = _moment_actions(timed.chart.notes[0], timed)
        crossing = 0.5 + 0.5 / 3
        early_window = Action(crossing + 0.08, crossing + 0.17, 7, 7, "tap")
        clear = Action(crossing + 0.12, crossing + 0.21, 7, 7, "tap")
        self.assertTrue(has_pad_conflict([slide, early_window]))
        self.assertFalse(has_pad_conflict([slide, clear]))

    def test_umiyuri_requires_the_star_hand_to_tap_and_return(self):
        ticks = (0, 16, 32, 108, 124, 140)
        moments = [(tick, tick / 120) for tick in ticks]
        plan = document(window(0, moments))
        timed, report = arrange(plan, [(Fraction(0), 150)], 0, 2.0, slide_patterns=True)
        self.assertEqual(report["slide_patterns"], [{"name": "umiyuri", "seconds": 0.0, "stars": 2}])
        technique = Technique("umiyuri", tuple(Fraction(tick, 48) for tick in ticks))
        actions = _actions(timed.chart.notes, timed, (technique,))
        _, _, schedule = _schedule(actions, EMPTY_HANDS)[0]
        left, right = ({hand for action, hand in schedule if action.affinity == (Fraction(0), i)}
                       for i in (0, 1))
        self.assertEqual((len(left), len(right)), (1, 1))
        self.assertTrue(left.isdisjoint(right))
        self.assertEqual(sum(action.kind == "slide" for action in actions), 2)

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

    def test_fallback_prefers_a_playable_motif_without_recent_movement_reuse(self):
        primary = [[tap(pad)] for pad in (0, 2, 3, 5)]
        repeated = [[{**tap(0), "flags": "b"}], *primary[1:]]
        fresh = [[tap(pad)] for pad in (0, 3, 2, 6)]
        impossible = [[{"kind": "hold", "ring_offset": 0, "duration_ticks": 1536}], *primary[1:]]
        initial = window(0, [(i * 48, i * 0.5) for i in range(4)], primary)
        for bar, options, expect_repeat in ((1, [repeated, fresh], False),
                                            (1, [repeated], True),
                                            (11, [repeated, fresh], True)):
            with self.subTest(bar=bar, alternatives=len(options)):
                anchors = [(bar * 192 + i * 48, bar * 2 + i * 0.5) for i in range(4)]
                section = window(bar, anchors, impossible)
                section["fallbacks"] = [{"gestures_by_anchor": groups} for groups in options]
                accents = frozenset(Fraction(4 * bar + i) for i in (1, 2))
                timed, report = arrange(document(initial, section), [(Fraction(0), 120)], 0, 26,
                                        repeat_accents=accents)
                first_fallback_note = next(note for note in timed.chart.notes if note.beat == 4 * bar)
                self.assertEqual(bool(first_fallback_note.brk), expect_repeat)
                self.assertEqual(report["recent_movement_reuses"], int(expect_repeat and bar == 1))
                self.assertEqual(report["placed_anchors"], 8)
                self.assertEqual(report["simplified_contacts"], 0)
                self.assertEqual(report["adjustments"], [{"bar": bar, "reason": "alternate_motif"}])

    def test_break_motifs_keep_one_stationary_contact_and_preserve_builds(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 2,
                 "shape": "-", "wait_ticks": 192, "duration_ticks": 96}
        touch = {"kind": "touch", "ring_offset": 3, "sensor_group": "B"}
        rest = window(0, [(0, 0), (48, .5)], [[slide, touch], [slide]])
        rest["phrase_by_anchor"] = ["break", "break"]
        build = window(1, [(192, 2), (288, 3)], [[slide, tap(4)], [tap(2)]])
        build["phrase_by_anchor"] = ["pre-drop", "pre-drop"]
        chart, report = arrange(document(rest, build), [(Fraction(0), 120)], 0, 4)
        rest_notes = [note for note in chart.chart.notes if note.beat < 4]
        self.assertEqual([type(note) for note in rest_notes], [Touch, Tap])
        self.assertEqual([note.beat for note in rest_notes], [Fraction(0), Fraction(1)])
        self.assertEqual(sum(note.beat == 4 for note in chart.chart.notes), 2)
        self.assertTrue(any(isinstance(note, Slide) and note.beat == 4 for note in chart.chart.notes))
        self.assertEqual(report["simplified_contacts"], 0)

    def test_quiet_repeats_move_within_the_sensor_ring_and_preserve_center_touches(self):
        moments = [(0, 0.0), (48, 0.5), (96, 1.0), (144, 1.5)]
        edge = {"kind": "touch", "sensor_group": "E", "ring_offset": 0}
        center = {"kind": "touch", "sensor_group": "C", "ring_offset": 0}
        section = window(0, moments, [[edge], [edge], [center], [center]])
        section["phrase_by_anchor"] = ["break"] * len(moments)
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 3)
        self.assertNotEqual(timed.chart.notes[0].sensor, timed.chart.notes[1].sensor)
        self.assertEqual([note.sensor[0] for note in timed.chart.notes], ["E", "E", "C", "C"])
        self.assertEqual([note.beat for note in timed.chart.notes], list(map(Fraction, range(4))))
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "varied_quiet_touches"}])

    def test_quiet_single_taps_use_nearby_pads_without_moving_hits(self):
        moments = [(0, 0), (72, 0.75), (144, 1.5)]
        section = window(0, moments, [[tap(2)], [tap(2)], [tap(2)]])
        section["phrase_by_anchor"] = ["break"] * len(moments)
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 3)
        notes = timed.chart.notes

        self.assertEqual([note.beat for note in notes], [Fraction(0), Fraction(3, 2), Fraction(3)])
        self.assertNotEqual(notes[0].button, notes[1].button)
        self.assertNotEqual(notes[1].button, notes[2].button)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "varied_quiet_taps"}])

    def test_spaces_an_unaccented_rapid_tap_in_a_chord(self):
        anchors = [(0, 0.0), (24, 0.15), (48, 0.30), (72, 0.45)]
        for protect in ("none", "accent", "flag", "break"):
            with self.subTest(protect=protect):
                repeated = {**tap(0), "flags": "x"} if protect == "flag" else tap(0)
                section = window(0, anchors, [[tap(0)], [repeated, tap(4)], [tap(3)], [tap(6)]])
                if protect == "break":
                    section["phrase_by_anchor"] = ["break"] * len(anchors)
                accents = frozenset({Fraction(1, 2)}) if protect == "accent" else frozenset()
                timed, report = arrange(document(section), [(Fraction(0), 200)], 0, 2,
                                        repeat_accents=accents)
                actual = timed.chart.notes
                self.assertEqual([note.beat for note in actual],
                                 [Fraction(0), Fraction(1, 2), Fraction(1, 2), Fraction(1), Fraction(3, 2)])
                self.assertEqual(report["note_types"], {"tap": 5})
                self.assertEqual(report["spaced_rapid_taps"], int(protect == "none"))
                self.assertEqual(actual[0].button in {note.button for note in actual[1:3]}, protect != "none")

    def test_spaces_two_rapid_returns_without_moving_an_accented_hit(self):
        anchors = [(i * 24, i * 0.15) for i in range(5)]
        groups = [[tap(0)], [tap(0), tap(4)], [tap(3)], [tap(3), tap(7)], [tap(5)]]
        for protect_second in (False, True):
            with self.subTest(protect_second=protect_second):
                accents = frozenset({Fraction(3, 2)}) if protect_second else frozenset()
                timed, report = arrange(document(window(0, anchors, groups)), [(Fraction(0), 200)], 0, 2,
                                        repeat_accents=accents)
                beats = [Fraction(i, 2) for i in range(5)]
                pads = [{note.button for note in timed.chart.notes if note.beat == beat} for beat in beats]
                self.assertEqual(list(map(len, pads)), [1, 2, 1, 2, 1])
                self.assertFalse(pads[0] & pads[1])
                self.assertEqual(bool(pads[2] & pads[3]), protect_second)
                self.assertEqual(report["spaced_rapid_taps"], 1 if protect_second else 2)

    def test_unaccented_repeat_at_end_of_motif_can_move_before_next_window(self):
        body = window(0, [(tick, tick / 160) for tick in (96, 120, 144, 168)],
                      [[tap(0)], [tap(3)], [tap(5)], [tap(5)]])
        following = window(1, [(192, 1.2)], [[tap(6)]])
        tempo = [(Fraction(0), 200)]
        for audible in (False, True):
            with self.subTest(audible=audible):
                chart, report = arrange(
                    document(body, following), tempo, 0, 2,
                    repeat_accents=frozenset({Fraction(7, 2)}),
                    repeat_pair_support=lambda *_: audible,
                )
                notes = chart.chart.notes
                self.assertEqual([note.beat for note in notes], [2, Fraction(5, 2), 3, Fraction(7, 2), 4])
                self.assertEqual(notes[2].button == notes[3].button, audible)
                self.assertEqual(report["spaced_rapid_taps"], int(not audible))

    def test_recent_motif_varies_only_an_unprotected_interior_tap(self):
        primary = [[tap(0)], [{**tap(2), "flags": "x"}], [tap(3)], [tap(5)]]
        invalid = [[{"kind": "hold", "ring_offset": 0, "duration_ticks": 1536}], *primary[1:]]
        initial = window(0, [(i * 48, i * 0.5) for i in range(4)], primary)
        anchors = [(192 + i * 48, 2 + i * 0.5) for i in range(4)]

        def direction(notes):
            taps = [note.button for note in notes]
            steps = tuple((b - a) % 8 for a, b in zip(taps, taps[1:]))
            return min(steps, tuple(-step % 8 for step in steps))

        for use_fallback in (False, True):
            for protect_tap in (False, True):
                with self.subTest(fallback=use_fallback, protected=protect_tap):
                    section = window(1, anchors, invalid if use_fallback else primary)
                    if use_fallback:
                        section["fallbacks"] = [{"gestures_by_anchor": primary}]
                    accents = frozenset({Fraction(6)}) if protect_tap else frozenset()
                    timed, report = arrange(document(initial, section), [(Fraction(0), 120)], 0, 5,
                                            repeat_accents=accents)
                    notes = timed.chart.notes
                    self.assertEqual([note.beat for note in notes], list(range(8)))
                    self.assertEqual(report["note_types"], {"tap": 8})
                    self.assertTrue(notes[5].ex)
                    self.assertEqual(direction(notes[:4]) == direction(notes[4:]), protect_tap)
                    self.assertEqual(report["varied_recent_motifs"], int(not protect_tap))
                    self.assertEqual(report["recent_movement_reuses"], int(protect_tap))
                    self.assertEqual(report["simplified_contacts"], 0)
                    if use_fallback:
                        self.assertEqual(report["adjustments"], [{"bar": 1, "reason": "alternate_motif"}])

    def test_leaves_both_hands_available_for_close_hits_in_the_next_bar(self):
        hold = {"kind": "hold", "ring_offset": 0, "duration_ticks": 192}
        previous = window(0, [(144, 1.5)], [[hold]])
        previous["fallbacks"] = [{"gestures_by_anchor": [[tap(0)]]}]
        following = window(1, [(192, 2.0), (198, 2.0625)], [[tap(0)], [tap(4)]])

        timed, report = arrange(document(previous, following), [(Fraction(0), 120)], 0, 4)

        self.assertEqual([note.beat for note in timed.chart.notes], [3, 4, Fraction(33, 8)])
        self.assertTrue(all(isinstance(note, Tap) for note in timed.chart.notes))
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "alternate_motif"}])

    def test_active_slide_fallback_preserves_the_slide_when_a_legal_route_exists(self):
        invalid = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 1, "shape": "-",
                   "duration_ticks": 192, "wait_ticks": 192}
        valid = {**invalid, "end_ring_offset": 3}
        section = window(0, [(0, 0)], [[invalid]])
        section["fallbacks"] = [{"gestures_by_anchor": [[tap(0)]]}, {"gestures_by_anchor": [[valid]]}]
        for phrase, expected in (("active", Slide), ("break", Tap)):
            with self.subTest(phrase=phrase):
                section["phrase_by_anchor"] = [phrase]
                timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 3)
                self.assertIsInstance(timed.chart.notes[0], expected)
                self.assertEqual(report["placed_anchors"], 1)

    def test_conflicting_active_slide_can_keep_its_start_and_duration_on_a_nearby_pad(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 192, "wait_ticks": 192}
        section = window(0, [(0, 0.0), (96, 1.0)], [[slide], [tap(3)]])
        section["fallbacks"] = [{"gestures_by_anchor": [[tap(0)], [tap(3)]]}]
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 3)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "rerouted_slide"}])
        self.assertEqual(report["placed_anchors"], 2)
        kept, following = timed.chart.notes
        path = kept.paths[0]
        self.assertEqual((path.wait, path.travel_beats), (Fraction(1), Fraction(1)))
        self.assertNotEqual(path.segments[-1].end, following.button)

    def test_repair_keeps_a_second_slide_before_trying_a_sparser_motif(self):
        first = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 192, "wait_ticks": 192}
        second = {**first, "ring_offset": 5, "end_ring_offset": 7, "duration_ticks": 96}
        section = window(0, [(0, 0.0), (96, 1.0), (144, 1.5)],
                         [[first], [tap(3)], [second]], span=2)
        section["fallbacks"] = [{"gestures_by_anchor": [[tap(0)], [tap(3)], [second]]}]
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 5)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "rerouted_slide"}])
        self.assertEqual(report["placed_anchors"], 3)
        self.assertEqual(sum(isinstance(note, Slide) for note in timed.chart.notes), 2)

    def test_simplifying_one_slide_keeps_other_playable_gestures_and_anchors(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        blocked = {**slide, "end_ring_offset": 1, "flags": "bxB"}
        hold = {"kind": "hold", "ring_offset": 5, "duration_ticks": 96}
        anchors = [(0, 0), (72, 0.75), (168, 1.75)]
        section = window(0, anchors, [[blocked], [slide], [hold]], span=2)
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 4)
        self.assertEqual([type(note) for note in timed.chart.notes], [Tap, Slide, Hold])
        self.assertTrue(timed.chart.notes[0].brk)
        self.assertTrue(timed.chart.notes[0].ex)
        self.assertEqual(report["placed_anchors"], 3)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "one_slide_to_tap"}])
        self.assertEqual(report["simplified_contacts"], 1)

    def test_single_tap_fallback_searches_beyond_pads_covered_by_a_slide(self):
        slide = Action(0.8, 1.3, 4, 6, "slide",
                       sweep=tuple((pad, 0.94, 1.10) for pad in (4, 5, 6)))
        incoming = Layout(hands=(Hand(0.88, 5), Hand(1.41, 6)), schedule=((slide, 1),))

        placed = _single_taps(incoming, [(Fraction(2), 1.0)], 0, True, set(), frozenset())

        self.assertEqual(placed.dropped, 0)
        tap, = placed.notes
        self.assertEqual(tap.beat, 2)
        self.assertNotIn(tap.button, (5, 6, 7))
        self.assertFalse(has_pad_conflict([action for action, _ in placed.schedule]))

    def test_slide_fallback_prefers_the_option_that_keeps_more_playable_slides(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        blocked = {**slide, "end_ring_offset": 1}
        anchors = [(0, 0), (72, 0.75), (168, 1.75)]
        section = window(0, anchors, [[blocked], [blocked], [slide]], span=2)
        section["fallbacks"] = [{"gestures_by_anchor": [[tap(2)], [tap(6)], [slide]]},
                                {"gestures_by_anchor": [[slide], [slide], [tap(6)]]}]
        timed, report = arrange(document(section), [(Fraction(0), 120)], 0, 4)
        self.assertEqual(sum(isinstance(note, Slide) for note in timed.chart.notes), 2)
        self.assertEqual(report["placed_anchors"], 3)
        self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "alternate_motif"}])

    def test_accent_slide_keeps_timing_and_respects_quiet_cues_and_chords(self):
        tempo = [(Fraction(0), 120)]
        anchors = [(0, 0.0), (48, 0.5), (72, 0.75)]
        for protected, expected in (("none", Slide), ("quiet", Tap), ("chord", Tap)):
            with self.subTest(protected=protected):
                tail = [tap(3), tap(5)] if protected == "chord" else [tap(3)]
                section = window(0, anchors, [[tap(0)], [tap(2)], tail])
                if protected == "quiet":
                    section["phrase_by_anchor"] = ["active", "break", "active"]
                timed, report = arrange(
                    document(section), tempo, 0, 3,
                    slide_support=lambda beat, *_: float(beat == 0),
                )
                notes = timed.chart.notes
                self.assertIsInstance(notes[0], expected)
                self.assertEqual({note.beat for note in notes}, {Fraction(0), Fraction(1), Fraction(3, 2)})
                self.assertEqual(report["placed_anchors"], 3)
                if isinstance(notes[0], Slide):
                    self.assertEqual(notes[0].paths[0].travel_beats, Fraction(1, 2))
                    self.assertEqual(notes[0].paths[0].segments[0].shape, "-")

    def test_paired_accent_slide_preserves_the_other_tap_and_respects_later_pairs(self):
        tempo = [(Fraction(0), 120)]
        anchors = [(0, 0.0), (48, 0.5), (72, 0.75)]
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                tail = [tap(3), tap(5)] if blocked else [tap(3)]
                section = window(0, anchors, [[tap(0), tap(4)], [tap(2)], tail])
                timed, report = arrange(
                    document(section), tempo, 0, 3,
                    slide_support=lambda beat, *_: float(beat == 0),
                )
                notes = [note for note in timed.chart.notes if note.beat == 0]
                self.assertEqual(len(notes), 2)
                self.assertEqual(sum(isinstance(note, Slide) for note in notes), int(not blocked))
                self.assertEqual(report["placed_anchors"], 3)

    def test_accent_slide_can_share_a_window_with_a_spaced_motif_slide(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        anchors = [(0, 0), (96, 1.0), (192, 2.0), (312, 3.25)]
        section = window(0, anchors, [[slide], [tap(6)], [tap(2)], [tap(0), tap(4)]], span=2)
        for accent, expected in ((2, {0}), (4, {0, 4})):
            with self.subTest(accent=accent):
                timed, report = arrange(
                    document(section), [(Fraction(0), 120)], 0, 5,
                    slide_support=lambda beat, *_: float(beat == accent),
                )
                self.assertEqual({note.beat for note in timed.chart.notes if isinstance(note, Slide)}, expected)
                self.assertEqual(sum(note.beat == Fraction(13, 2) for note in timed.chart.notes), 2)
                self.assertEqual(report["placed_anchors"], len(anchors))

    def test_slide_release_can_follow_a_slow_triplet_accent(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 2, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        for bpm, early_tick, expected in ((60, 16, Fraction(1, 3)), (60, 24, Fraction(1, 4)),
                                           (120, 16, Fraction(1, 2))):
            with self.subTest(bpm=bpm, early_tick=early_tick):
                ticks = (0, early_tick, 48, 120)
                anchors = [(tick, tick * 60 / (48 * bpm)) for tick in ticks]
                section = window(0, anchors, [[slide], [tap(6)], [tap(7)], [tap(4)]])
                timed, report = arrange(
                    document(section), [(Fraction(0), bpm)], 0, 5,
                    landing_support=lambda beat, _, wait, duration: 2.0 * (beat == 0 and duration == Fraction(1, 3)),
                )
                note = timed.chart.notes[0]
                self.assertIsInstance(note, Slide)
                self.assertEqual(note.paths[0].travel_beats, expected)
                self.assertEqual(report["placed_anchors"], len(anchors))

    def test_chord_accents_need_a_spaced_active_tap(self):
        for accent, quiet, next_tick, count in (
            (1, False, 108, 2), (1, True, 108, 1), (2, False, 108, 2), (2, False, 104, 1),
        ):
            with self.subTest(accent=accent, quiet=quiet, next_tick=next_tick):
                anchors = [(tick, tick / 96) for tick in (0, 48, 96, next_tick, 144)]
                section = window(0, anchors, [[tap(0)], [tap(1)], [tap(2)], [tap(3)], [tap(4)]])
                if quiet:
                    section["phrase_by_anchor"] = ["active", "break", "active", "active", "active"]
                timed, report = arrange(
                    document(section), [(Fraction(0), 120)], 0, 3, chord_accents=frozenset({Fraction(accent)}),
                )
                self.assertEqual(sum(note.beat == accent for note in timed.chart.notes), count)
                self.assertEqual(report["placed_anchors"], len(anchors))

    def test_chord_uses_the_stronger_attack_when_both_positions_are_reachable(self):
        anchors = [(tick, tick / 96) for tick in (0, 24, 48, 84, 132)]
        section = window(0, anchors, [[tap(0)], [tap(1)], [tap(2)], [tap(3)], [tap(4)]])
        strong, weak = Fraction(1, 2), Fraction(7, 4)
        timed, report = arrange(
            document(section), [(Fraction(0), 120)], 0, 3, chord_accents={strong: 1.8, weak: 0.9},
        )
        self.assertEqual(sum(note.beat == strong for note in timed.chart.notes), 2)
        self.assertEqual(sum(note.beat == weak for note in timed.chart.notes), 1)
        self.assertEqual(report["placed_anchors"], len(anchors))

    def test_a_slide_pair_cannot_leave_both_hands_unavailable_at_the_next_bar(self):
        left = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 2, "shape": "-",
                "duration_ticks": 96, "wait_ticks": 192}
        right = {**left, "ring_offset": 4, "end_ring_offset": 6}
        first = window(0, [(120, 1.25)], [[left, right]])
        first["fallbacks"] = [{"gestures_by_anchor": [[left, tap(4)]]}]
        second = window(1, [(192, 2.0)], [[tap(0)]])
        timed, report = arrange(document(first, second), [(Fraction(0), 120)], 0, 4)
        self.assertEqual(report["placed_anchors"], 2)
        self.assertEqual(sum(isinstance(note, Slide) for note in timed.chart.notes), 1)
        self.assertTrue(any(note.beat == 4 for note in timed.chart.notes))

    def test_slow_accent_slide_prefers_a_clearly_supported_early_launch(self):
        tempo = [(Fraction(0), 60)]
        anchors = [(0, 0), (24, 0.5), (72, 1.5)]
        section = window(0, anchors, [[tap(0)], [tap(4)], [tap(6)]])
        for score, expected in ((0.9, Fraction(3, 4)), (0.69, Fraction(1))):
            with self.subTest(score=score):
                def slide_support(beat, seconds, wait, duration):
                    if beat != 0:
                        return 0.0
                    return {Fraction(3, 4): score, Fraction(1): 0.65}.get(wait, 0.0)

                timed, report = arrange(document(section), tempo, 0, 4, slide_support=slide_support)
                slide = timed.chart.notes[0]
                self.assertIsInstance(slide, Slide)
                self.assertEqual(slide.beat, 0)
                self.assertEqual(slide.paths[0].wait, expected)
                self.assertEqual(slide.paths[0].travel_beats, Fraction(1, 4))
                self.assertEqual(report["placed_anchors"], 3)

    def test_fast_return_between_patterns_prefers_another_pad_without_an_accent(self):
        tempo = [(Fraction(0), 120)]
        first = window(0, [(180, 1.875)], [[tap(0)]])
        second = window(1, [(192, 2.0)], [[tap(0)]])
        for accented in (False, True):
            with self.subTest(accented=accented):
                cues = frozenset({Fraction(4)}) if accented else frozenset()
                timed, report = arrange(document(first, second), tempo, 0, 4, repeat_accents=cues)
                previous, following = timed.chart.notes
                self.assertEqual(previous.button == following.button, accented)
                self.assertEqual(report["placed_anchors"], 2)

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

    def test_crossing_tempo_change_uses_landing_clearance_and_head_duration(self):
        source = (
            "&first=0.125\n"
            "&inote_5=(120){4}1-5[4:1]/7h[2:1],(180){4},,,,\nE\n"
        )
        document = read_maidata(source)
        timed = document.parse(document.difficulties[0])
        exported = read_maidata(export_text("Crossing a tempo change", 5, 13.5, timed))
        decoded = exported.parse(exported.difficulties[0])
        self.assertEqual(decoded.chart.tempo, timed.chart.tempo)
        hold = next(note for note in decoded.chart.notes if isinstance(note, Hold))
        slide = next(note for note in decoded.chart.notes if isinstance(note, Slide))
        hold_action, = _moment_actions(hold, decoded)
        _, slide_action = _moment_actions(slide, decoded)
        self.assertAlmostEqual(hold_action.end, 1.125)
        self.assertAlmostEqual(slide_action.start, 0.625)
        self.assertAlmostEqual(slide_action.end, 1.125)
        self.assertAlmostEqual(slide_action.pad_gap, 60 / 180)
        self.assertTrue(has_pad_conflict((slide_action, Action(1.4, 1.5, 4, 4, "tap"))))
        self.assertFalse(has_pad_conflict((slide_action, Action(1.5, 1.6, 4, 4, "tap"))))

    def test_a_pair_cannot_follow_a_slide_without_hand_recovery(self):
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 192}
        plan = document(window(0, [(0, 0), (72, 0.75)], [[slide], [tap(1), tap(6)]]))
        timed, report = arrange(plan, [(Fraction(0), 120)], 0, 3)
        self.assertFalse(any(isinstance(note, Slide) for note in timed.chart.notes))
        self.assertEqual(report["placed_anchors"], 2)

    def test_generated_slide_spans_match_the_shape_and_duration(self):
        base = {"kind": "slide", "ring_offset": 0, "wait_ticks": 192}
        cases = [
            ("-", 1, 96, False), ("^", 1, 192, False),
            ("-", 2, 96, True), ("^", 2, 96, True), ("^", 3, 96, True),
            ("^", 4, 96, False), ("^", 4, 192, False),
            ("-", 4, 96, False), ("-", 4, 192, True),
            ("cw", 4, 96, False), ("ccw", 4, 192, True),
            ("cw", 6, 96, False), ("ccw", 6, 96, True),
        ]
        for shape, offset, ticks, allowed in cases:
            with self.subTest(shape=shape, offset=offset, ticks=ticks):
                note = {**base, "end_ring_offset": offset, "shape": shape, "duration_ticks": ticks}
                plan = document(window(0, [(0, 0)], [[note]]))
                timed, report = arrange(plan, [(Fraction(0), 175)], 0, 3)
                self.assertEqual(isinstance(timed.chart.notes[0], Slide), allowed)
                self.assertEqual(report["placed_anchors"], 1)

    def test_festival_rules_check_each_segment_and_shared_travel_time(self):
        base = {"kind": "slide", "ring_offset": 0, "wait_ticks": 192}
        for first, end, last, allowed in ((None, 4, 192, True), (None, 4, 96, False),
                                         (96, 3, 96, False), (96, 4, 96, True), (96, 6, 192, False)):
            with self.subTest(first=first, end=end, last=last):
                note = {**base, "duration_ticks": (first or 0) + last,
                        "segments": [{"shape": "-", "end_ring_offset": 2, "duration_ticks": first},
                                     {"shape": "^", "end_ring_offset": end, "duration_ticks": last}]}
                timed, _ = arrange(document(window(0, [(0, 0)], [[note]])), [(Fraction(0), 175)], 0, 3)
                self.assertEqual(isinstance(timed.chart.notes[0], Slide), allowed)

    def test_quick_slides_use_8th_normally_and_16th_below_120(self):
        for bpm, duration in ((119, Fraction(1, 4)), (120, Fraction(1, 2)), (185, Fraction(1, 2))):
            self.assertEqual(slide_duration(Fraction(1, 4), bpm), duration)
            note = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 3, "shape": "-",
                    "duration_ticks": 48, "wait_ticks": 192}
            timed, _ = arrange(document(window(0, [(0, 0)], [[note]])), [(Fraction(0), bpm)], 0, 4)
            self.assertEqual(timed.chart.notes[0].paths[0].segments[0].length, duration)
        self.assertEqual(slide_duration(Fraction(3, 4), 185), Fraction(3, 4))

    def test_shortening_does_not_legalize_a_four_pad_quick_slide(self):
        for bpm in (119, 185):
            with self.subTest(bpm=bpm):
                gesture = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                           "duration_ticks": 48, "wait_ticks": 192}
                timed, report = arrange(document(window(0, [(0, 0)], [[gesture]])),
                                        [(Fraction(0), bpm)], 0, 4)
                self.assertIsInstance(timed.chart.notes[0], Tap)
                self.assertEqual(report["placed_anchors"], 1)

    def test_checked_quick_motif_can_reroute_around_its_first_landing_conflict(self):
        from astrodx.where.layout import motif_window_checker

        tempo = [(Fraction(0), 60)]
        wide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                "duration_ticks": 48, "wait_ticks": 192}
        anchors = [(0, 0), (60, 1.25)]
        section = window(0, anchors, [[wide], [tap(3)]])
        option = section["selected"]
        check = motif_window_checker(tempo, 0)

        self.assertTrue(check([option], section["anchors"], 48))
        self.assertTrue(option["quick_route_adapted"])
        self.assertTrue(option["playable_on_its_own"])
        self.assertEqual(option["gestures_by_anchor"][0][0]["end_ring_offset"], 5)
        timed, report = arrange(document(section), tempo, 0, 5)
        self.assertEqual(report["placed_anchors"], 2)
        self.assertIsInstance(timed.chart.notes[0], Slide)

    def test_checked_quick_motif_keeps_normal_tempo_slide_duration_and_follow_up(self):
        from astrodx.where.layout import motif_window_checker

        tempo = [(Fraction(0), 185)]
        wide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 4, "shape": "-",
                "duration_ticks": 48, "wait_ticks": 192}
        follow_up = [tap(3)]
        section = window(0, [(0, 0), (72, 90 / 185)], [[wide], follow_up])
        option = section["selected"]
        check = motif_window_checker(tempo, 0)

        quiet = [{**row, "phrase": "break"} for row in section["anchors"]]
        self.assertFalse(check([option], quiet, 48))
        self.assertEqual(option["gestures_by_anchor"][0], [wide])
        self.assertTrue(check([option], section["anchors"], 48))
        self.assertTrue(option["quick_route_adapted"])
        self.assertEqual(option["gestures_by_anchor"], [[{**wide, "end_ring_offset": 5}], follow_up])

        timed, report = arrange(document(section), tempo, 0, 4)
        slide, tap_note = timed.chart.notes
        self.assertIsInstance(slide, Slide)
        self.assertEqual(slide.paths[0].travel_beats, Fraction(1, 2))
        self.assertEqual((slide.beat, tap_note.beat), (Fraction(0), Fraction(3, 2)))
        self.assertEqual(report["placed_anchors"], 2)

    def test_checked_motif_can_move_both_paired_slide_landings(self):
        from astrodx.where.layout import motif_window_checker

        tempo = [(Fraction(0), 120)]
        slide = {"kind": "slide", "shape": "-", "duration_ticks": 96, "wait_ticks": 192}
        pair = [{**slide, "ring_offset": 0, "end_ring_offset": 2},
                {**slide, "ring_offset": 4, "end_ring_offset": 1}]
        follow_up = [[tap(2)], [tap(1)]]
        section = window(0, [(0, 0), (84, 0.875), (90, 0.9375)], [pair, *follow_up])
        option = section["selected"]
        check = motif_window_checker(tempo, 0)
        quiet = [{**row, "phrase": "break"} for row in section["anchors"]]
        self.assertFalse(check([option], quiet, 48))
        self.assertEqual(option["gestures_by_anchor"][0], pair)

        self.assertTrue(check([option], section["anchors"], 48))
        self.assertTrue(option["paired_route_adapted"])
        pair_repaired, *other_groups = option["gestures_by_anchor"]
        self.assertEqual(other_groups, follow_up)
        for old, repaired in zip(pair, pair_repaired, strict=True):
            self.assertNotEqual(old["end_ring_offset"], repaired["end_ring_offset"])
            self.assertEqual({**repaired, "end_ring_offset": old["end_ring_offset"]}, old)

        timed, report = arrange(document(section), tempo, 0, 2)
        self.assertEqual(report["placed_anchors"], 3)
        self.assertEqual([type(note) for note in timed.chart.notes], [Slide, Slide, Tap, Tap])
        text = export_text("Paired route repair", 5, 13.5, timed)
        exported = read_maidata(text)
        self.assertEqual(exported.parse(exported.difficulties[0]).chart.notes, timed.chart.notes)

    def test_forced_16th_eligibility_requires_three_consecutive_3_16_starts(self):
        group = [{"kind": "slide", "duration_ticks": 96}]
        times = [(Fraction(0), 0), (Fraction(3, 4), 0.23), (Fraction(3, 2), 0.46)]
        self.assertEqual(forced_short_anchors(times, [group] * 3, 192), {beat for beat, _ in times})
        self.assertFalse(forced_short_anchors(times[:2], [group] * 2, 192))
        self.assertFalse(forced_short_anchors([(Fraction(i), 0.3 * i) for i in range(3)], [group] * 3, 192))

    def test_repeated_taps_can_use_an_audible_pulse_without_running_indefinitely(self):
        beats = [Fraction(i, 2) for i in range(8)]
        anchors = [(int(beat * 48), float(beat) / 2) for beat in beats]
        groups = [[tap(0)] for beat in beats]
        for accents, expected_initial in ((frozenset(), 3), (frozenset(beats), 6)):
            with self.subTest(accents=accents):
                timed, report = arrange(document(window(0, anchors, groups)), [(Fraction(0), 120)],
                                        0, 3, repeat_accents=accents)
                buttons = [note.button for note in timed.chart.notes]
                self.assertEqual(buttons[:expected_initial], [buttons[0]] * expected_initial)
                self.assertNotEqual(buttons[expected_initial], buttons[0])
                self.assertEqual([note.beat for note in timed.chart.notes], beats)
                self.assertEqual(report["adjustments"], [{"bar": 0, "reason": "varied_repeated_taps"}])

    def test_one_intervening_tap_does_not_hide_an_unsupported_run(self):
        lanes = [6, 6, 6, 1, 6, 6, 1, 6]
        anchors = [(i * 24, i / 4) for i in range(len(lanes))]
        timed, report = arrange(document(window(0, anchors, [[tap(lane)] for lane in lanes])),
                                [(Fraction(0), 120)], 0, 3)
        buttons = [note.button for note in timed.chart.notes]
        self.assertEqual(buttons[:3], [buttons[0]] * 3)
        self.assertNotEqual(buttons[4], buttons[0])
        self.assertEqual(report["placed_anchors"], len(lanes))

    def test_holds_and_chords_do_not_hide_a_same_pad_run(self):
        hold = {"kind": "hold", "ring_offset": 2, "duration_ticks": 24}
        groups = [[tap(6)], [tap(6)], [hold], [tap(6)], [tap(6), hold], [tap(6)], [tap(6)], [tap(6)]]
        anchors = [(i * 24, i / 4) for i in range(len(groups))]
        timed, report = arrange(document(window(0, anchors, groups)), [(Fraction(0), 120)], 0, 3)
        run = longest = 0
        last = None
        for beat in sorted({note.beat for note in timed.chart.notes}):
            taps = [note.button for note in timed.chart.notes if note.beat == beat and isinstance(note, Tap)]
            if len(taps) != 1:
                continue
            run = run + 1 if taps[0] == last else 1
            last = taps[0]
            longest = max(longest, run)
        self.assertLess(longest, 4)
        self.assertEqual(report["placed_anchors"], len(groups))

    def test_strong_spaced_hits_become_chords_up_to_the_authored_share(self):
        anchors = [(i * 48, i / 2) for i in range(8)]
        groups = [[tap(i % 2 * 2)] for i in range(8)]
        plain, _ = arrange(document(window(0, anchors[:4], groups[:4]), window(1, anchors[4:], groups[4:])),
                           [(Fraction(0), 120)], 0, 5)
        strength = lambda seconds: 2.0 if seconds in (0.5, 2.5) else 1.0
        timed, report = arrange(document(window(0, anchors[:4], groups[:4]), window(1, anchors[4:], groups[4:])),
                                [(Fraction(0), 120)], 0, 5, spaced_chord_strength=strength, spaced_chord_rate=0.25)
        beats = [note.beat for note in timed.chart.notes]
        chords = sorted({beat for beat in beats if beats.count(beat) > 1})
        self.assertEqual(len(plain.chart.notes), 8)
        self.assertEqual(chords, [Fraction(1), Fraction(5)])
        self.assertEqual(sorted(set(beats)), [note.beat for note in plain.chart.notes])
        self.assertEqual(report["placed_anchors"], 8)

    def test_sparse_songs_launch_slides_from_supported_spaced_taps(self):
        timed = read_maidata("&inote_5=(120){4}1,3,5,7,1,3,5,7,\nE\n")
        chart = timed.parse(timed.difficulties[0])
        timing = _LayoutTiming(chart.chart, 0, {})
        layout = Layout(notes=tuple(chart.chart.notes))
        support = lambda beat, seconds, wait, travel: 1.0 if beat in (0, 4) else 0.5
        # Eight hits over 3.5 s: a share of 0.5 * 3.5 / 8 asks for two slides.
        result = _finish_spaced_slides(layout, timing, set(), support, 0.5, 6.0)
        slides = [note for note in result.notes if isinstance(note, Slide)]
        self.assertEqual(sorted(note.beat for note in slides), [Fraction(0), Fraction(4)])
        self.assertEqual(sorted({note.beat for note in result.notes}), [Fraction(i) for i in range(8)])
        self.assertTrue(all(reason == "spaced_slide" for _, reason in result.adjustments))

    def test_paced_charts_get_slides_that_travel_a_beat_or_more(self):
        timed = read_maidata("&inote_5=(120){4}1,3,5,7,1,,,,1,3,5,7,1,,,,\nE\n")
        chart = timed.parse(timed.difficulties[0])
        timing = _LayoutTiming(chart.chart, 0, {})
        layout = Layout(notes=tuple(chart.chart.notes))
        result = _finish_spaced_slides(layout, timing, set(), lambda *_: 0.5, 0.5, 30.0, long_share=0.5, failed=set())
        long = [note for note in result.notes if isinstance(note, Slide) and note.paths[0].travel_beats >= 1]
        self.assertTrue(long)
        self.assertTrue({note.beat for note in long} <= {Fraction(n) for n in (3, 4, 11, 12)})   # into the pauses

    def test_a_short_straight_slide_brushes_the_button_it_passes(self):
        def brushes(text):
            timed = read_maidata(f"&inote_5=(120){{16}}{text}\nE\n")
            chart = timed.parse(timed.difficulties[0]).chart
            return _brushes(chart.notes, _LayoutTiming(chart, 0, {}))
        self.assertEqual(brushes("1-3[8:1],,,,,2,"), 1)       # the star passes 2 a quarter beat after it leaves
        self.assertEqual(brushes("1-3[8:1],,,,,6,"), 0)
        self.assertEqual(brushes("1-4[8:1],,,,,2,"), 0)       # a longer one runs further in
        self.assertEqual(brushes("1>4[8:1],,,,,2,"), 1)

    def test_sustained_chords_become_hold_chords_up_to_the_authored_share(self):
        timed = read_maidata("&inote_5=(120){4}1/5,3,1/5,3,1/5,3,1/5,3," + chr(10) + "E" + chr(10))
        chart = timed.parse(timed.difficulties[0])
        timing = _LayoutTiming(chart.chart, 0, {})
        layout = Layout(notes=tuple(chart.chart.notes))
        support = lambda beat, seconds, length: 1.0 if beat == 4 else 0.2
        # Eight hit times at a share of 0.125 ask for one hold chord, the best supported.
        result = _finish_chord_holds(layout, timing, set(), support, 0.125, frozenset())
        holds = [note for note in result.notes if isinstance(note, Hold)]
        self.assertTrue(holds)
        self.assertEqual({note.beat for note in holds}, {Fraction(4)})
        self.assertEqual(sorted({note.beat for note in result.notes}), [Fraction(i) for i in range(8)])

    def test_landing_slides_keep_same_pad_runs_within_the_limit(self):
        from astrodx.chart.ir import ChartData
        from astrodx.where.repeats import tap_history
        raw = [(Fraction(0), 2), (Fraction(0), 7), (Fraction(1, 4), 1), (Fraction(1, 3), 2),
               (Fraction(1, 2), 8), (Fraction(3, 4), 1), (Fraction(1), 1), (Fraction(3, 2), 1), (Fraction(2), 2)]
        chart = ChartData([(Fraction(0), 120)], [Tap(beat, button) for beat, button in raw])
        timing = _LayoutTiming(chart, 0, {})
        layout = Layout(notes=tuple(chart.notes))
        accents = frozenset({Fraction(1, 2)})
        self.assertIsNotNone(_fit_repeats(tap_history(()), layout.notes, accents))
        # A slide head on pad 8 would no longer separate the run on pad 1.
        landing = lambda beat, seconds, wait, travel: 2.0 if beat == Fraction(1, 2) else 0.0
        result = _accented_slide_releases(layout, timing, set(), 30.0, landing, landing, accents)
        self.assertIsNotNone(_fit_repeats(tap_history(()), result.notes, accents))
        self.assertFalse(any(isinstance(note, Slide) for note in result.notes))

    def test_slide_pairs_must_not_cross(self):
        self.assertTrue(_paths_cross((2, 4), (3, 1)))
        self.assertTrue(_paths_cross((1, 4), (4, 6)))
        self.assertFalse(_paths_cross((1, 4), (8, 5)))
        self.assertFalse(_paths_cross((3, 5), (2, 8)))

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
        slide = {"kind": "slide", "ring_offset": 0, "end_ring_offset": 2, "shape": "-",
                 "duration_ticks": 96, "wait_ticks": 336}
        second = {**slide, "ring_offset": 4, "end_ring_offset": 6, "wait_ticks": 204}
        third = {**slide, "ring_offset": 1, "end_ring_offset": 3, "wait_ticks": 156}
        plan = document(window(0, [(0, 0), (36, 0.3), (72, 0.6)],
                               [[slide], [second], [third]]))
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

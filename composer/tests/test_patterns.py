import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from astrodx.chart.ir import GRID, ChartData, Hold, Path as SlidePath, Segment, Slide, Tap, Touch
from astrodx.patterns.library import mine
from astrodx.patterns.motifs import BAR_TICKS, Gesture, extract_motifs
from astrodx.patterns.retrieve import fits_window, retrieve
from astrodx.patterns.starter import StarterPatterns
from astrodx.where.layout import motif_window_checker


def chart(*notes):
    return ChartData([(Fraction(0), 120)], list(notes)).canonical()


def slide(button, target, shape):
    return Slide(Fraction(1), button, (SlidePath((Segment(shape, target, length=Fraction(1)),)),))


def timing_plan(title):
    return {
        "schema_version": 1, "source": title, "level": 13.5, "ticks_per_beat": 48,
        "bar_budgets": [{"bar": 0, "moments": 2}, {"bar": 1, "moments": 0}],
        "moments": [{"beat_tick": 0, "seconds": 0.0}, {"beat_tick": 48, "seconds": 0.5}],
    }


class MotifTests(unittest.TestCase):
    def test_mirror_and_rotate_preserve_relative_slide_motif(self):
        _, first = next(extract_motifs(chart(Tap(Fraction(0), 1), slide(2, 5, "cw"))))
        _, rotated = next(extract_motifs(chart(Tap(Fraction(0), 3), slide(4, 7, "cw"))))
        _, mirrored = next(extract_motifs(chart(Tap(Fraction(0), 1), slide(8, 5, "ccw"))))
        self.assertEqual(first, rotated)
        self.assertEqual(first, mirrored)
        self.assertEqual(first.family, "slide")

    def test_center_and_between_button_touches_survive_rotation_and_reflection(self):
        def motif(edge, inner):
            _, item = next(extract_motifs(chart(Touch(Fraction(0), "C", fw=True),
                                               Touch(Fraction(1), edge), Touch(Fraction(2), inner))))
            return item
        original = motif("E1", "B2")
        self.assertEqual(original, motif("E3", "B4"))
        self.assertEqual(original, motif("E2", "B8"))
        self.assertEqual(original.record()[0], [
            {"kind": "touch", "ring_offset": 0, "sensor_group": "C", "flags": "f"}
        ])

    def test_grand_v_records_the_turn_under_rotation_and_reflection(self):
        def motifs(source, turn, end):
            path = SlidePath((Segment("V", end, mid=turn, length=Fraction(1)),))
            return list(extract_motifs(chart(Slide(Fraction(0), source, (path,)))))
        original = motifs(1, 3, 6)
        self.assertEqual(original, motifs(3, 5, 8))
        self.assertEqual(original, motifs(1, 7, 4))
        self.assertIn("mid_ring_offset", original[0][1].record()[0][0])
        self.assertFalse(motifs(1, 2, 6))
        self.assertFalse(motifs(1, 3, 4))

    def test_oversized_hold_is_skipped(self):
        self.assertEqual(list(extract_motifs(chart(Hold(Fraction(3), 1, Fraction(2))))), [])

    def test_two_bar_window_can_carry_a_hold_across_the_middle(self):
        motifs = list(extract_motifs(chart(Hold(Fraction(3), 1, Fraction(2)), Tap(Fraction(6), 2))))
        self.assertEqual([(bar, motif.span_bars) for bar, motif in motifs], [(0, 2), (1, 1)])
        self.assertEqual(motifs[0][1].family, "hold")

    def test_adaptation_keeps_durations_and_stationary_holds_valid(self):
        hold = Gesture("hold", 0, duration=192).record()
        tap = Gesture("tap", 0).record()
        self.assertTrue(fits_window([[hold], [tap]], [0, 193], 1))
        self.assertTrue(fits_window([[hold], [Gesture("tap", 1).record()]], [0, 192], 1))
        self.assertFalse(fits_window([[hold], [tap]], [0, 192], 1))
        self.assertFalse(fits_window([[hold], [hold]], [0, 192], 1))
        self.assertFalse(fits_window([[hold], [tap]], [0, 191], 1))
        self.assertFalse(fits_window([[hold]], [BAR_TICKS - 191], 1))


class StarterPatternTests(unittest.TestCase):
    def test_mixed_inner_touch_keeps_the_original_slide_and_hit_times(self):
        ticks = tuple(GRID * index // 2 for index in range(8))
        options = {motif["motif_id"]: motif["gestures_by_anchor"]
                   for motif in StarterPatterns(14).find(1, ticks, 16)}
        variations = {name: groups for name, groups in options.items() if name.startswith("starter/mixed-touch-")}
        self.assertTrue(variations)
        for name, variation in variations.items():
            original = options[name.replace("mixed-touch", "mixed")]
            changed = [i for i, groups in enumerate(zip(original, variation, strict=True)) if groups[0] != groups[1]]
            self.assertEqual(len(changed), 1)
            index = changed[0]
            self.assertEqual(original[index][0]["kind"], "tap")
            self.assertEqual(variation[index], [
                {"kind": "touch", "sensor_group": "B", "ring_offset": original[index][0]["ring_offset"]}
            ])
            for left, group in zip(ticks, original, strict=True):
                if group[0]["kind"] == "slide":
                    self.assertFalse(left + 3 * GRID // 4 <= ticks[index] <= left + 7 * GRID // 4)

    def test_mixed_inner_touch_needs_space_and_stays_out_of_easier_levels(self):
        roomy = tuple(GRID * index // 2 for index in range(8))
        close = tuple(GRID * index // 4 for index in range(16))
        for level, ticks in ((11, roomy), (14, close)):
            with self.subTest(level=level, ticks=ticks):
                self.assertFalse(any("mixed-touch" in motif["motif_id"]
                                     for motif in StarterPatterns(level).find(1, ticks, 16)))


class LibraryTests(unittest.TestCase):
    def test_mines_without_audio_excludes_target_and_preserves_rest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, body in (("Example", "1,3,,,"),
                               ("Example [DX]", "1,4,,,"),
                               ("Another Song", "1/3,4,,,"),
                               ("[宴] Ignore Me", "1,4,,,")):
                folder = root / name
                folder.mkdir()
                (folder / "maidata.txt").write_text(
                    f"&title={name}\n&lv_5=13+\n&inote_5=\n(120){{4}}{body}\nE\n",
                    encoding="utf-8",
                )
            library = root / "patterns.db"
            stats = mine(root, library, 13.5)
            self.assertEqual(stats["counts"]["maidata_files"], 3)
            self.assertEqual(stats["counts"]["source_songs"], 2)
            plan = timing_plan("Example")
            data = retrieve(library, plan)
            hit, rest = data["windows"]
            self.assertEqual(hit["anchors"], plan["moments"])
            self.assertEqual(hit["alternatives"][0]["example_source"]["title"], "Another Song")
            self.assertEqual(hit["alternatives"][0]["family"], "pair")
            self.assertEqual(rest["status"], "rest")
            self.assertEqual(rest["anchors"], [])
            self.assertEqual(retrieve(library, plan, ["Another Song"])["windows"][0]["status"], "timing_only")

    def test_failed_two_bar_match_still_searches_with_only_the_first_bar_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "maidata.txt").write_text(
                "&title=Reference\n&lv_5=13+\n&inote_5=(120){4}1h[4:1],4,,,\nE\n",
                encoding="utf-8",
            )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            plan["bar_budgets"][1]["moments"] = 1
            plan["moments"].append({"beat_tick": 192, "seconds": 2.0})

            first, second = retrieve(library, plan)["windows"]

            self.assertEqual(first["anchors"], plan["moments"][:2])
            self.assertEqual(first["alternatives"][0]["family"], "hold")
            self.assertEqual(second["anchors"], plan["moments"][2:])
            self.assertEqual(second["status"], "timing_only")

    def test_two_bar_clash_exposes_a_playable_single_bar_sustain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "maidata.txt").write_text(
                "&title=Reference\n&lv_5=13+\n&inote_5=(120){4}1h[4:1],4,,,1-4[4:1],,4,,\nE\n",
                encoding="utf-8",
            )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            plan["bar_budgets"][1]["moments"] = 2
            plan["moments"] += [{"beat_tick": 192, "seconds": 2.0}, {"beat_tick": 288, "seconds": 3.0}]
            original = retrieve(library, plan)
            self.assertEqual(original["windows"][0]["span_bars"], 2)
            tempo = [(Fraction(0), 120)]
            assess = motif_window_checker(tempo, 0)

            long_window = original["windows"][0]
            self.assertFalse(assess(long_window["alternatives"], long_window["anchors"], 48))
            changed = retrieve(library, plan, tempo=tempo, check_window=assess)
            first, second = changed["windows"]
            self.assertEqual(first["span_bars"], 1)
            self.assertEqual(first["alternatives"][0]["family"], "hold")
            self.assertTrue(first["alternatives"][0]["playable_on_its_own"])
            self.assertEqual(first["anchors"] + second["anchors"], plan["moments"])

    def test_adjacent_slide_motifs_add_a_playable_option_without_losing_the_long_motif(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for title, body in (
                ("Two-bar hold", "1h[4:5],,,,3,,,,"),
                ("One-bar slide", "1-3[8:1],,,,"),
            ):
                folder = root / title
                folder.mkdir()
                (folder / "maidata.txt").write_text(
                    f"&title={title}\n&lv_5=13+\n&inote_5=(120){{4}}{body}\nE\n",
                    encoding="utf-8",
                )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            plan["bar_budgets"][0]["moments"] = 1
            plan["bar_budgets"][1]["moments"] = 1
            plan["moments"] = [{"beat_tick": 0, "seconds": 0.0}, {"beat_tick": 192, "seconds": 2.0}]
            tempo = [(Fraction(0), 120)]
            check_window = motif_window_checker(tempo, 0)
            window, = retrieve(library, plan, tempo=tempo, check_window=check_window)["windows"]
            self.assertEqual(window["span_bars"], 2)
            self.assertEqual(window["anchors"], plan["moments"])
            self.assertEqual(window["alternatives"][0]["family"], "hold")
            joined, = [motif for motif in window["alternatives"] if motif.get("joined_from")]
            self.assertTrue(joined["playable_on_its_own"])
            self.assertEqual(joined["source_pattern_ticks"], [0, BAR_TICKS])
            self.assertEqual([group[0]["kind"] for group in joined["gestures_by_anchor"]], ["slide", "slide"])

            plan["moments"][1]["phrase"] = "break"
            data = retrieve(library, plan, tempo=tempo, check_window=check_window)
            self.assertFalse(any(motif.get("joined_from") for row in data["windows"] for motif in row["alternatives"]))

    def test_playable_two_bar_touch_passage_keeps_its_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for title, body in (
                ("Short hold", "1h[4:1],4,,,"),
                ("Touch passage", "E1/E5,E3/E7,,,E1/E5,E3/E7,,,"),
            ):
                folder = root / title
                folder.mkdir()
                (folder / "maidata.txt").write_text(
                    f"&title={title}\n&lv_5=13+\n&inote_5=(120){{4}}{body}\nE\n", encoding="utf-8",
                )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            plan["bar_budgets"][1]["moments"] = 2
            plan["moments"] += [{"beat_tick": 192, "seconds": 2.0}, {"beat_tick": 240, "seconds": 2.5}]
            tempo = [(Fraction(0), 120)]
            window, = retrieve(library, plan, tempo=tempo, check_window=motif_window_checker(tempo, 0))["windows"]
            self.assertEqual(window["span_bars"], 2)
            self.assertTrue(window["alternatives"][0]["playable_on_its_own"])

    def test_festival_motifs_require_opt_in_and_keep_a_starter_alternative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "Reference"
            folder.mkdir()
            (folder / "maidata.txt").write_text(
                "&title=Reference\n&lv_5=13+\n&inote_5=\n(120){4}1,3,,,1-4-7[4:1],3,,,\nE\n",
                encoding="utf-8",
            )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Test song")
            ordinary = retrieve(library, plan)["windows"][0]["alternatives"]
            enabled = retrieve(library, plan, festival=True)["windows"][0]["alternatives"]
            self.assertEqual([option["family"] for option in ordinary], ["tap"])
            self.assertEqual([option["family"] for option in enabled], ["tap", "festival-slide"])
            legs = enabled[1]["gestures_by_anchor"][0][0]["segments"]
            self.assertEqual([leg["duration_ticks"] for leg in legs], [None, 192])

    def test_large_shortlists_keep_a_compatible_slide_behind_better_rhythm_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures = [(f"Tap {button}", f"{{4}}1,{button},,,") for button in range(1, 6)]
            fixtures.append(("Slide reference", "{16}1-4[4:1],,,,,3,,,,"))
            for name, body in fixtures:
                folder = root / name
                folder.mkdir()
                (folder / "maidata.txt").write_text(
                    f"&title={name}\n&lv_5=13+\n&inote_5=(120){body}\nE\n", encoding="utf-8")
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            small = retrieve(library, plan, top=3)["windows"][0]["alternatives"]
            large = retrieve(library, plan, top=4)["windows"][0]["alternatives"]
            self.assertEqual([item["family"] for item in small], ["tap"] * 3)
            self.assertEqual([item["family"] for item in large], ["tap"] * 3 + ["slide"])
            self.assertEqual(large[0], small[0])

    def test_shortlist_keeps_a_rhythm_compatible_turning_slide(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plain = ["1,2", "1,3", "1,4", "1,5", "1/3,4", "1/4,2", "1,2/3", "1,2/4", "1/5,2/4"]
            bodies = ["{4}" + body + ",,," for body in plain]
            bodies.append("{16}1V36[4:1],,,,,3,,,,")
            for i, body in enumerate(bodies):
                folder = root / str(i)
                folder.mkdir()
                (folder / "maidata.txt").write_text(
                    f"&title=Reference {i}\n&lv_5=13+\n&inote_5=(120){body}\nE\n", encoding="utf-8",
                )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            choices = retrieve(library, timing_plan("Unseen song"), top=8)["windows"][0]["alternatives"]
            self.assertEqual(len(choices), 8)
            self.assertEqual(choices[-1]["family"], "turn-slide")
            self.assertIn("mid_ring_offset", choices[-1]["gestures_by_anchor"][0][0])

    def test_usable_short_motif_stays_on_one_side_of_a_phrase_or_tempo_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "maidata.txt").write_text(
                "&title=Reference\n&lv_5=13+\n&inote_5=(120){4}1-4[8:1],,,5,2h[8:1],,,6,1-4[8:1],,,5,2h[8:1],,,6,\nE\n",
                encoding="utf-8",
            )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            plan["moments"] = [
                {"beat_tick": beat * 48, "seconds": beat / 2, "phrase": "active"}
                for beat in (0, 3, 4, 7, 8, 11, 12, 15)
            ]
            plan["bar_budgets"] = [{"bar": bar, "moments": 2} for bar in range(4)]
            for break_at_boundary, tempos, expected in (
                (False, [(0, 120)], [2, 2]),
                (False, [(0, 120), (4, 120)], [2, 2]),
                (False, [(0, 120), (4, 150)], [1, 1, 2]),
                (True, [(0, 120)], [1, 1, 2]),
            ):
                with self.subTest(quiet=break_at_boundary, tempos=tempos):
                    for anchor in plan["moments"][2:4]:
                        anchor["phrase"] = "break" if break_at_boundary else "active"
                    windows = retrieve(library, plan, tempo=tempos)["windows"]
                    self.assertEqual([window["span_bars"] for window in windows], expected)
                    self.assertEqual([anchor for window in windows for anchor in window["anchors"]], plan["moments"])

    def test_slow_bar_can_borrow_two_donor_bars_without_moving_anchors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "maidata.txt").write_text(
                "&title=Reference\n&lv_5=13+\n&inote_5=(120){2}1-4[4:1],5,3h[4:1],6,\nE\n",
                encoding="utf-8",
            )
            library = root / "patterns.db"
            mine(root, library, 13.5)
            plan = timing_plan("Unseen song")
            plan["moments"] = [{"beat_tick": i * 48, "seconds": float(i)} for i in range(4)]
            plan["bar_budgets"][0]["moments"] = 4
            slow = retrieve(library, plan, tempo=[(0, 60)])["windows"][0]
            self.assertEqual(slow["anchors"], plan["moments"])
            self.assertEqual(slow["span_bars"], 1)
            motif, = slow["alternatives"]
            self.assertEqual(motif["source_bars_per_target_bar"], 2)
            groups = motif["gestures_by_anchor"]
            self.assertEqual(groups[0][0]["wait_ticks"], 96)
            self.assertEqual(groups[0][0]["duration_ticks"], 96)
            self.assertEqual(groups[2][0]["duration_ticks"], 96)
            changes = retrieve(library, plan, tempo=[(0, 60), (3, 120)])["windows"][0]
            self.assertEqual(changes["status"], "timing_only")

    def test_failed_build_leaves_existing_library_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            library = root / "patterns.db"
            library.write_bytes(b"existing file")
            with self.assertRaises(ValueError):
                mine(root, library, 13.5)
            self.assertEqual(library.read_bytes(), b"existing file")

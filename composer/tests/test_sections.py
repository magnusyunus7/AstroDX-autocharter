import unittest
from pathlib import Path

import numpy as np

from astrodx.compose import sections


def song():
    """64 bars: intro, low, build, drop (with a fake quiet), break, build, drop, outro.

    Each part has its own sound (MERT-like vector); measures are dB per bar of
    [volume, bass, mids, highs, flux]."""
    rng = np.random.default_rng(0)
    parts = [  # (first bar, last bar + 1, volume dB, bass dB, sound)
        (0, 8, 48, 44, 0), (8, 16, 41, 20, 1), (16, 24, 50, 49, 2), (24, 40, 50, 49, 3),
        (40, 48, 36, 15, 4), (48, 56, 50, 49, 5), (56, 64, 50, 49, 6),
    ]
    sounds = rng.normal(size=(7, 32))
    bars = np.zeros((64, 32))
    measures = np.zeros((64, 5))
    for first, end, volume, bass, sound in parts:
        for bar in range(first, end):
            bars[bar] = sounds[sound] + rng.normal(scale=0.2, size=32)
            measures[bar] = [volume, bass, 43, 37, 0.6]
    measures[30:32, :2] = [45, 33]          # the bass drops out for two bars before a phrase line
    return bars, measures, np.full(64, 6.0)


class SectionTests(unittest.TestCase):
    def test_phrase_lines_follow_changes_of_sound(self):
        bars, measures, _ = song()
        self.assertEqual(sections.phrase_lines(bars, measures)[:4], [0, 4, 8, 12])

    def test_sections_of_a_song(self):
        bars, measures, targets = song()
        found, quiet = sections.find_sections(bars, measures, targets)
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in found], [
            (0, 8, "intro"), (8, 16, "low"), (16, 24, "build"), (24, 40, "peak"),
            (40, 48, "break"), (48, 56, "build"), (56, 60, "high"), (60, 64, "outro")])  # the closing part winds down
        self.assertEqual(list(np.flatnonzero(quiet)), [30, 31])

    def test_a_drop_the_model_expects_light_is_high(self):
        bars, measures, targets = song()
        targets[24:40] = 3.0
        found, _ = sections.find_sections(bars, measures, targets)
        self.assertEqual(next(s["name"] for s in found if s["start_bar"] == 24), "high")


if __name__ == "__main__":
    unittest.main()


class SectionPacingTests(unittest.TestCase):
    def test_sections_become_density_windows_and_build_ramps(self):
        stored = {"bar_starts": [0.25 + 2.0 * n for n in range(8)],
                  "sections": [{"start_bar": 0, "name": "intro"}, {"start_bar": 2, "name": "build"},
                               {"start_bar": 4, "name": "peak"}, {"start_bar": 7, "name": "outro"}]}
        windows, ramps = sections.section_pacing(stored)
        # Edges sit 2 ms early, so a bar time rounded up cannot leave a downbeat in the section before.
        self.assertEqual(windows[0], (0.248, 4.248, sections.SECTION_DENSITY["intro"]))
        self.assertEqual(windows[1], (8.248, 14.248, sections.SECTION_DENSITY["peak"]))
        self.assertEqual(windows[2][:2], (14.248, 616.248))        # the outro runs to the end of the song
        self.assertEqual(ramps, [(4.248, 8.248, *sections.BUILD_DENSITY)])

    @staticmethod
    def labels(*parts):
        """Two-second bars with the named sections, [(name, bars)]."""
        marks, bar = [], 0
        for name, bars in parts:
            marks.append({"start_bar": bar, "name": name})
            bar += bars
        return {"bar_starts": [2.0 * n for n in range(bar)], "sections": marks}

    def test_long_busy_passages_get_light_beats_where_the_music_is_calm(self):
        stored = self.labels(("intro", 4), ("high", 32), ("outro", 4))
        calm = lambda start, end: 0.0 if 30 < end < 33 or 54 < end < 57 else 1.0
        found = sections.section_breathers(stored, 14, calm)
        self.assertEqual([round(end) for _, end, _ in found], [32, 56])
        for start, end, scale in found:
            self.assertGreaterEqual(end - start, 1.9)
            self.assertEqual(scale, sections.BREATHER_SHARE)
        lit = [8.0, *(end for _, end, _ in found), 72.0]
        self.assertLessEqual(max(b - a for a, b in zip(lit, lit[1:])), 34)
        self.assertGreater(len(sections.section_breathers(stored, 13.5, lambda start, end: 1.0)), len(found))

    def test_light_beats_keep_out_of_calm_parts_and_off_the_way_up(self):
        none = lambda start, end: 1.0
        self.assertEqual(sections.section_breathers(
            self.labels(("intro", 30), ("high", 8), ("break", 30), ("outro", 20)), 14, none), [])
        # The line between mid and peak would be the calmest, but the bars before a peak stay heavy.
        found = sections.section_breathers(self.labels(("mid", 12), ("peak", 12)), 14,
                                           lambda start, end: 0.0 if 23 < end < 25 else 1.0)
        self.assertTrue(found)
        self.assertNotIn(24, [round(end) for _, end, _ in found])

    def test_only_a_build_too_long_to_play_through_gets_light_beats(self):
        stored = self.labels(("build", 20), ("peak", 12))
        first = sections.section_breathers(stored, 14, lambda start, end: 1.0)[0]
        self.assertLess(first[1], 40)
        short = sections.section_breathers(self.labels(("high", 12), ("build", 6), ("peak", 12)), 14,
                                           lambda start, end: 1.0)
        self.assertFalse([end for _, end, _ in short if 24 < end < 37])

    def test_slow_songs_keep_getting_light_beats_through_long_builds(self):
        stored = self.labels(("high", 15), ("peak", 15), ("build", 30), ("peak", 15))
        stored["bar_starts"] = [4.0 * n for n in range(75)]                     # 60 BPM
        found = sections.section_breathers(stored, 13.5, lambda start, end: 1.0)
        edges = [0.0, *(end for _, end, _ in found), 300.0]
        self.assertLessEqual(max(b - a for a, b in zip(edges, edges[1:])), 40)

    def test_a_climax_eases_off_but_never_empties(self):
        found = sections.section_breathers(self.labels(("peak", 40)), 14, lambda start, end: 1.0)
        self.assertTrue(found)
        for _, _, scale in found:
            self.assertGreaterEqual(scale, 0.5 * sections.SECTION_DENSITY["peak"] - 1e-9)

    def test_bars_are_charted_as_they_sound(self):
        stored = self.labels(("intro", 4), ("build", 8), ("peak", 8), ("break", 4))
        quiet = lambda start: start < 7 or 15 < start < 23                  # the build falls silent before the drop
        sound = lambda start, end: 0.2 if quiet(start) else 1.0
        scales = [scale for _, _, scale in sections.section_shape(stored, 14, sound, sound)][:24]
        self.assertLess(max(scales[8:12]), 0.5 * sections.BUILD_DENSITY[0])                        # silent bars
        self.assertGreater(min(scales[4:8]), 2 * max(scales[8:12]))
        self.assertEqual(len(set(scales[12:20])), 1)                        # the peak holds
        self.assertEqual(scales[12], sections.SECTION_DENSITY["peak"])
        self.assertGreater(min(scales[20:24]), sections.SECTION_DENSITY["break"])   # a loud break is no gap
        self.assertEqual(sections.section_shape(self.labels(("peak", 1)), 14, sound, sound), [])
        faint = sections.section_shape(self.labels(("peak", 32)), 14, sound, lambda start, end: 0.0 if start > 20 else 1.0)
        for start, end, scale in faint[32:]:                                # light beats never add hits to a quiet bar
            self.assertLessEqual(scale, min(s for a, b, s in faint[:32] if a < end and start < b))

    def test_odd_labels_leave_the_rest_of_the_song_alone(self):
        loud = lambda start, end: 1.0
        late = {"bar_starts": [2.0 * n for n in range(24)], "sections": [{"start_bar": 8, "name": "high"}]}
        self.assertGreater(min(start for start, _, _ in sections.section_shape(late, 14, loud, loud)), 15)
        beyond = self.labels(("peak", 24))
        beyond["sections"].append({"start_bar": 60, "name": "break"})
        self.assertEqual(len(sections.section_shape(beyond, 14, loud, loud)[:24]), 24)

    def test_softer_bars_of_a_mid_section_are_still_charted_like_it(self):
        from astrodx.when.density import section_phrase
        self.assertEqual(section_phrase(0.85 * sections.SECTION_DENSITY["mid"]), "active")

    def test_the_first_beat_is_found_where_the_music_attacks(self):
        from unittest import mock
        rate, bpm, first = 22050, 180, 0.0742
        samples = np.zeros(rate * 40, np.float32)
        click = np.random.default_rng(0).normal(0, 1, 1200) * np.exp(-np.arange(1200) / 250)
        for beat in range(115):
            start = round((first + beat * 60 / bpm) * rate)
            samples[start:start + 1200] += (0.9 if beat % 4 == 0 else 0.5) * click
        with mock.patch("astrodx.dataset.alignment.decode_audio", return_value=samples):
            _, found = sections.estimate_timing(Path("song.mp3"), bpm=bpm)
        beat = 60 / bpm
        self.assertLess(abs((found - first + beat / 2) % beat - beat / 2), 0.015)

    def test_the_models_choose_the_bar_and_the_attacks_the_moment(self):
        fits = lambda heard, attacks: sections.bar_start_on_attacks(heard, attacks, 200)     # a bar is 1.2 s
        self.assertAlmostEqual(fits(0.064, 0.044), 0.044)
        self.assertAlmostEqual(fits(0.664, 0.044), 0.644)
        self.assertAlmostEqual(fits(1.19, 0.01), 0.01)                      # just before the next bar
        self.assertEqual(fits(None, 0.044), 0.044)

    def test_bars_before_the_first_label_have_phrases_too(self):
        lines, marks = sections.section_phrase_grid(
            {"bar_starts": [2.0 * n for n in range(24)], "sections": [{"start_bar": 14, "name": "high"}]})
        self.assertEqual(sorted(lines), [0, 2, 6, 10, 14, 18, 22, 24])
        self.assertEqual(marks, {14})

    def test_one_bar_gets_no_light_beats(self):
        self.assertEqual(sections.section_breathers(self.labels(("peak", 1)), 14, lambda start, end: 1.0), [])

    def test_mid_sections_are_charted_like_busy_ones(self):
        from astrodx.when.density import density_phrase, section_phrase
        self.assertEqual(density_phrase(sections.SECTION_DENSITY["mid"]), "pre-drop")
        phrases = {name: section_phrase(scale) for name, scale in sections.SECTION_DENSITY.items()}
        self.assertEqual(phrases, {"intro": "pre-drop", "break": "break", "low": "pre-drop", "mid": "active",
                                   "high": "active", "peak": "active", "outro": "pre-drop"})


class CorrectionTests(unittest.TestCase):
    def test_labels_teach_how_to_rename_parts(self):
        from astrodx.compose import section_labels

        def song(seed):
            rng = np.random.default_rng(seed)
            parts = [{"start_bar": 0, "end_bar": 8, "name": "mid"}, {"start_bar": 8, "end_bar": 16, "name": "peak"},
                     {"start_bar": 16, "end_bar": 24, "name": "peak"}]
            chances = np.concatenate([rng.uniform(0, 0.1, 8), rng.uniform(0.8, 1, 8), rng.uniform(0.3, 0.45, 8)])
            labels = np.array(["mid"] * 8 + ["peak"] * 8 + ["high"] * 8, dtype=object)
            return parts, chances, labels
        learned = section_labels.fit([song(1), song(2), song(3)])
        parts, chances, labels = song(4)
        renamed = learned.sections(parts, chances)
        self.assertEqual([(s["name"], s["tier"]) for s in renamed], [("mid", "mid"), ("peak", "peak"), ("high", "high")])
        self.assertEqual(section_labels.agreement(renamed, labels), 1.0)


class StructuredSectionTests(unittest.TestCase):
    def test_bar_before_the_audio_reads_the_first_frames(self):
        from astrodx.compose.structure import structure_bars
        frames = 500
        found = {"harmonix_label": np.full((10, frames), 0.1, np.float32), "harmonix_segment": np.zeros(frames, np.float32),
                 "raveform_label": np.full((11, frames), 0.1, np.float32), "raveform_segment": np.zeros(frames, np.float32)}
        rows = structure_bars(found, [(-0.8, 0.6), (0.6, 2.0), (4.5, 6.0)])
        self.assertTrue(np.isfinite(rows).all())
        self.assertAlmostEqual(float(rows[0, 0]), 0.1, places=5)

    def test_model_probabilities_name_sections(self):
        from astrodx.compose.sections import find_sections_structured
        from astrodx.compose.structure import column
        count = 48
        rows = np.zeros((count, 22), dtype=np.float32)
        measures = np.zeros((count, 5))
        measures[:, 0], measures[:, 1] = -10.0, -12.0

        def put(start, end, loud=-10.0, **values):
            measures[start:end, 0] = measures[start:end, 1] = loud
            for name, value in values.items():
                rows[start:end, column(name.replace("__", ":"))] = value

        put(0, 8, harmonix__intro=0.7, raveform__intro=0.6)
        put(8, 16, loud=-17.0, raveform__breakdown=0.95)
        put(16, 20, raveform__drop=0.6, raveform__breakdown=0.3)
        put(20, 32, raveform__drop=0.97, harmonix__chorus=0.7)
        put(32, 40, raveform__drop=0.8, raveform__cooldown=0.15, harmonix__verse=0.2)
        put(40, 48, loud=-12.0, raveform__drop=0.6, harmonix__outro=0.7)
        rows[[8, 16, 20, 32, 40], column("boundary")] = 0.9
        sections, quiet = find_sections_structured(measures, rows)
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in sections],
                         [(0, 8, "intro"), (8, 16, "low"), (16, 20, "build"), (20, 32, "peak"),
                          (32, 40, "high"), (40, 48, "outro")])
        self.assertFalse(quiet.any())

import unittest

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


class LabelledSectionTests(unittest.TestCase):
    def test_your_labels_win_and_follow_the_grid(self):
        bars = [{"start": 0.5 + 2.0 * n, "end": 2.5 + 2.0 * n, "target": float(n)} for n in range(12)]
        song = {"title": "Song", "bars": bars, "sections": [{"start_bar": 0, "end_bar": 12, "name": "peak"}]}
        # labelled on a grid one bar earlier: every mark moves one bar on, by time
        stored = {"Song": {"bar_starts": [-1.5 + 2.0 * n for n in range(13)],
                           "sections": [{"start_bar": 1, "name": "intro"}, {"start_bar": 5, "name": "build"},
                                        {"start_bar": 9, "name": "peak"}]}}
        found = sections.chosen_sections(song, stored)
        self.assertEqual([(s["start_bar"], s["end_bar"], s["name"]) for s in found],
                         [(0, 4, "intro"), (4, 8, "build"), (8, 12, "peak")])
        self.assertEqual(found[1]["start"], 8.5)
        self.assertEqual(found[1]["tier"], "high")
        self.assertIs(sections.chosen_sections(song, {}), song["sections"])


class SectionPacingTests(unittest.TestCase):
    def test_sections_become_density_windows_and_build_ramps(self):
        stored = {"bar_starts": [0.25 + 2.0 * n for n in range(8)],
                  "sections": [{"start_bar": 0, "name": "intro"}, {"start_bar": 2, "name": "build"},
                               {"start_bar": 4, "name": "peak"}, {"start_bar": 7, "name": "outro"}]}
        windows, ramps = sections.section_pacing(stored)
        self.assertEqual(windows[0], (0.25, 4.25, sections.SECTION_DENSITY["intro"]))
        self.assertEqual(windows[1], (8.25, 14.25, sections.SECTION_DENSITY["peak"]))
        self.assertEqual(windows[2][:2], (14.25, 616.25))          # the outro runs to the end of the song
        self.assertEqual(ramps, [(4.25, 8.25, *sections.BUILD_DENSITY)])


class GenerateTests(unittest.TestCase):
    def test_generate_runs_the_composer_on_the_given_sections(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        stored = {"title": "A: song", "audio": "song.mp3", "bpm": 180.0, "first": 0.06, "bar_count": 8,
                  "bar_starts": [0.06 + n * 4 / 3 for n in range(8)],
                  "sections": [{"start_bar": 0, "name": "intro"}, {"start_bar": 4, "name": "peak"}], "fake_quiet": []}
        calls = []

        def run(command, **options):
            calls.append(command)
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps({"note_count": 12, "audio_duration_seconds": 6.0}))

        with tempfile.TemporaryDirectory() as folder:
            result = sections.generate_chart(stored, "13+", folder, run=run)
            command = calls[0]
            saved = Path(command[command.index("--sections") + 1])
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["sections"], stored["sections"])
            self.assertEqual(Path(command[command.index("--out") + 1]), Path(folder) / "A_ song lv13.5.adx")
            failed = sections.generate_chart(stored, "14", folder, run=lambda *a, **k: SimpleNamespace(
                returncode=1, stdout="", stderr="warning\nComposition failed: no library\n"))
        self.assertEqual(command[command.index("--level") + 1], "13+")
        self.assertEqual(command[command.index("--bpm") + 1], "180.0")
        self.assertEqual((result["ok"], result["notes"]), (True, 12))
        self.assertEqual(failed, {"ok": False, "message": "Composition failed: no library"})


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

    def test_learning_reports_what_the_trainer_printed(self):
        from types import SimpleNamespace
        done = sections.learn_from_labels(run=lambda *a, **k: SimpleNamespace(returncode=0, stderr="", stdout="6 songs\n\nwrote model\n"))
        self.assertEqual(done, {"ok": True, "lines": ["6 songs", "wrote model"]})
        failed = sections.learn_from_labels(run=lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="x\nno Demucs\n"))
        self.assertEqual(failed, {"ok": False, "lines": ["no Demucs"]})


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

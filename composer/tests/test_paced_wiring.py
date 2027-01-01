import json
import tempfile
import unittest
from fractions import Fraction
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

from astrodx.compose import pipeline, sections
from astrodx.when.rhythms import Rhythms

BARS = 32
BAR = 2.0                       # seconds at 120 BPM
QUIET = range(16, 20)           # these bars of the peak fall silent


class Planned(Exception):
    pass


def features(path):
    """A song of clicks on every sixteenth, uneven in strength, with noise on the thirds of some beats."""
    times = np.arange(0, BARS * BAR, 0.01)
    random = np.random.default_rng(3)
    onset = np.full(len(times), 0.01)
    for bar in range(BARS):
        for place in range(48):                                     # 48 places: sixteenths and triplets
            loud = (random.uniform(0.5, 1.0) if place % 3 == 0
                    else random.uniform(0.0, 0.9) if place % 4 == 0 else 0.0)
            onset[round((bar + place / 48) * BAR / 0.01)] += loud * (0.1 if bar in QUIET else 1.0)
    onset *= np.random.default_rng(5).uniform(0.1, 1, len(times))       # no two bars sound quite alike
    rms = np.where(np.isin(times // BAR, list(QUIET)), 0.05, 0.3)
    metadata = {"identity": {"tempo_map": [["0", 120.0]], "first_seconds": 0.0}, "duration_seconds": BARS * BAR}
    np.savez(path, metadata_json=json.dumps(metadata), frame_seconds=times, onset_strength=onset, rms=rms,
             log_mel=np.repeat(rms[:, None], 80, axis=1))
    return metadata, True


def plan(name="peak", shape=True, rhythms=None):
    """What compose asks of the stages after the audio, for a song labelled as one section."""
    stored = {"bar_starts": [BAR * n for n in range(BARS)], "sections": [{"start_bar": 0, "name": name}]}
    windows, ramps = sections.section_pacing(stored)
    seen = {}

    def retrieve(library, when, **options):
        seen["when"] = when

    choose = pipeline._choose_timing

    def timing(*args, **options):
        seen.update(shares=options["shares"], phrase_lines=options["phrase_lines"])
        return choose(*args, **options)

    def select(retrieval, phrases, **options):
        seen.update(options)
        raise Planned

    with tempfile.TemporaryDirectory() as folder:
        library, audio = Path(folder) / "library", Path(folder) / "song.mp3"
        library.touch()
        audio.touch()
        with mock.patch.object(pipeline, "build_features", lambda audio, cache, *a, **k: features(cache)), \
                mock.patch.object(pipeline, "load_rhythms", lambda library, level: rhythms), \
                mock.patch.object(pipeline, "retrieve", retrieve), \
                mock.patch.object(pipeline, "_choose_timing", timing), \
                mock.patch.object(pipeline, "select_patterns", select):
            try:
                pipeline.compose(audio, title="Song", level=14.0, slot=5, tempo=[(Fraction(0), 120.0)], first=0.0,
                                 library=library, cache=Path(folder) / "cache.npz", ffmpeg="ffmpeg", model=None,
                                 section_shares=6.7, phrase_grid=sections.section_phrase_grid(stored),
                                 section_windows=windows, section_ramps=ramps,
                                 section_shape=partial(sections.section_shape, stored, 14.0) if shape else None)
            except Planned:
                pass
    ticks = [Fraction(moment["beat_tick"], seen["when"]["ticks_per_beat"]) for moment in seen["when"]["moments"]]
    seen["bars"] = [frozenset(tick % 4 for tick in ticks if tick // 4 == bar) for bar in range(BARS)]
    return seen


class PacedWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.unshaped = plan(), plan(shape=False)

    def test_patterns_are_chosen_for_flow(self):
        self.assertTrue(self.plan["steady"])

    def test_silent_bars_of_a_peak_are_light_and_their_hits_are_not_moved(self):
        hits, before = ([len(bar) for bar in item["bars"]] for item in (self.plan, self.unshaped))
        loud = [bar for bar in range(4, 12)]
        self.assertLess(max(hits[bar] for bar in QUIET), 0.4 * min(hits[bar] for bar in loud))
        self.assertLessEqual(np.mean([hits[bar] for bar in loud]), np.mean([before[bar] for bar in loud]) * 1.1 + 0.5)
        self.assertEqual(self.unshaped["shares"], 6.7)
        self.assertLess(self.plan["shares"], 6.3)

    def test_whole_rhythms_of_authored_charts_are_used(self):
        rhythm = np.array([place == "x" for place in "x.x.x.x.xxx.......x.x.x.x.x.xxx."])
        quiet = rhythm.copy()
        quiet[:] = np.arange(32) % 16 == 0
        hits = np.array([rhythm, quiet])
        played = plan(rhythms=Rhythms({4: hits, 3: np.zeros((0, 24), bool)}, {4: np.zeros(2), 3: np.zeros(0)}))["bars"]
        authored = {frozenset(Fraction(int(place), 4) for place in np.flatnonzero(row[half:half + 16]))
                    for row in hits for half in (0, 16)}
        self.assertTrue(set(played) <= authored)
        self.assertEqual({len(played[bar]) for bar in QUIET}, {1})
        self.assertGreater(len(played[6]), 5)

    def test_no_bar_mixes_sixteenths_and_triplets(self):
        for bar in self.plan["bars"]:
            self.assertFalse(any(tick.denominator == 3 for tick in bar))

    def test_the_bars_of_a_phrase_share_their_rhythm(self):
        def shared(bars):
            return np.mean([len(bars[bar] & bars[bar + 1]) / max(1, len(bars[bar] | bars[bar + 1]))
                            for bar in range(4, 15) if bar % 4 != 3])
        with mock.patch("astrodx.when.command.SHARED_RHYTHM", 0.0):
            apart = plan()
        self.assertGreater(shared(self.plan["bars"]), shared(apart["bars"]) + 0.03)
        self.assertEqual(self.plan["phrase_lines"], frozenset(range(0, BARS + 1, 4)))


if __name__ == "__main__":
    unittest.main()

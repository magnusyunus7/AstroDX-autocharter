import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from astrodx.when.command import _authored_rhythms
from astrodx.when.data import CandidateGrid
from astrodx.when.rhythms import Rhythms, choose_rhythms, load_rhythms


def row(text):
    """Two bars written as `x.x. ....`, four places to a beat."""
    return np.array([place == "x" for place in text.replace(" ", "")])


WALL = "x.x. " * 8
PHRASE = "x.x. x.x. x.x. .... ..x. x.x. x.x. x.x."
RUN = "xxxx xxxx x... .... x.x. x.x. x.x. x..."
SPARSE = "x... .... x... .... x... .... .... ...."


def table(*rows, common=None):
    hits = np.array([row(text) for text in rows])
    return Rhythms({4: hits, 3: np.zeros((0, 24), bool)},
                   {4: np.zeros(len(rows)) if common is None else np.log(np.array(common, float)), 3: np.zeros(0)})


def choose(rhythms, sound, budgets, open_places=None, phrases=None):
    bars = len(budgets)
    sound = np.asarray(sound, float).reshape(bars, 16)
    open_places = np.ones((bars, 16), bool) if open_places is None else open_places
    return choose_rhythms(rhythms, [4] * bars, list(sound), list(open_places), np.array(budgets, float),
                          np.zeros(bars, int) if phrases is None else np.array(phrases))


class RhythmTests(unittest.TestCase):
    def test_the_rhythm_that_sits_on_the_attacks_is_taken_whole(self):
        for text in (PHRASE, RUN):
            hits = choose(table(WALL, PHRASE, RUN), row(text) + 0.1, [row(text).sum() / 2] * 2)
            np.testing.assert_array_equal(np.concatenate(hits), row(text))

    def test_an_even_sound_gets_a_phrase_that_breathes_not_a_wall(self):
        hits = np.concatenate(choose(table(WALL, PHRASE), np.ones(32), [7, 7]))
        np.testing.assert_array_equal(hits, row(PHRASE))

    def test_the_number_of_hits_follows_the_bars(self):
        sound = np.ones(32)
        rhythms = table(WALL, RUN, SPARSE)
        np.testing.assert_array_equal(np.concatenate(choose(rhythms, sound, [2, 2])), row(SPARSE))
        self.assertGreater(np.concatenate(choose(rhythms, sound, [8, 8])).sum(), 12)
        self.assertEqual(np.concatenate(choose(rhythms, sound, [0, 0])).sum(), 0)

    def test_a_quiet_bar_beside_a_full_one_stays_quiet(self):
        rhythms = table(WALL, RUN, SPARSE, PHRASE)
        for budgets in ([1, 9], [9, 1], [0, 8]):
            counts = [hits.sum() for hits in choose(rhythms, np.ones(32), budgets)]
            quiet, full = counts if budgets[0] < budgets[1] else counts[::-1]
            self.assertLessEqual(quiet, 2)
            self.assertGreaterEqual(full, 6)
            if not min(budgets):
                self.assertEqual(quiet, 0)

    def test_the_end_of_a_phrase_and_its_first_idea_decide_between_equals(self):
        breath = "x.x. x.x. x.x. .... x.x. ..x. x.x. ...."
        driven = "x.x. x.x. x.x. .... x.x. x.x. .... x.x."
        rhythms = table(breath, driven)
        even = np.ones(32)
        np.testing.assert_array_equal(np.concatenate(choose(rhythms, even, [6, 5])), row(breath))
        sound = np.concatenate([row(RUN) + 0.1, even, even])
        hits = np.concatenate(choose(table(RUN, RUN[20:] + " " + RUN[:19]), sound, [8] * 6))
        np.testing.assert_array_equal(hits[:32], hits[32:64])     # the last pair may breathe instead

    def test_places_that_may_not_be_hit_stay_empty(self):
        open_places = np.ones((2, 16), bool)
        open_places[0] = False
        hits = choose(table(WALL, RUN), np.ones(32), [0, 8], open_places)
        self.assertFalse(hits[0].any())
        self.assertTrue(hits[1].any())

    def test_a_bar_left_over_gets_one_bar_and_phrases_do_not_share_a_rhythm(self):
        hits = choose(table(PHRASE), np.ones(48), [6, 7, 7], phrases=[0, 1, 1])
        np.testing.assert_array_equal(np.concatenate(hits[1:]), row(PHRASE))
        self.assertIn(hits[0].tolist(), [row(PHRASE)[:16].tolist(), row(PHRASE)[16:].tolist()])

    def test_without_a_fitting_library_the_bars_are_left_to_the_ranking(self):
        empty = Rhythms({4: np.zeros((0, 32), bool), 3: np.zeros((0, 24), bool)}, {4: np.zeros(0), 3: np.zeros(0)})
        self.assertEqual(choose(empty, np.ones(32), [7, 7]), [None, None])

    def planned(self, sound, rhythms, bpm=120.0):
        beats = np.arange(32) / 4
        grid = CandidateGrid(beats, beats * 60 / bpm, np.repeat([0, 1], 16), np.asarray(sound, float),
                             np.zeros((32, 1)), np.zeros((32, 1)), density_scale=np.ones(32))
        hits = _authored_rhythms(grid, grid.onset, np.ones(32, bool), np.array([7, 7]), np.array([0, 16]),
                                 np.zeros(2, int), rhythms, np.array([0]))
        return grid, hits

    def test_the_attacks_of_the_song_choose_the_rhythm(self):
        for text in (PHRASE, RUN):
            _, hits = self.planned(row(text) + 0.05, table(PHRASE, RUN))
            np.testing.assert_array_equal(hits, np.flatnonzero(row(text)))

    def test_three_hits_never_share_the_time_of_one_contact(self):
        grid, hits = self.planned(row(RUN) + 0.05, table(RUN), bpm=340.0)
        self.assertGreater(len(hits), 5)
        self.assertGreaterEqual(np.min(grid.seconds[hits[2:]] - grid.seconds[hits[:-2]]), 0.092 - 1e-6)

    def test_a_song_without_places_gives_no_hits(self):
        none = np.zeros(0, int)
        picked = _authored_rhythms(None, none, none, none, none, none, table(RUN), none)
        self.assertEqual(len(picked), 0)

    def test_rhythms_come_from_charts_near_the_level_in_one_feel(self):
        ticks = {"straight": [0, 96, 192, 1488], "triplet": [0, 64, 128, 192], "finer": [0, 24, 96]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "motifs.sqlite3"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE motif(id INTEGER PRIMARY KEY, bars, rhythm)")
            connection.execute("CREATE TABLE occurrence(motif_id, song_key, level)")
            for number, (name, at) in enumerate(ticks.items()):
                connection.execute("INSERT INTO motif VALUES(?, 2, ?)", (number, struct.pack(f"<{len(at)}H", *at)))
                connection.executemany("INSERT INTO occurrence VALUES(?, ?, ?)", [(number, "a", 13.5), (number, "b", 13.7)])
            connection.execute("INSERT INTO motif VALUES(9, 2, ?)", (struct.pack("<1H", 48),))
            connection.execute("INSERT INTO occurrence VALUES(9, 'c', 15.0)")
            connection.commit()
            connection.close()
            found = load_rhythms(path, 13.5)
        np.testing.assert_array_equal(np.flatnonzero(found.hits[4][0]), [0, 2, 4, 31])
        self.assertEqual(len(found.hits[4]), 1)
        np.testing.assert_array_equal(np.flatnonzero(found.hits[3][0]), [0, 1, 2, 3])
        np.testing.assert_allclose(found.common[4], [np.log(2)])


if __name__ == "__main__":
    unittest.main()

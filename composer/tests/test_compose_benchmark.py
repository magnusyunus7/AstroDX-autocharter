import unittest
from types import SimpleNamespace

from astrodx.compose.benchmark import _partition


class BenchmarkTests(unittest.TestCase):
    def test_holdout_excludes_all_versions_in_the_same_song_group(self):
        examples = [SimpleNamespace(song=title, group=group) for title, group in [
            ("Example [DX]", "a"), ("Alternate title", "a"), ("Different song", "b"),
            ("Another song", "c"), ("Third song", "d"),
        ]]
        requested, training, excluded = _partition(examples, [" EXAMPLE "])
        self.assertEqual(requested, {"example"})
        self.assertEqual([song.group for song in training], ["b", "c", "d"])
        self.assertEqual(excluded, ["Alternate title", "Example [DX]"])

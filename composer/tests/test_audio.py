import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from astrodx.audio.command import build_features
from astrodx.audio.features import MEL_BANDS, extract_dsp, propose_sections
from astrodx.audio.mert import convolution_timing
from astrodx.audio.timing import beat_grid, chart_timing_text
from astrodx.dataset.alignment import SAMPLE_RATE


class AudioFeatures(unittest.TestCase):
    def test_fractional_tempo_marker_and_negative_offset(self):
        grid = beat_grid([(Fraction(0), 120.0), (Fraction(3, 2), 60.0)], -0.25, 5)
        np.testing.assert_allclose(grid["tempo_seconds"], [-0.25, 0.5])
        np.testing.assert_allclose(grid["beat_seconds"][:4], [0.25, 1.0, 2.0, 3.0])
        self.assertEqual(grid["beat_numbers"][0], 1)
        self.assertTrue(grid["downbeat"][3])

    def test_maidata_timing_import_preserves_fractional_markers_and_slot_selection(self):
        source = "&first=-0.125\n&inote_4=(160){4}1,2,\nE\n&inote_5=(120){8}1,,,\n(90)3,,,\nE"
        self.assertEqual(chart_timing_text(source), (-0.125, [(Fraction(0), 120), (Fraction(3, 2), 90)]))
        self.assertEqual(chart_timing_text(source, 4), (-0.125, [(Fraction(0), 160)]))
        with self.assertRaisesRegex(ValueError, "no usable chart in slot 6"):
            chart_timing_text(source, 6)

    def test_silence_and_attack(self):
        audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
        audio[SAMPLE_RATE // 2] = 1
        features = extract_dsp(audio)
        self.assertEqual(features["log_mel"].shape, (len(features["frame_seconds"]), MEL_BANDS))
        attack_time = features["frame_seconds"][np.argmax(features["onset_strength"])]
        self.assertAlmostEqual(attack_time, 0.5, delta=0.04)
        silence = extract_dsp(np.zeros(SAMPLE_RATE, dtype=np.float32))
        self.assertFalse(np.any(silence["log_mel"]))
        beats = beat_grid([(Fraction(0), 120.0)], 0, 1)
        np.testing.assert_array_equal(propose_sections(silence, beats, 1)["section_seconds"], [0, 1])

    def test_cache_reuses_matching_input_and_invalidates_changed_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "audio.wav"
            path.write_bytes(b"stub")
            output = root / "features.npz"
            tempo = [(Fraction(0), 120.0)]
            with patch("astrodx.audio.command.decode_audio", return_value=np.zeros(1000)) as decode:
                result, hit = build_features(path, output, tempo, 0.0, ffmpeg="ffmpeg")
                self.assertFalse(hit)
                self.assertEqual(build_features(path, output, tempo, 0.0, ffmpeg="ffmpeg"), (result, True))
                self.assertFalse(build_features(path, output, tempo, 0.01, ffmpeg="ffmpeg")[1])
                self.assertEqual(decode.call_count, 2)
            with np.load(output, allow_pickle=False) as bundle:
                self.assertIn("onset_strength", bundle.files)

    def test_mert_convolution_timing(self):
        self.assertEqual(convolution_timing([10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]), (400, 320))

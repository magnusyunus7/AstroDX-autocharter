"""The film of a chart: the song has to sound where the pictures are."""
import shutil
import subprocess
import wave

import numpy as np
import pytest

from autochart import playback

RATE = 44100


def _wav(path, tones):
    """One second of sound per entry: a tone in Hz, or 0 for silence."""
    t = np.arange(RATE) / RATE
    data = np.concatenate([0.5 * np.sin(2 * np.pi * hz * t) * (hz > 0) for hz in tones])
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(RATE)
        f.writeframes((data * 32767).astype("<i2").tobytes())


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("start,heard", [(0.0, 300), (2.0, 900)])
def test_a_film_from_the_middle_plays_the_middle_of_the_song(tmp_path, start, heard):
    song, out = tmp_path / "song.wav", tmp_path / "out.mp4"
    _wav(song, [300, 600, 900, 1200])
    pictures = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=60:d=1", "-c:v", "libx264",
                               "-f", "h264", "-"], capture_output=True, check=True).stdout
    playback.film_step(tmp_path, "start", b"")
    playback.film_step(tmp_path, "frames", pictures)
    _wav(tmp_path / "hits.wav", [0])
    playback.finish_film(tmp_path, song, out, start=start)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    sound = np.frombuffer(raw, "<i2").astype(float)[2000:6000]
    assert abs(np.argmax(np.abs(np.fft.rfft(sound))) * 2 - heard) <= 4

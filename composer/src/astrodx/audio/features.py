"""DSP features and beat-aligned section proposals."""

import numpy as np

from astrodx.dataset.alignment import FRAME_SECONDS, HOP, SAMPLE_RATE, WINDOW

MEL_BANDS = 80
BEATS_PER_BAR = 4


def _mel_weights() -> np.ndarray:
    maximum = 2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700)
    edges = 700 * (10 ** (np.linspace(0, maximum, MEL_BANDS + 2) / 2595) - 1)
    frequencies = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    rise = (frequencies - edges[:-2, None]) / np.diff(edges)[:-1, None]
    fall = (edges[2:, None] - frequencies) / np.diff(edges)[1:, None]
    weights = np.maximum(0, np.minimum(rise, fall))
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)


def extract_dsp(audio: np.ndarray) -> dict:
    """Return centered frame times, log-mel power, RMS, and spectral flux."""
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("expected nonempty finite mono audio")
    padded = np.pad(audio, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    window = np.hanning(WINDOW).astype(np.float32)
    weights = _mel_weights().astype(np.float32)
    mel = np.empty((len(frames), MEL_BANDS), dtype=np.float32)
    rms = np.empty(len(frames), dtype=np.float32)
    onset = np.empty(len(frames), dtype=np.float32)
    previous = None
    for start in range(0, len(frames), 1024):
        block = frames[start:start + 1024]
        end = start + len(block)
        magnitude = abs(np.fft.rfft(block * window, axis=1)).astype(np.float32)
        mel[start:end] = np.log1p((magnitude ** 2) @ weights.T)
        rms[start:end] = np.sqrt(np.mean(block ** 2, axis=1))
        log_magnitude = np.log1p(magnitude)
        leading = log_magnitude[0] if previous is None else previous
        onset[start:end] = np.maximum(
            0, np.diff(log_magnitude, axis=0, prepend=leading[None, :])
        ).mean(axis=1)
        previous = log_magnitude[-1]
    return {
        "frame_seconds": np.arange(len(frames)) * FRAME_SECONDS,
        "log_mel": mel,
        "rms": rms,
        "onset_strength": onset,
    }


def propose_sections(features: dict, beats: dict, duration: float) -> dict:
    """Suggest boundaries where musical texture changes around a downbeat."""
    seconds = beats["beat_seconds"]
    offsets = np.searchsorted(features["frame_seconds"], seconds)
    vectors = np.column_stack((features["log_mel"], features["rms"], features["onset_strength"]))
    prefix = np.vstack((np.zeros(vectors.shape[1]), np.cumsum(vectors, axis=0, dtype=np.float64)))
    span = 4 * BEATS_PER_BAR
    candidates = np.flatnonzero(beats["downbeat"])
    candidates = candidates[(candidates >= span) & (candidates + span < len(seconds))]
    chosen = []
    if len(candidates):
        left, center, right = offsets[candidates - span], offsets[candidates], offsets[candidates + span]
        before = (prefix[center] - prefix[left]) / np.maximum(center - left, 1)[:, None]
        after = (prefix[right] - prefix[center]) / np.maximum(right - center, 1)[:, None]
        novelty = np.sqrt(np.mean(((after - before) / np.maximum(vectors.std(axis=0), 1e-4)) ** 2, axis=1))
        threshold = max(0.35, float(np.quantile(novelty, 0.70)))
        for i in np.argsort(-novelty, kind="stable"):
            index = int(candidates[i])
            score = float(novelty[i])
            if score >= threshold and all(abs(index - other) >= span for other, _ in chosen):
                chosen.append((index, score))
    chosen.sort()
    return {
        "section_seconds": np.array([0.0, *(seconds[index] for index, _ in chosen if seconds[index] > 0), duration]),
        "section_novelty": np.array([0.0, *(score for index, score in chosen if seconds[index] > 0), 0.0]),
    }

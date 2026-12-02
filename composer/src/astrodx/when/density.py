"""Reduce chart density in sustained drops in musical energy."""

from itertools import chain

import numpy as np

BREAK_FACTOR = 0.45
MIN_BREAK_SECONDS = 2.5


def _moving_mean(values, radius: int) -> np.ndarray:
    indices = np.arange(len(values))
    start = np.maximum(indices - radius, 0)
    end = np.minimum(indices + radius + 1, len(values))
    sums = np.r_[0, np.cumsum(values, dtype=np.float64)]
    return (sums[end] - sums[start]) / (end - start)


def break_density(frames, rms, bass) -> np.ndarray:
    """Return a rest-friendly density scale when bass and overall energy recede together."""
    density = np.ones(len(frames))
    if len(frames) < 2:
        return density
    step = (frames[-1] - frames[0]) / (len(frames) - 1)
    radius = round(0.65 / step)
    energy = _moving_mean(rms, radius)
    low = _moving_mean(bass, radius)
    active_energy = np.quantile(energy, 0.75)
    active_low = np.quantile(low, 0.75)
    if active_energy <= 1e-6:
        return np.zeros(len(frames))
    if active_low <= 1e-6:
        return density
    quiet = (energy < 0.90 * active_energy) & (low < 0.70 * active_low)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    for start, end in edges.reshape(-1, 2):
        if (end - start) * step >= MIN_BREAK_SECONDS:
            density[start:end] = BREAK_FACTOR
    return density


def override_density(seconds, automatic, windows=(), ramps=()) -> np.ndarray:
    """Apply fixed windows and then linear ramps in full-song seconds."""
    density = automatic.copy()
    flat = ((start, end, scale, scale) for start, end, scale in windows)
    for start, end, begin, finish in chain(flat, ramps):
        if (not np.isfinite([start, end, begin, finish]).all()
                or not (0 <= start < end and 0 <= begin <= 1 and 0 <= finish <= 1)):
            raise ValueError("density overrides require 0 <= start < end and scales from 0 to 1")
        within = (seconds >= start) & (seconds < end)
        progress = (seconds[within] - start) / (end - start)
        density[within] = begin + (finish - begin) * progress
    return density

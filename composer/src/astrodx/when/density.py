"""Reduce chart density in sustained drops in musical energy."""

from itertools import chain

import numpy as np

BREAK_FACTOR = 0.45
MIN_BREAK_SECONDS = 2.5


REFERENCE_LEVEL = 13.5
CALIBRATED_LEVEL_RANGE = (12.5, 14.5)


def active_density_multiplier(level: float) -> float:
    """Use a conservative pace step for each half level near Master."""
    # Fourteen paired 13-plus/14 references had a median 16% increase in
    # timing anchors. Use 12% in active passages and bound extrapolation.
    lower, upper = CALIBRATED_LEVEL_RANGE
    calibrated = min(upper, max(lower, level))
    return 1.12 ** ((calibrated - REFERENCE_LEVEL) / 0.5)


def timing_feature_level(level: float) -> float:
    """Keep the reference rhythm in the calibrated band and taper extrapolation."""
    lower, upper = CALIBRATED_LEVEL_RANGE
    return REFERENCE_LEVEL + min(0.0, level - lower) + max(0.0, level - upper)


def _moving_mean(values, radius: int) -> np.ndarray:
    indices = np.arange(len(values))
    start = np.maximum(indices - radius, 0)
    end = np.minimum(indices + radius + 1, len(values))
    sums = np.r_[0, np.cumsum(values, dtype=np.float64)]
    return (sums[end] - sums[start]) / (end - start)


def _quiet_runs(mask, step, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return ((start, end) for start, end in edges.reshape(-1, 2) if (end - start) * step >= minimum)


def _opening_relaxation(frames, rms, bass, active_energy, active_low, step, density):
    # A short high-energy opener can precede a more melodic intro without
    # sustained silence. Use a wider window for that early contrast.
    opening = _moving_mean(rms, round(1.15 / step))
    opening_bass = _moving_mean(bass, round(1.15 / step))
    positions = frames - frames[0]
    lively = (positions < 8) & (opening >= 0.90 * active_energy) & (opening_bass >= 0.85 * active_low)
    first = next(_quiet_runs(lively, step, 1.0), None)
    if first is None:
        return
    after_lively = np.arange(len(frames)) >= first[1]
    softer = after_lively & (positions < 24) & (opening < 0.94 * active_energy)
    softer &= opening_bass < 0.77 * active_low
    for start, end in _quiet_runs(softer, step, 4.0):
        density[start:end] = np.minimum(density[start:end], 0.55)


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
    for start, end in _quiet_runs(quiet, step, MIN_BREAK_SECONDS):
        density[start:end] = BREAK_FACTOR
        quiet_seconds = (end - start) * step
        if quiet_seconds < 4.0:
            continue
        # A melodic build can recover overall energy before its drop. Ease
        # back in after a sustained break unless the downbeat brings the bass
        # and energy back decisively.
        ramp_frames = round(min(6.0, 0.8 * quiet_seconds) / step)
        stop = min(len(density), end + ramp_frames)
        recovery = np.arange(end, stop)
        earlier = np.maximum(0, recovery - round(0.85 / step))
        bass_jump = (low[recovery] >= 0.92 * active_low) & (low[recovery] - low[earlier] >= 0.28 * active_low)
        strong_return = (energy[recovery] >= 0.92 * active_energy) & (
            bass_jump | (low[recovery] >= 1.10 * active_low)
        )
        if np.any(strong_return):
            stop = end + int(np.argmax(strong_return))
        ramp = BREAK_FACTOR + (1 - BREAK_FACTOR) * np.arange(stop - end) / ramp_frames
        density[end:stop] = np.minimum(density[end:stop], ramp)
    _opening_relaxation(frames, rms, bass, active_energy, active_low, step, density)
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

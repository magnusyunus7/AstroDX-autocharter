"""Reduce chart density in sustained drops in musical energy."""

from itertools import chain

import numpy as np

BREAK_FACTOR = 0.45
DEEP_BREAK_FACTOR = 0.28
SPARSE_REST_FACTOR = 0.18
MIN_BREAK_SECONDS = 2.5
ACTIVE_DENSITY = 0.95


REFERENCE_LEVEL = 13.5
CALIBRATED_LEVEL_RANGE = (12.5, 14.5)
AUDIO_RULE_PACE_STEP = 1.10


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


def difficulty_settings(level, model):
    """Return the timing feature level and the active pacing multiplier."""
    if model is None:
        paced_level = min(15, max(10, level))
        # Paired Expert and Master charts use a wider step near levels 12–13.
        # Taper back to the existing pace at 11+ and the 13+ reference level.
        if 11.5 < paced_level < REFERENCE_LEVEL:
            paced_level -= min(0.55, 0.58 * (paced_level - 11.5), 1.10 * (REFERENCE_LEVEL - paced_level))
        return REFERENCE_LEVEL, AUDIO_RULE_PACE_STEP ** ((paced_level - REFERENCE_LEVEL) / 0.5)
    if "difficulty_step" not in model:
        return timing_feature_level(level), active_density_multiplier(level)
    lower, upper = model["training_level_range"]
    feature_level = min(upper, max(lower, level))
    paced_level = min(upper + 0.5, max(lower - 1, level))
    multiplier = model["difficulty_step"] ** ((paced_level - REFERENCE_LEVEL) / 0.5)
    return feature_level, multiplier


def _moving_mean(values, radius: int) -> np.ndarray:
    indices = np.arange(len(values))
    start = np.maximum(indices - radius, 0)
    end = np.minimum(indices + radius + 1, len(values))
    sums = np.r_[0, np.cumsum(values, dtype=np.float64)]
    return (sums[end] - sums[start]) / (end - start)


def _quiet_runs(mask, step, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return ((start, end) for start, end in edges.reshape(-1, 2) if (end - start) * step >= minimum)


def _opening_relaxation(frames, rms, bass, active_energy, active_low, step, density, *, long_floor):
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
        floor = long_floor if (end - start) * step >= 8.0 else 0.55
        density[start:end] = np.minimum(density[start:end], floor)


def _drums_return(energy, low, attacks, recovery, earlier, step):
    future = np.minimum(len(energy) - 1, recovery + round(0.55 / step))
    rising_bass = (low[recovery] >= 0.78) & (low[recovery] - low[earlier] >= 0.26)
    return (rising_bass & (energy[recovery] >= 0.84) & (attacks[recovery] >= 1.0)
            & (low[future] >= 0.76) & (attacks[future] >= 0.96) & (energy[future] >= 0.85))


def density_phrase(scale: float) -> str:
    if scale <= 0.55:
        return "break"
    return "pre-drop" if scale < ACTIVE_DENSITY else "active"


def section_phrase(scale: float) -> str:
    """The same for a chart paced by sections, where the scale is a share of the chart's hits: a mid section
    (0.75) has fewer notes than a high one but is charted like it, also in its softer bars. Only breaks are kept
    bare."""
    if scale <= 0.35:
        return "break"
    return "pre-drop" if scale < 0.6 else "active"


def break_density(frames, rms, bass, onset=None) -> np.ndarray:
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
    # Let a chart start slightly ahead of the first attack, including a pickup.
    if onset is not None:
        audible = np.flatnonzero(rms > max(1e-4, 0.055 * float(np.quantile(rms, 0.8))))
        if len(audible):
            density[:max(0, audible[0] - round(0.04 / step))] = 0
    if active_low <= 1e-6:
        return density
    energy = energy / active_energy
    low = low / active_low
    attacks = None
    if onset is not None:
        attacks = _moving_mean(onset, radius)
        attacks /= max(1e-6, float(np.quantile(attacks, 0.75)))
    quiet = (energy < 0.90) & (low < 0.70)
    for start, end in _quiet_runs(quiet, step, MIN_BREAK_SECONDS):
        quiet_seconds = (end - start) * step
        bass_level = np.median(low[start:end])
        deep = (attacks is not None and frames[start] - frames[0] >= 24
                and quiet_seconds >= 5 and bass_level < 0.55)
        long_early_rest = (attacks is not None and not deep
                           and quiet_seconds >= 8 and bass_level < 0.45)
        if deep:
            # The percussion can fade before bass and overall energy settle.
            # Keep the last clear attack and thin the lead-in to the rest.
            earliest = max(0, start - round(2.25 / step))
            clear = np.flatnonzero(attacks[earliest:start] >= 0.95)
            start = earliest + int(clear[-1] + 1) if len(clear) else earliest
        floor = DEEP_BREAK_FACTOR if deep else BREAK_FACTOR
        rest_floor = DEEP_BREAK_FACTOR if long_early_rest else floor
        density[start:end] = np.minimum(density[start:end], rest_floor)
        if deep or long_early_rest:
            # A melody can remain audible while both the bass and sustained energy recede.
            sparse = (low[start:end] < 0.50) & (energy[start:end] < 0.78)
            for left, right in _quiet_runs(sparse, step, 3.0):
                middle = slice(start + left, start + right)
                density[middle] = np.minimum(density[middle], SPARSE_REST_FACTOR)
        if quiet_seconds < 4.0:
            continue
        # A melodic build can recover overall energy before its drop. Ease
        # back in after a sustained break unless the downbeat brings the bass
        # and energy back decisively.
        ramp_seconds = min(9.0, 1.12 * quiet_seconds) if deep else min(6.0, 0.8 * quiet_seconds)
        ramp_frames = max(1, round(ramp_seconds / step))
        stop = min(len(density), end + ramp_frames)
        recovery = np.arange(end, stop)
        earlier = np.maximum(0, recovery - round((0.95 if deep else 0.85) / step))
        if deep:
            strong_return = _drums_return(energy, low, attacks, recovery, earlier, step)
            strong_return |= (energy[recovery] >= 0.95) & (low[recovery] >= 1.10)
        else:
            bass_jump = (low[recovery] >= 0.92) & (low[recovery] - low[earlier] >= 0.28)
            strong_return = (energy[recovery] >= 0.92) & (bass_jump | (low[recovery] >= 1.10))
        if np.any(strong_return):
            stop = end + int(np.argmax(strong_return))
        ramp = floor + (1 - floor) * np.arange(stop - end) / ramp_frames
        density[end:stop] = np.minimum(density[end:stop], ramp)
    # Keep the reference budget stable outside the softer opening.
    _opening_relaxation(frames, rms, bass, active_energy, active_low, step, density,
                        long_floor=0.37 if attacks is not None else 0.55)
    return density


def override_density(seconds, automatic, windows=(), ramps=()) -> np.ndarray:
    """Apply fixed windows and then linear ramps in full-song seconds."""
    density = automatic.copy()
    flat = ((start, end, scale, scale) for start, end, scale in windows)
    for start, end, begin, finish in chain(flat, ramps):
        if (not np.isfinite([start, end, begin, finish]).all()
                or not (0 <= start < end and 0 <= begin <= 2 and 0 <= finish <= 2)):
            raise ValueError("density overrides require 0 <= start < end and scales from 0 to 2")
        within = (seconds >= start) & (seconds < end)
        progress = (seconds[within] - start) / (end - start)
        density[within] = begin + (finish - begin) * progress
    return density

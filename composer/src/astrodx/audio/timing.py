"""Project the verified Simai tempo map onto the audio timeline."""

from fractions import Fraction
from math import ceil, isfinite

import numpy as np

from astrodx.chart.maidata import read_maidata

from .features import BEATS_PER_BAR


def chart_timing(path, slot: int) -> tuple[float | None, list[tuple[Fraction, float]]]:
    return chart_timing_text(path.read_text(encoding="utf-8-sig"), slot)


def chart_timing_text(source: str, slot: int | None = None) -> tuple[float | None, list[tuple[Fraction, float]]]:
    document = read_maidata(source)
    if slot is None:
        # Prefer Master when available. Otherwise use the highest numbered
        # available difficulty, since the import is for timing only.
        slot = 5 if any(item.slot == 5 for item in document.difficulties) else (
            document.difficulties[-1].slot if document.difficulties else None
        )
    difficulty = next((item for item in document.difficulties if item.slot == slot), None)
    if difficulty is None:
        raise ValueError(f"maidata has no usable chart in slot {slot}" if slot else "maidata has no usable chart")
    timed = document.parse(difficulty)
    return timed.first, timed.chart.tempo


OFFSET_PLACES = 60      # an eighth note is measured in this many steps


def _attack_peak(times, onset, eighth, first):
    """Where in an eighth of the grid the attacks peak (seconds, 0 on the grid), and the next peak's relative height."""
    places = ((times - first) / eighth) % 1 * OFFSET_PLACES
    low, part = np.floor(places).astype(int) % OFFSET_PLACES, places - np.floor(places)
    after = (low + 1) % OFFSET_PLACES

    def spread(values):
        return (np.bincount(low, values * (1 - part), OFFSET_PLACES)
                + np.bincount(after, values * part, OFFSET_PLACES))
    heights = spread(onset) / np.maximum(spread(np.ones(len(onset))), 1e-9)
    heights = np.mean([np.roll(heights, shift) for shift in range(-2, 3)], axis=0)
    heights = np.maximum(0, heights - np.median(heights))
    top = int(heights.argmax())
    near = top + np.arange(-4, 5)
    weights = heights[near % OFFSET_PLACES]
    share = (near * weights).sum() / max(weights.sum(), 1e-9) / OFFSET_PLACES
    others = np.delete(np.roll(heights, -top), np.arange(-7, 8))
    return ((share + 0.5) % 1 - 0.5) * eighth, others.max() / max(heights[top], 1e-9)


def grid_offset(frame_seconds, onset_strength, bpm: float, first: float) -> float | None:
    """Seconds from the nearest eighth of the grid to the music's attacks: negative when the grid is late.

    None when the song does not say: one place in the eighth must stand out (a shuffle can have two), and be the
    same in three quarters of the song."""
    times, onset = np.asarray(frame_seconds, dtype=float), np.asarray(onset_strength, dtype=float)
    eighth = 30 / bpm
    if len(times) < 16 or times[-1] - times[0] < 32 * eighth:
        return None
    onset = np.maximum(0, onset - np.median(onset))
    if onset.sum() <= 0:
        return None
    offset, rival = _attack_peak(times, onset, eighth, first)
    parts = [_attack_peak(*part, eighth, first)[0]
             for part in zip(np.array_split(times, 4), np.array_split(onset, 4))]
    apart = sorted(abs((part - offset + eighth / 2) % eighth - eighth / 2) for part in parts)
    return float(offset) if rival <= 0.85 and apart[2] <= 0.1 * eighth else None


def beat_grid(tempo: list[tuple[Fraction, float]], first: float, duration: float) -> dict:
    if not isfinite(first) or not isfinite(duration) or duration <= 0:
        raise ValueError("expected a finite offset and positive audio duration")
    if not tempo or tempo[0][0] != 0:
        raise ValueError("tempo map must start at beat zero")
    changes = np.array([float(beat) for beat, _ in tempo])
    bpms = np.array([bpm for _, bpm in tempo])
    if (not np.isfinite(changes).all() or not np.isfinite(bpms).all()
            or np.any(bpms <= 0) or np.any(np.diff(changes) <= 0)):
        raise ValueError("tempo map must be increasing with finite positive BPM values")
    markers = np.r_[first, first + np.cumsum(np.diff(changes) * 60 / bpms[:-1])]
    segments = np.maximum(0, np.searchsorted(markers, [0, duration], side="right") - 1)
    start, end = changes[segments] + (
        np.array([0, duration]) - markers[segments]
    ) * bpms[segments] / 60
    numbers = np.arange(max(0, ceil(start - 1e-9)), max(0, ceil(end + 1e-9)), dtype=np.int64)
    segments = np.searchsorted(changes, numbers, side="right") - 1
    seconds = markers[segments] + (numbers - changes[segments]) * 60 / bpms[segments]
    inside = (seconds >= -1e-9) & (seconds < duration)
    return {
        "beat_numbers": numbers[inside],
        "beat_seconds": np.maximum(0, seconds[inside]),
        "downbeat": numbers[inside] % BEATS_PER_BAR == 0,
        "tempo_seconds": markers,
        "tempo_bpms": bpms,
    }

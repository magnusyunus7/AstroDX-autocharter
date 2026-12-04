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

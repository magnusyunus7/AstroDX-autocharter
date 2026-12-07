"""Build timing candidates on the audio timeline and label chart moments."""

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from astrodx.chart.maidata import read_maidata

from .density import REFERENCE_LEVEL, break_density

GRID = 48
DIVISIONS = (4, 6, 8, 12, 16, 24)
GRID_TICKS = np.array(sorted({n * (GRID // d) for d in DIVISIONS for n in range(d)}))
LABEL_TOLERANCE = 0.025
LEVEL_COLUMN = -2
ATTACK_COLUMN = -1
SPECTRAL_BANDS = ((0, 12), (12, 28), (28, 48), (48, 80))
FEATURE_LAGS = (-0.12, -0.04, 0, 0.04, 0.12)


@dataclass(frozen=True)
class CandidateGrid:
    beats: np.ndarray
    seconds: np.ndarray
    bars: np.ndarray
    onset: np.ndarray
    features: np.ndarray
    structure: np.ndarray
    density_scale: np.ndarray | None = None
    reference_density: np.ndarray | None = None
    tempo_bpm: np.ndarray | None = None


@dataclass(frozen=True)
class TimingExample:
    song: str
    group: str
    level: float
    grid: CandidateGrid
    truth: np.ndarray
    labels: np.ndarray
    bar_counts: np.ndarray


def parse_level(text: str) -> float:
    text = text.strip()
    if not text:
        raise ValueError("missing chart level")
    level = float(text.rstrip("+")) + (0.5 if text.endswith("+") else 0.0)
    if not np.isfinite(level) or level <= 0:
        raise ValueError("level must be positive and finite")
    return level


def read_reference(path: Path, slot: int) -> tuple[str, float, float, list, np.ndarray]:
    document = read_maidata(path.read_text(encoding="utf-8-sig"))
    difficulty = next((item for item in document.difficulties if item.slot == slot), None)
    if difficulty is None:
        raise ValueError(f"maidata has no difficulty in slot {slot}")
    timed = document.parse(difficulty)
    if not timed.chart.notes:
        raise ValueError("reference chart is empty")
    moments = sorted(set(note.beat for note in timed.chart.notes))
    first = timed.first if timed.first is not None else 0.0
    return document.title, parse_level(difficulty.level), first, timed.chart.tempo, np.array([
        timed.audio_seconds(beat) for beat in moments
    ])


def _timeline(tempo, first: float, duration: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project sub-beat candidates through the original tempo segments."""
    changes = np.array([float(beat) for beat, _ in tempo])
    bpm = np.array([rate for _, rate in tempo])
    rates = bpm / 60
    marks = np.r_[first, first + np.cumsum(np.diff(changes) / rates[:-1])]
    segment = np.maximum(0, np.searchsorted(marks, [0.0, duration], side="right") - 1)
    first_beat, last_beat = changes[segment] + (np.array([0.0, duration]) - marks[segment]) * rates[segment]
    whole = np.arange(max(0, int(np.floor(first_beat))), max(0, int(np.ceil(last_beat))), dtype=np.int64)
    ticks = (whole[:, None] * GRID + GRID_TICKS).ravel()
    marker_ticks = [beat * GRID for (beat, _), time in zip(tempo, marks, strict=True) if 0 <= time < duration]
    exact_markers = [int(tick) for tick in marker_ticks if tick.denominator == 1]
    if exact_markers:
        ticks = np.union1d(ticks, exact_markers)
    beats = ticks / GRID
    segment = np.searchsorted(changes, beats, side="right") - 1
    times = marks[segment] + (beats - changes[segment]) / rates[segment]
    valid = (times >= 0) & (times < duration)
    return ticks[valid], times[valid], bpm[segment[valid]]


def _interpolate(times, frames, matrix) -> np.ndarray:
    return np.column_stack([np.interp(times, frames, column) for column in matrix.T])


def candidate_grid(arrays, metadata: dict, level: float) -> CandidateGrid:
    """Create common straight and triplet candidates plus centered audio context."""
    identity = metadata["identity"]
    duration = metadata["duration_seconds"]
    tempo = [(Fraction(beat), bpm) for beat, bpm in identity["tempo_map"]]
    ticks, seconds, bpm = _timeline(tempo, identity["first_seconds"], duration)
    frames = arrays["frame_seconds"]
    onset = arrays["onset_strength"]
    onset = np.maximum.reduce([
        np.interp(seconds + lag, frames, onset) for lag in (-0.016, -0.008, 0, 0.008)
    ])
    energies = np.column_stack(
        [arrays["rms"], arrays["onset_strength"],
         *(arrays["log_mel"][:, lo:hi].mean(axis=1) for lo, hi in SPECTRAL_BANDS)]
    )
    scale = np.maximum(np.quantile(energies, 0.9, axis=0), 1e-6)
    energies = np.log1p(energies / scale)
    local = np.column_stack([_interpolate(seconds + lag, frames, energies) for lag in FEATURE_LAGS])
    phase = ticks % GRID
    bar_phase = ticks % (4 * GRID)
    subdivisions = np.column_stack([
        phase == 0, bar_phase == 0, *(phase % (GRID // d) == 0 for d in DIVISIONS),
        np.sin(2 * np.pi * bar_phase / (4 * GRID)), np.cos(2 * np.pi * bar_phase / (4 * GRID)),
        np.full(len(ticks), level - REFERENCE_LEVEL), seconds / duration,

    ])
    onset_feature = np.log1p(onset / max(float(np.quantile(arrays["onset_strength"], 0.9)), 1e-6))
    structure = subdivisions.astype(np.float32)
    features = np.column_stack((local, structure, onset_feature)).astype(np.float32)
    bass = np.sqrt(np.expm1(arrays["log_mel"][:, :7])).mean(axis=1)
    reference = break_density(frames, arrays["rms"], bass)
    frame_density = break_density(frames, arrays["rms"], bass, arrays["onset_strength"])
    frame_at = np.clip(np.searchsorted(frames, seconds, side="right") - 1, 0, len(frames) - 1)
    return CandidateGrid(ticks / GRID, seconds, ticks // (4 * GRID), onset, features, structure,
                         frame_density[frame_at], reference[frame_at], bpm)


def difficulty_grid(grid: CandidateGrid, level: float, *, reference_quiet=True) -> CandidateGrid:
    """Set the level feature, keeping the reference value in quiet passages by default."""
    values = np.full(len(grid.seconds), level - REFERENCE_LEVEL, dtype=np.float32)
    if reference_quiet and grid.density_scale is not None:
        values[grid.density_scale < 1.0] = 0
    structure = grid.structure.copy()
    features = grid.features.copy()
    structure[:, LEVEL_COLUMN] = values
    features[:, LEVEL_COLUMN - 1] = values
    return replace(grid, structure=structure, features=features)


def label_candidates(grid: CandidateGrid, truth: np.ndarray) -> np.ndarray:
    """Assign nearby reference moments to distinct candidates, closest first."""
    labels = np.zeros(len(grid.seconds), dtype=np.float32)
    left = np.searchsorted(grid.seconds, truth - LABEL_TOLERANCE, side="left")
    right = np.searchsorted(grid.seconds, truth + LABEL_TOLERANCE, side="right")
    matches = sorted(
        (abs(grid.seconds[n] - time), k, n)
        for k, (time, a, b) in enumerate(zip(truth, left, right))
        for n in range(a, b)
    )
    used = set()
    for _, k, n in matches:
        if k not in used and not labels[n]:
            labels[n] = 1
            used.add(k)
    return labels


def count_reference_bars(truth, tempo, first: float, bars: np.ndarray) -> np.ndarray:
    changes = np.array([float(beat) for beat, _ in tempo])
    rates = np.array([bpm for _, bpm in tempo]) / 60
    marks = np.r_[first, first + np.cumsum(np.diff(changes) / rates[:-1])]
    segments = np.maximum(0, np.searchsorted(marks, truth, side="right") - 1)
    beats = changes[segments] + (truth - marks[segments]) * rates[segments]
    counts = np.floor((beats + 1e-8) / 4).astype(np.int64)
    ids, occurrences = np.unique(counts, return_counts=True)
    by_bar = dict(zip(ids, occurrences))
    return np.array([by_bar.get(bar, 0) for bar in bars])

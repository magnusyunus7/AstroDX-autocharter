"""Choose timing from audio attacks and the confirmed beat grid."""

import numpy as np

from .data import ATTACK_COLUMN, GRID
from .density import REFERENCE_LEVEL
from .model import rank_slow_attacks


def audio_rule_timing(grid, level=REFERENCE_LEVEL):
    """Score reference-level hits before the active-passage difficulty step."""
    if not len(grid.seconds):
        return np.array([]), np.array([])
    ticks = np.rint(grid.beats * GRID).astype(int)
    _, beat_ids = np.unique(ticks // GRID, return_inverse=True)
    phase = ticks % GRID

    attacks = grid.features[:, ATTACK_COLUMN]
    scale = max(0.01, float(np.quantile(attacks, 0.9)))
    strength = np.clip(attacks / scale, 0, 1.35)
    meter = (0.48 * (phase % (GRID // 3) == 0)
             + 0.40 * (phase % (GRID // 4) == 0)
             + 0.23 * (phase % (GRID // 2) == 0))
    ranking = rank_slow_attacks(grid, 0.38 * strength + 0.62 * meter)

    # Bound the pace in both beat and real time so tempo changes cannot
    # make the same difficulty suddenly require twice as many hits.
    steps = max(0, min(5, level - 10))
    hits_per_beat = 1.25 + 0.45 * steps
    hits_per_second = 3.0 + 0.65 * steps
    target = np.minimum(hits_per_beat, hits_per_second * 60 / grid.tempo_bpm)
    peak = np.zeros(beat_ids[-1] + 1)
    np.maximum.at(peak, beat_ids, strength)
    target *= 0.54 + 0.46 * np.minimum(1, peak[beat_ids])

    weights = 0.17 + 0.83 * np.minimum(1, ranking) ** 2
    by_beat = np.bincount(beat_ids, weights=weights)[beat_ids]
    return np.minimum(1, weights * target / by_beat), ranking

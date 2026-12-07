"""Choose timing from audio attacks and the confirmed beat grid."""

from dataclasses import replace

import numpy as np

from .data import ATTACK_COLUMN, GRID
from .density import REFERENCE_LEVEL
from .model import rank_slow_attacks


def _slower_pulse_offsets(ticks, bpm, attacks):
    """Find the downbeat shift in doubled triplet grids, or -1 for ordinary pacing."""
    offsets = np.full(len(ticks), -1, dtype=int)
    changes = np.r_[0, np.flatnonzero(bpm[1:] != bpm[:-1]) + 1, len(ticks)]
    for start, end in zip(changes, changes[1:]):
        if not 90 <= bpm[start] <= 125:
            continue
        segment = slice(start, end)
        beats, phase = np.divmod(ticks[segment], GRID)
        onset = attacks[segment]
        blocks = np.r_[0, np.flatnonzero(np.diff(beats // 16)) + 1, len(beats)]
        evidence = []
        for left, right in zip(blocks, blocks[1:]):
            positions = phase[left:right]
            whole = positions == 0
            if np.count_nonzero(whole) < 12:
                continue
            samples = onset[left:right]
            triplets = samples[np.isin(positions, (GRID // 3, 2 * GRID // 3))]
            straight = samples[np.isin(positions, (GRID // 4, GRID // 2, 3 * GRID // 4))]
            even = beats[left:right][whole] % 2 == 0
            pulses = samples[whole]
            if len(triplets) and len(straight) and np.any(even) and not np.all(even):
                triplet = float(triplets.mean())
                even_attack, odd_attack = pulses[even].mean(), pulses[~even].mean()
                evidence.append((triplet >= max(0.35, 1.25 * straight.mean()),
                                 even_attack, odd_attack))
        # Require sustained triplets and a consistently stronger alternate beat.
        if len(evidence) < 3:
            continue
        votes, even, odd = np.asarray(evidence).T
        even, odd = np.median(even), np.median(odd)
        if votes.mean() >= 0.70 and max(even, odd) >= 1.18 * max(0.01, min(even, odd)):
            offsets[segment] = 0 if even > odd else GRID
    return offsets


def doubled_pulse_starts(grid):
    """Return chart beats on the supported slower downbeat grid."""
    ticks = np.rint(grid.beats * GRID).astype(int)
    if not len(ticks):
        return frozenset()
    offsets = _slower_pulse_offsets(ticks, grid.tempo_bpm, grid.features[:, ATTACK_COLUMN])
    paired = (offsets >= 0) & ((ticks - offsets) % (2 * GRID) == 0)
    return frozenset(int(tick // GRID) for tick in ticks[paired])


def _faster_binary_pulse(ticks, bpm, onset):
    """Find long half-tempo sections with a sustained attack on both halves of the beat."""
    supported = np.zeros(len(ticks), dtype=bool)
    reference = max(1e-6, float(np.quantile(onset, 0.9)))
    changes = np.r_[0, np.flatnonzero(bpm[1:] != bpm[:-1]) + 1, len(ticks)]
    for start, end in zip(changes, changes[1:]):
        if not 74 <= bpm[start] < 90:
            continue
        attacks = onset[start:end]
        if np.ptp(attacks) <= 0.10 * reference:
            continue
        beats, phase = np.divmod(ticks[start:end], GRID)
        blocks = np.r_[0, np.flatnonzero(np.diff(beats // 16)) + 1, len(beats)]
        evidence = []
        for left, right in zip(blocks, blocks[1:]):
            positions = phase[left:right]
            samples = attacks[left:right]
            whole = samples[positions == 0]
            half = samples[positions == GRID // 2]
            if min(len(whole), len(half)) < 12:
                continue
            pulse, offbeat = whole.mean(), half.mean()
            evidence.append(min(pulse, offbeat) >= max(0.64 * reference, 0.82 * max(pulse, offbeat)))
        if len(evidence) >= 3 and np.mean(evidence) >= 0.70:
            supported[start:end] = True
    return supported


def audio_rule_timing(grid, level=REFERENCE_LEVEL):
    """Score reference-level hits before the active-passage difficulty step."""
    if not len(grid.seconds):
        return np.array([]), np.array([])
    ticks = np.rint(grid.beats * GRID).astype(int)
    _, beat_ids = np.unique(ticks // GRID, return_inverse=True)
    attacks = grid.features[:, ATTACK_COLUMN]
    offsets = _slower_pulse_offsets(ticks, grid.tempo_bpm, attacks)
    slower = offsets >= 0
    faster = _faster_binary_pulse(ticks, grid.tempo_bpm, grid.onset)
    subdivisions = np.where(faster, 2, 1)
    stretch = np.where(slower, 2, 1)
    phase = ticks * subdivisions - np.maximum(0, offsets)

    scale = max(0.01, float(np.quantile(attacks, 0.9)))
    strength = np.clip(attacks / scale, 0, 1.35)
    meter = (0.48 * (phase % (stretch * (GRID // 3)) == 0)
             + 0.40 * (phase % (stretch * (GRID // 4)) == 0)
             + 0.23 * (phase % (stretch * (GRID // 2)) == 0))
    pacing_bpm = grid.tempo_bpm * subdivisions / stretch
    ranking_grid = replace(grid, tempo_bpm=pacing_bpm) if np.any(slower | faster) else grid
    ranking = rank_slow_attacks(ranking_grid, 0.38 * strength + 0.62 * meter)

    # Bound the pace in both beat and real time so tempo changes cannot
    # make the same difficulty suddenly require twice as many hits.
    steps = max(0, min(5, level - 10))
    hits_per_beat = 1.25 + 0.45 * steps
    hits_per_second = 3.0 + 0.65 * steps
    target = np.minimum(hits_per_beat * subdivisions / stretch, hits_per_second * 60 / grid.tempo_bpm)
    peak = np.zeros(beat_ids[-1] + 1)
    np.maximum.at(peak, beat_ids, strength)
    target *= 0.54 + 0.46 * np.minimum(1, peak[beat_ids])

    weights = 0.17 + 0.83 * np.minimum(1, ranking) ** 2
    by_beat = np.bincount(beat_ids, weights=weights)[beat_ids]
    return np.minimum(1, weights * target / by_beat), ranking

"""Choose timing from audio attacks and the confirmed beat grid."""

from dataclasses import replace

import numpy as np

from .data import ATTACK_COLUMN, GRID
from .density import ACTIVE_DENSITY, REFERENCE_LEVEL
from .model import rank_slow_attacks

# Authored Master charts run long streams on the fastest binary subdivision
# that stays playable: sixteenths near 160-220 BPM, eighths near 300 BPM.
STREAM_GAP_SECONDS = (0.065, 0.115)
STREAM_LEVELS = (12.0, 13.5)
STREAM_QUANTILES = (0.7, 0.95)
STREAM_METER = 0.3
STREAM_GROWTH = 0.05
# Held-out songs gained when a trained model helped rank straight positions; it
# placed triplets poorly, so those keep the rule ranking.
GUIDE_WEIGHT = 0.2
STREAM_FLOOR = 0.6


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


def _stream_weights(ticks, bpm, strength, beat_ids, eligible, active):
    """Weight beats by how strongly the audio sustains the fastest playable binary subdivision."""
    weights = np.zeros(beat_ids[-1] + 1)
    step = np.zeros(len(ticks), dtype=int)
    low, high = STREAM_GAP_SECONDS
    for subdivision in (4, 2):
        gap = 60 / bpm / subdivision
        fits = eligible & (step == 0) & (gap >= low) & (gap <= high)
        step[fits] = GRID // subdivision
    phase = ticks % GRID
    spacing = np.maximum(step, 1)
    offbeat = (step > 0) & (phase % spacing == 0) & (phase % (2 * spacing) != 0)
    if not offbeat.any():
        return weights, step
    counts = np.bincount(beat_ids[offbeat], minlength=len(weights))
    sums = np.bincount(beat_ids[offbeat], weights=strength[offbeat], minlength=len(weights))
    valid = counts > 0
    evidence = sums[valid] / counts[valid]
    lively = np.zeros(len(weights), dtype=bool)
    lively[beat_ids[active]] = True
    reference = sums[valid & lively] / counts[valid & lively] if np.any(valid & lively) else evidence
    floor, ceiling = np.quantile(reference, STREAM_QUANTILES)
    weights[valid] = np.clip((evidence - floor) / max(1e-6, ceiling - floor), 0, 1)
    return weights, step


def audio_rule_timing(grid, level=REFERENCE_LEVEL, *, stream_level=None):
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
    active = np.ones(len(ticks), dtype=bool) if grid.density_scale is None else grid.density_scale >= ACTIVE_DENSITY
    stream = np.zeros(len(ticks))
    stream_step = np.zeros(len(ticks), dtype=int)
    if stream_level is not None:
        lowest, full = STREAM_LEVELS
        scale = min(1.0, max(0.0, (stream_level - lowest) / (full - lowest)))
        if scale > 0:
            beat_weights, stream_step = _stream_weights(ticks, grid.tempo_bpm, strength, beat_ids,
                                                        ~slower & ~faster, active)
            stream = scale * beat_weights[beat_ids]
            # Sustained fast attacks favor an even run over scattered triplet positions.
            meter += STREAM_METER * stream * ((stream_step > 0) & (ticks % np.maximum(stream_step, 1) == 0))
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
    run = np.where(stream_step > 0, GRID / np.maximum(stream_step, 1), 0)
    extra = stream * np.maximum(0, run - target)
    if np.any(extra):
        # Streams take hits from calmer active beats so the song keeps room to breathe.
        share = 1 / np.bincount(beat_ids)[beat_ids]
        calm = target * (1 - stream) * active
        excess = (extra * share).sum() - STREAM_GROWTH * (target * share * active).sum()
        relief = min(1 - STREAM_FLOOR, max(0.0, excess) / max(1e-9, (calm * share).sum()))
        target = target + extra - relief * calm

    weights = 0.17 + 0.83 * np.minimum(1, ranking) ** 2
    by_beat = np.bincount(beat_ids, weights=weights)[beat_ids]
    return np.minimum(1, weights * target / by_beat), ranking


def guided_ranking(grid, ranking, probabilities):
    """Blend trained hit probabilities into the rule ranking on straight subdivisions."""
    straight = np.rint(grid.beats * GRID).astype(int) % (GRID // 4) == 0
    rules = ranking / max(1e-6, float(np.quantile(ranking, 0.95)))
    learned = probabilities / max(1e-6, float(np.quantile(probabilities, 0.95)))
    return np.where(straight, (1 - GUIDE_WEIGHT) * rules + GUIDE_WEIGHT * learned, rules)

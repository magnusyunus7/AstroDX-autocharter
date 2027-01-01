"""Small temporal classifier, shared budget baseline, and held-out metrics."""

from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from astrodx.where.rules import CONTACT, EPSILON

from .data import ATTACK_COLUMN, GRID, difficulty_grid
from .density import ACTIVE_DENSITY, REFERENCE_LEVEL, _moving_mean, difficulty_settings

ITERATIONS = 180
PENALTY = 0.015
MODEL_VERSION = 1
SLOW_TEMPO_BPM = 90
SLOW_ATTACK_WEIGHT = 0.25


def _sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -35, 35)))


def fit(examples, *, structure_only: bool = False) -> dict:
    if not examples:
        raise ValueError("no training songs")
    inputs = np.concatenate([example.grid.structure if structure_only else example.grid.features for example in examples])
    labels = np.concatenate([example.labels for example in examples])
    if not labels.size or not labels.any() or labels.all():
        raise ValueError("training requires positive and negative candidate labels")
    mean = inputs.mean(axis=0)
    scale = np.maximum(inputs.std(axis=0), 1e-4)
    x = (inputs - mean) / scale
    weight = np.zeros(x.shape[1], dtype=np.float32)
    fraction = float(labels.mean())
    bias = float(np.log(fraction / (1 - fraction)))
    for _ in range(ITERATIONS):
        error = _sigmoid(x @ weight + bias) - labels
        weight -= 0.25 * (x.T @ error / len(labels) + PENALTY * weight)
        bias -= 0.25 * float(error.mean())
    model = {
        "version": MODEL_VERSION, "structure_only": structure_only,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weight.tolist(),
        "bias": bias,
        "training_song_groups": sorted({example.group for example in examples}),
        "training_level_range": [min(x.level for x in examples), max(x.level for x in examples)],
    }
    if not structure_only and model["training_level_range"][1] - model["training_level_range"][0] >= 2:
        step = _difficulty_step(examples, model)
        if step is not None:
            model["difficulty_step"] = step
    return model


def _difficulty_step(examples, model):
    rates = defaultdict(list)
    for example in examples:
        grid = example.grid
        scores = probabilities(grid, model)
        active = grid.density_scale >= 1 if grid.density_scale is not None else np.ones(len(scores), dtype=bool)
        real = example.labels[active].sum()
        expected = scores[active].sum()
        if real > 0 and expected > 0:
            rates[example.group].append((example.level, float(np.log(real / expected))))
    slopes = []
    for rates_for_song in rates.values():
        ratios = [(high - low) / (harder - easier) * 0.5
                  for (easier, low), (harder, high) in combinations(sorted(rates_for_song), 2)
                  if harder - easier >= 1.0]
        if ratios:
            slopes.append(np.median(ratios))
    if len(slopes) >= 3:
        return float(np.clip(np.exp(np.median(slopes)), 1.0, 1.17))
    return None


def probabilities(grid, model: dict) -> np.ndarray:
    if model.get("version") != MODEL_VERSION:
        raise ValueError("unsupported WHEN model version")
    mean, scale, weights = (np.asarray(model[name], dtype=np.float32) for name in ("mean", "scale", "weights"))
    features = grid.structure if model.get("structure_only") else grid.features
    return _sigmoid(((features - mean) / scale) @ weights + model["bias"])


def rank_slow_attacks(grid, scores):
    """Give attacks more influence where a slow beat leaves room between its subdivisions."""
    if grid.tempo_bpm is None or grid.density_scale is None:
        return scores
    eligible = (grid.tempo_bpm < SLOW_TEMPO_BPM) & (grid.density_scale >= ACTIVE_DENSITY)
    if not eligible.any():
        return scores
    attacks = grid.features[:, ATTACK_COLUMN]
    scale = max(0.01, float(np.quantile(attacks, 0.9)))
    salience = np.clip(attacks / scale, 0, 1.5)
    ranking = scores.copy()
    ranking[eligible] = (1 - SLOW_ATTACK_WEIGHT) * scores[eligible] + SLOW_ATTACK_WEIGHT * salience[eligible]
    return ranking + _triplet_attack_bonus(grid, salience, eligible)


def _triplet_attack_bonus(grid, salience, eligible):
    """Favor subdivisions in thirds where nearby audio supports them over half-beats."""
    ticks = np.rint(grid.beats * GRID).astype(int)
    beats, beat_index = np.unique(ticks // GRID, return_inverse=True)
    phase = ticks % GRID
    thirds = (GRID // 3, 2 * GRID // 3)
    accents = np.zeros((len(beats), 4))
    for column, position in enumerate((0, *thirds, GRID // 2)):
        matching = phase == position
        accents[beat_index[matching], column] = salience[matching]
    contrast = _moving_mean(accents[:, 1:3].mean(axis=1) - accents[:, 3], 1)[beat_index]
    triplet_strength = _moving_mean(accents[:, :3].mean(axis=1), 1)[beat_index]
    supported = eligible & np.isin(phase, thirds) & (contrast > 0.04) & (triplet_strength > 0.68)
    return np.where(supported, 0.28 * np.clip(2 * contrast, 0, 1), 0)


def bar_budget(grid, scores: np.ndarray, *, active_multiplier=1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Round cumulative expected event count so fractional density carries across bars."""
    bars, offsets = np.unique(grid.bars, return_index=True)
    if not len(offsets):
        return bars, offsets, np.array([], dtype=np.int64)
    density = grid.density_scale
    reference = grid.reference_density if grid.reference_density is not None else density
    weighted = scores if density is None else scores * density
    base = weighted if reference is density else scores * reference
    budgets = _paced_budgets(base, weighted, offsets)
    if active_multiplier != 1.0:
        change = np.minimum(1, scores * active_multiplier) - scores
        at_level = change if density is None else np.where(density >= 1.0, change, 0)
        at_reference = at_level if reference is density else np.where(reference >= 1.0, change, 0)
        budgets += _paced_budgets(at_reference, at_level, offsets)
    playable = np.diff(offsets, append=len(scores)) if density is None else np.add.reduceat(density > 0, offsets)
    return bars, offsets, np.clip(budgets, 0, playable)


def _paced_budgets(base, paced, offsets):
    # Keep fractional hits within the adjustment so thinning a rest cannot
    # change how the remaining bars round their baseline counts.
    budgets = _rounded_budgets(np.add.reduceat(base, offsets))
    if paced is not base:
        budgets += _rounded_budgets(np.add.reduceat(paced - base, offsets))
    return budgets


def _rounded_budgets(totals):
    cumulative = np.floor(np.cumsum(totals, dtype=np.float64) + 0.5).astype(np.int64)
    return np.diff(cumulative, prepend=0)


def select(grid, ranking: np.ndarray, offsets, budgets, *, reference_budgets=None) -> np.ndarray:
    if not len(offsets):
        return np.array([], dtype=np.int64)
    ends = np.r_[offsets[1:], len(grid.seconds)]
    if grid.density_scale is not None:
        with np.errstate(invalid="ignore"):      # positions ruled out at minus infinity, in a silent part
            ranking = np.where(grid.density_scale > 0, ranking * grid.density_scale, -np.inf)
    indices = []
    reference = budgets if reference_budgets is None else reference_budgets
    active = np.ones(len(ranking), dtype=bool) if grid.density_scale is None else grid.density_scale >= 1.0
    for start, end, count, original_count in zip(offsets, ends, budgets, reference, strict=True):
        local = start + np.argsort(-ranking[start:end], kind="stable")
        chosen = local[:original_count]
        if count != original_count:
            if count > original_count:
                remaining = local[original_count:]
                chosen = np.r_[chosen, remaining[active[remaining]][:count - original_count]]
            else:
                removed = chosen[active[chosen]][-(original_count - count):]
                chosen = chosen[~np.isin(chosen, removed)]
        indices.extend(chosen)
    return separate_contacts(grid, np.array(sorted(indices), dtype=np.int64), ranking, active, offsets, ends)


def separate_contacts(grid, indices, ranking, active, offsets, ends):
    """Move or drop hits where three would fall within the time of one contact."""
    if len(indices) >= 3 and np.any(grid.seconds[indices[2:]] - grid.seconds[indices[:-2]] < CONTACT - EPSILON):
        indices = _repair_contact_clusters(grid, indices, ranking, active, offsets, ends)
    return indices


def choose_scored_timing(grid, scores, priorities, active_multiplier):
    _, offsets, budgets = bar_budget(grid, scores, active_multiplier=active_multiplier)
    reference = bar_budget(grid, scores)[2] if active_multiplier != 1.0 else None
    return select(grid, priorities, offsets, budgets, reference_budgets=reference)


def keep_reference_quiet(grid, selected, model, feature_level):
    """Keep the reference difficulty's quiet hits in a calibrated timing plan."""
    if model is None or "difficulty_step" not in model or grid.density_scale is None:
        return selected
    reference_level, multiplier = difficulty_settings(REFERENCE_LEVEL, model)
    if feature_level == reference_level:
        return selected
    active = grid.density_scale >= 1.0
    if np.all(active):
        return selected
    reference = difficulty_grid(grid, reference_level)
    scores = probabilities(reference, model)
    ranking = scores if model.get("structure_only") else rank_slow_attacks(reference, scores)
    original = choose_scored_timing(reference, scores, ranking, multiplier)
    return keep_unedited_timing(grid.seconds, original, selected, active)


def _fits_contacts(seconds, kept, position, index):
    nearby = kept[max(0, position - 2):position] + [index] + kept[position:position + 2]
    return all(seconds[c] - seconds[a] >= CONTACT - EPSILON for a, c in zip(nearby, nearby[2:]))


def keep_unedited_timing(seconds, original, edited, in_range):
    """Keep the original hits outside edited ranges, including at shared bar boundaries."""
    protected = original[~in_range[original]]
    changes = edited[in_range[edited]]
    combined = np.sort(np.r_[protected, changes])
    if not np.any(seconds[combined[2:]] - seconds[combined[:-2]] < CONTACT - EPSILON):
        return combined
    kept = protected.tolist()
    for index in changes:
        position = bisect_left(kept, index)
        if _fits_contacts(seconds, kept, position, index):
            kept.insert(position, index)
    return np.asarray(kept, dtype=np.int64)


def _repair_contact_clusters(grid, indices, ranking, active, offsets, ends):
    """Replace hits that would make both hands unavailable for a third hit."""
    kept = []
    vacancies = Counter()
    seconds = grid.seconds
    for index in indices:
        kept.append(index)
        if len(kept) >= 3 and seconds[index] - seconds[kept[-3]] < CONTACT - EPSILON:
            # Keep quiet anchors when a difficulty increase crowds the first active hit.
            weakest = min(range(-3, 0), key=lambda i: (not active[kept[i]], ranking[kept[i]], -kept[i]))
            removed = kept.pop(weakest)
            vacancies[grid.bars[removed], active[removed]] += 1

    for start, stop in zip(offsets, ends, strict=True):
        bar = grid.bars[start]
        if not (vacancies[bar, False] or vacancies[bar, True]):
            continue
        for index in start + np.argsort(-ranking[start:stop], kind="stable"):
            key = (bar, active[index])
            if not vacancies[key] or not np.isfinite(ranking[index]):
                continue
            position = bisect_left(kept, index)
            if position < len(kept) and kept[position] == index:
                continue
            if not _fits_contacts(seconds, kept, position, index):
                continue
            kept.insert(position, index)
            vacancies[key] -= 1
            if not (vacancies[bar, False] or vacancies[bar, True]):
                break
    return np.asarray(kept, dtype=np.int64)


def matching_metrics(predicted, truth, tolerance: float = 0.05) -> dict:
    """Count one-to-one chronological matches within a stated time tolerance."""
    i = j = matched = 0
    while i < len(predicted) and j < len(truth):
        delta = predicted[i] - truth[j]
        if delta < -tolerance:
            i += 1
        elif delta > tolerance:
            j += 1
        else:
            matched += 1
            i += 1
            j += 1
    return {
        "matches": matched, "predicted": len(predicted), "reference": len(truth),
        "precision": matched / len(predicted) if len(predicted) else 0.0,
        "recall": matched / len(truth) if len(truth) else 0.0,
        "f1": 2 * matched / (len(predicted) + len(truth)) if len(predicted) + len(truth) else 0.0,
    }


def evaluate(examples, folds: int) -> tuple[dict, list]:
    groups = sorted({item.group for item in examples})
    if len(groups) < 3:
        raise ValueError("benchmark requires at least three distinct paired songs")
    folds = min(len(groups), folds)
    rows = []
    predictions = []
    for fold in range(folds):
        held_out = set(groups[fold::folds])
        training = [item for item in examples if item.group not in held_out]
        model = fit(training)
        structure_model = fit(training, structure_only=True)
        for item in examples:
            if item.group not in held_out:
                continue
            grid, multiplier, feature_level = item.grid, 1.0, None
            if "difficulty_step" in model:
                feature_level, multiplier = difficulty_settings(item.level, model)
                grid = difficulty_grid(grid, feature_level)
            scores = probabilities(grid, model)
            _, offsets, budgets = bar_budget(grid, scores, active_multiplier=multiplier)
            reference = bar_budget(grid, scores)[2] if multiplier != 1.0 else None
            ranking = rank_slow_attacks(grid, scores)
            selected = select(grid, ranking, offsets, budgets, reference_budgets=reference)
            selected = keep_reference_quiet(grid, selected, model, feature_level)
            actual_budgets = np.diff(np.searchsorted(selected, np.r_[offsets, len(grid.seconds)]))
            baseline = select(grid, grid.onset, offsets, actual_budgets)
            structure = select(grid, probabilities(grid, structure_model), offsets, actual_budgets)
            choices = {"learned": selected, "onset_same_budget": baseline, "grid_same_budget": structure}
            nearby = [ex for ex in training if abs(ex.level - item.level) <= 0.5] or training
            average_count = sum(ex.bar_counts.sum() for ex in nearby) / sum(len(ex.bar_counts) for ex in nearby)
            rows.append({
                "song": item.song, "split_group": item.group, "fold": fold + 1, "level": item.level,
                "reference_moments": len(item.truth), "labeled_candidates": int(item.labels.sum()),
                "density_mae_per_bar": float(np.mean(np.abs(actual_budgets - item.bar_counts))),
                "constant_density_mae_per_bar": float(np.mean(np.abs(round(average_count) - item.bar_counts))),
                "at_50ms": {name: matching_metrics(item.grid.seconds[ids], item.truth)
                            for name, ids in choices.items()},
                "at_25ms": {name: matching_metrics(item.grid.seconds[ids], item.truth, 0.025)
                            for name, ids in choices.items()},
            })
            predictions.append((item, model, choices))
    report = {
        "groups": len(groups), "folds": folds,
        "macro_f1": {
            window: {kind: float(np.mean([row[window][kind]["f1"] for row in rows]))
                     for kind in ("learned", "onset_same_budget", "grid_same_budget")}
            for window in ("at_50ms", "at_25ms")
        },
        "mean_density_mae_per_bar": float(np.mean([row["density_mae_per_bar"] for row in rows])),
        "constant_density_mae_per_bar": float(np.mean([row["constant_density_mae_per_bar"] for row in rows])),
        "songs": rows,
    }
    return report, predictions

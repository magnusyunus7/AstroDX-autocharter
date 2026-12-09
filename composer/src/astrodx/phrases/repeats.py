"""Find bars whose music repeats an earlier passage of the same song."""

import numpy as np

from .embed import normalized

# Four consecutive bars must each match the bars a fixed distance earlier this
# closely (cosine of song-standardized MERT bar vectors). On ten paired Master
# charts, bars found this way share 66% of their note positions in the official
# chart, against 37% for random bar pairs.
REPEAT_SIMILARITY = 0.5
REPEAT_WINDOW = 4
MIN_LAG_BARS = 8
BLOCK_BARS = 4


def repeated_bars(bars: np.ndarray, *, similarity=REPEAT_SIMILARITY, window=REPEAT_WINDOW,
                  min_lag=MIN_LAG_BARS) -> dict[int, tuple[int, float]]:
    """Map each repeated bar to the nearest earlier bar it repeats, with their similarity."""
    usable = np.linalg.norm(bars, axis=1) > 0
    if usable.sum() < window + min_lag:
        return {}
    rows = np.zeros_like(bars)
    rows[usable] = normalized(bars[usable])
    sim = rows @ rows.T
    count = len(bars)
    matches = {}
    for lag in range(min_lag, count - window + 1):
        diagonal = np.array([sim[i, i + lag] if usable[i] and usable[i + lag] else -1.0
                             for i in range(count - lag)])
        for i in range(len(diagonal) - window + 1):
            if diagonal[i:i + window].min() < similarity:
                continue
            for k in range(window):
                target = i + k + lag
                # The nearest earlier occurrence: a third chorus answers the second.
                if target not in matches or lag < target - matches[target][0]:
                    matches[target] = (i + k, float(diagonal[i + k]))
    return matches


def repeat_plan(bars: np.ndarray, **kwargs) -> list[dict]:
    """Blocks of up to four bars to copy, in target order, grouped into runs of one lag."""
    matches = repeated_bars(bars, **kwargs)
    plan = []
    run = -1
    previous = None
    for target in sorted(matches):
        source, score = matches[target]
        lag = target - source
        if previous is None or previous != (target - 1, lag):
            run += 1
            start = target
        previous = (target, lag)
        if (target - start) % BLOCK_BARS == 0:
            plan.append({"kind": "repeat", "target_bar": target, "source_bar": source, "bars": 1,
                         "run": run, "similarity": [score]})
        else:
            plan[-1]["bars"] += 1
            plan[-1]["similarity"].append(score)
    for item in plan:
        item["similarity"] = round(float(np.mean(item["similarity"])), 3)
    return [item for item in plan if item["bars"] >= 2]

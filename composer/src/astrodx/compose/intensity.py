"""How dense each bar of a song should be, learned from authored charts.

Two parts, both fitted on the charts of the phrase index and the MERT bar
vectors cached when it was built:

- the shape: each bar's notes per second relative to its chart's average, in
  log space, predicted from the bar's vector and its difference from the song's
  average vector (ridge regression), then stretched back to the spread authored
  charts have, since ridge predictions are flatter than the truth;
- the level: a chart's average notes per second from its level and tempo.

`python -m astrodx.compose.intensity INDEX --out data/intensity-model.npz`
trains it; `--exclude` keeps songs out for testing.
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from astrodx.chart.maidata import read_maidata
from astrodx.phrases.embed import BEATS_PER_BAR
from astrodx.phrases.index import AUDIO_NAMES, _bar_cache
from astrodx.when.data import parse_level

SMOOTH = 0.5                     # notes per second added before taking logs
RIDGE = 30.0
MODEL_VERSION = 1


def bar_density(chart, bars):
    """Notes per second in each four-beat bar of a chart."""
    counts = np.zeros(bars)
    for note in chart.notes:
        bar = int(note.beat // BEATS_PER_BAR)
        if 0 <= bar < bars:
            counts[bar] += 1
    seconds = np.array([BEATS_PER_BAR * 60 / chart.bpm_at(Fraction(BEATS_PER_BAR * bar)) for bar in range(bars)])
    return counts / seconds


def active_bars(density):
    """From the first bar with notes to the last."""
    noted = np.flatnonzero(density > 0)
    if not len(noted):
        return slice(0, 0)
    return slice(noted[0], noted[-1] + 1)


def features(bars):
    """Each bar's vector next to its difference from the song's average."""
    bars = np.asarray(bars, dtype=np.float32)
    return np.hstack([bars, bars - bars.mean(0, keepdims=True), np.ones((len(bars), 1), np.float32)])


def smooth(values, width=3):
    """A centred moving average: sections, not single bars."""
    if len(values) < width:
        return values
    padded = np.pad(values, width // 2, mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


class IntensityModel:
    def __init__(self, weights, mean, scale, stretch, level_fit):
        self.weights, self.mean, self.scale = weights, mean, scale
        self.stretch, self.level_fit = stretch, level_fit

    @classmethod
    def load(cls, path: Path):
        with np.load(path) as arrays:
            if int(arrays["version"]) != MODEL_VERSION:
                raise ValueError("retrain the intensity model with this version of the composer")
            return cls(arrays["weights"], arrays["mean"], arrays["scale"], float(arrays["stretch"]),
                       arrays["level_fit"])

    def shape(self, bars):
        """Each bar's density relative to the song's average, in log space (mean zero)."""
        x = (features(bars) - self.mean) / self.scale
        predicted = smooth(x @ self.weights) * self.stretch
        return predicted - predicted.mean()

    def average(self, level, bpm):
        """A chart's average notes per second at this level and tempo."""
        return float(np.exp(self.level_fit @ np.array([1.0, level, np.log(bpm)])) - SMOOTH)

    def targets(self, bars, level, bpm):
        """Notes per second each bar should have."""
        relative = self.shape(bars)
        base = np.log(self.average(level, bpm) + SMOOTH)
        return np.exp(base + relative) - SMOOTH


def _charts(entries, exclude):
    """(maidata, slot, level) for every chart in the index, minus excluded titles."""
    excluded = {title.casefold() for title in exclude}
    seen = {}
    for entry in entries:
        if entry["title"].casefold() in excluded:
            continue
        seen.setdefault((entry["maidata"], entry["slot"]), entry["level"])
    return seen


def training_rows(index: Path, snapshot: Path, exclude=(), log=print):
    """Yield (bar vectors, per-bar density, level, bpm) for each indexed chart with cached bars."""
    with np.load(index) as arrays:
        entries = json.loads(str(arrays["entries"]))["entries"]
    load = _bar_cache(snapshot, None)

    def missing(tempo, first):
        raise LookupError("bars not cached")
    documents = {}
    for (maidata, slot), level in _charts(entries, exclude).items():
        path = Path(maidata)
        audio = next((path.with_name(name) for name in AUDIO_NAMES if path.with_name(name).is_file()), None)
        if audio is None:
            continue
        try:
            if maidata not in documents:
                documents.clear()
                documents[maidata] = read_maidata(path.read_text(encoding="utf-8-sig"))
            document = documents[maidata]
            difficulty = next(item for item in document.difficulties if item.slot == slot)
            timed = document.parse(difficulty)
            bars = load(audio, timed.chart.tempo, timed.first or 0.0, missing)
        except (OSError, ValueError, LookupError, StopIteration):
            continue
        density = bar_density(timed.chart, len(bars))
        yield bars.astype(np.float16), density, level, timed.chart.bpm_at(Fraction(0))


def train(index: Path, snapshot: Path, out: Path, exclude=(), log=print):
    rows = list(training_rows(index, snapshot, exclude, log))
    if not rows:
        raise ValueError("no indexed chart has cached bar vectors")
    log(f"{len(rows)} charts")
    # Standardise features with the statistics of all bars.
    total = sum(len(bars) for bars, *_ in rows)
    first = np.zeros(features(rows[0][0][:1]).shape[1])
    second = np.zeros_like(first)
    for bars, *_ in rows:
        x = features(bars).astype(np.float64)
        first += x.sum(0)
        second += (x ** 2).sum(0)
    mean = first / total
    scale = np.sqrt(np.maximum(second / total - mean ** 2, 1e-8))
    mean[-1], scale[-1] = 0.0, 1.0
    gram = np.zeros((len(mean), len(mean)))
    moment = np.zeros(len(mean))
    targets, levels = [], []
    for bars, density, level, bpm in rows:
        active = active_bars(density)
        if active.stop - active.start < 8:
            continue
        y = np.log(density[active] + SMOOTH)
        targets.append(y - y.mean())
        levels.append((level, bpm, y.mean()))
        x = (features(bars)[active] - mean) / scale
        gram += x.T @ x
        moment += x.T @ (y - y.mean())
    penalty = RIDGE * np.eye(len(mean))
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(gram + penalty, moment)
    # Ridge predictions are flatter than authored charts: stretch them back.
    predicted = []
    for bars, density, *_ in rows:
        active = active_bars(density)
        if active.stop - active.start >= 8:
            p = smooth(((features(bars) - mean) / scale) @ weights)[active]
            predicted.append(p - p.mean())
    spread_true = np.concatenate([smooth(t) for t in targets]).std()
    spread_predicted = np.concatenate(predicted).std()
    stretch = float(spread_true / spread_predicted)
    design = np.array([[1.0, level, np.log(bpm)] for level, bpm, _ in levels])
    level_fit = np.linalg.lstsq(design, np.array([value for *_, value in levels]), rcond=None)[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, version=MODEL_VERSION, weights=weights.astype(np.float32), mean=mean.astype(np.float32),
             scale=scale.astype(np.float32), stretch=stretch, level_fit=level_fit)
    log(f"stretch {stretch:.2f}, level fit {np.round(level_fit, 3).tolist()}")
    return IntensityModel(weights, mean, scale, stretch, level_fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("index", type=Path)
    parser.add_argument("--snapshot", type=Path, default=Path("data/mert/MERT-v1-95M"))
    parser.add_argument("--out", type=Path, default=Path("data/intensity-model.npz"))
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    train(args.index, args.snapshot, args.out, args.exclude)


if __name__ == "__main__":
    main()

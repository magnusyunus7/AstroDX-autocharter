"""Arrangement correction to the density model, learned from official charts and Demucs stems.

The intensity model hears each bar as a whole (MERT vector, loudness bands).
In a song mastered loud throughout, the parts differ mainly in arrangement:
whether the kick is four-on-the-floor or half-time, how busy the snare and
hats are, whether the bass, vocals or lead are in. This model takes the
intensity model's per-bar shape and the stem measures (`stems.stem_bars`),
each against the song's own full level or average and against the four bars
before and after, and predicts official charts' per-bar density (log, relative
to the chart's mean) with a ridge regression. Its output replaces the shape:

    shape' = a * shape + w . stem_features

    python -m astrodx.compose.arrangement data/phrase-index.npz --base data/intensity-model.npz \\
        --out data/arrangement-model.npz [--exclude TITLE ...]
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from astrodx.chart.maidata import read_maidata
from astrodx.phrases.embed import bar_bounds
from astrodx.phrases.index import AUDIO_NAMES, _bar_cache

from .intensity import (SMOOTH, IntensityModel, _charts, active_bars, audio_bars, audio_frames, bar_density,
                        smooth)
from .stems import stem_bars, stem_frames

RIDGE = 20.0
CONTEXT = 4
VERSION = 1


def stem_features(rows):
    """Per bar: stem levels (dB below the song's full level, /10, floored) and onset rates against the song mean,
    each as is, against the bars before and against the bars after."""
    rows = np.asarray(rows, dtype=np.float64)
    levels, rates = rows[:, :4], rows[:, 4:]
    loud = levels.max(1)
    active = loud > loud.max() - 40
    if not active.any():
        active[:] = True
    levels = np.maximum(levels - np.percentile(levels[active], 85, axis=0), -30.0) / 10
    rates = rates - rates[active].mean(0)
    z = np.hstack([levels, rates])
    count = len(z)
    before = np.array([z[max(0, i - CONTEXT):i].mean(0) if i else z[0] for i in range(count)])
    after = np.array([z[i + 1:i + 1 + CONTEXT].mean(0) if i + 1 < count else z[-1] for i in range(count)])
    return np.hstack([z, z - before, z - after])


def _design(shape, stem_rows):
    return np.column_stack([shape, stem_features(stem_rows), np.ones(len(shape))])


class ArrangementModel:
    def __init__(self, weights, mean, scale):
        self.weights, self.mean, self.scale = weights, mean, scale

    @classmethod
    def load(cls, path: Path):
        with np.load(path) as arrays:
            if int(arrays["version"]) != VERSION:
                raise ValueError("retrain the arrangement model with this version of the composer")
            return cls(arrays["weights"], arrays["mean"], arrays["scale"])

    def shape(self, shape, stem_rows):
        """The intensity model's shape corrected for the arrangement (log space, mean zero)."""
        x = (_design(shape, stem_rows) - self.mean) / self.scale
        predicted = smooth(x @ self.weights)
        return predicted - predicted.mean()

    def targets(self, intensity: IntensityModel, shape, stem_rows, level, bpm):
        relative = self.shape(shape, stem_rows)
        base = np.log(intensity.average(level, bpm) + SMOOTH)
        return np.maximum(np.exp(base + relative) - SMOOTH, 0.0)


def song_rows(entries_or_cases, intensity: IntensityModel, snapshot: Path, stems_cache: Path, ffmpeg="ffmpeg",
              log=print):
    """(title, intensity shape, stem rows, official density) for charts whose stems are cached."""
    load = _bar_cache(snapshot, None)

    def missing(tempo, first):
        raise LookupError("bars not cached")
    from astrodx.phrases.embed import audio_digest
    documents = {}
    for maidata, slot, title in entries_or_cases:
        path = Path(maidata)
        audio = next((path.with_name(name) for name in AUDIO_NAMES if path.with_name(name).is_file()), None)
        if audio is None or not (stems_cache / f"{audio_digest(audio)}-stems.npy").is_file():
            continue
        try:
            if maidata not in documents:
                documents.clear()
                documents[maidata] = read_maidata(path.read_text(encoding="utf-8-sig"))
            difficulty = next(item for item in documents[maidata].difficulties if item.slot == slot)
            timed = documents[maidata].parse(difficulty)
            tempo, first = timed.chart.tempo, timed.first or 0.0
            bars = load(audio, tempo, first, missing)
            seconds, values = audio_frames(audio, ffmpeg, Path(snapshot).parent / "loudness")
            stem_seconds, stem_values = stem_frames(audio, ffmpeg, stems_cache)
        except (OSError, ValueError, LookupError, StopIteration, RuntimeError) as error:
            log(f"skip {path.parent.name}: {error}")
            continue
        bounds = bar_bounds(tempo, first, float(seconds[-1]) + 0.05)
        count = min(len(bars), len(bounds))
        if count < 16:
            continue
        loudness = audio_bars(seconds, values, bounds[:count], count)
        shape = intensity.shape(bars[:count], loudness)
        stems = stem_bars(stem_seconds, stem_values, bounds[:count])
        yield title, shape, stems, bar_density(timed.chart, count)


def _target(density):
    active = active_bars(density)
    y = np.log(density + SMOOTH)
    return active, y - y[active].mean()


def fit(rows, ridge=RIDGE):
    designs, targets = [], []
    for _, shape, stems, density in rows:
        active, y = _target(density)
        if active.stop - active.start < 8:
            continue
        designs.append(_design(shape, stems)[active])
        targets.append(smooth(y)[active])
    x = np.vstack(designs)
    mean, scale = x.mean(0), x.std(0) + 1e-9
    mean[-1], scale[-1] = 0.0, 1.0
    x = (x - mean) / scale
    penalty = ridge * np.eye(x.shape[1])
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ np.concatenate(targets))
    return ArrangementModel(weights, mean, scale)


def evaluate(model, rows):
    """Mean per-chart correlation of the base shape and the corrected shape with official density (3-bar smoothed)."""
    base, corrected = [], []
    for _, shape, stems, density in rows:
        active, y = _target(density)
        if active.stop - active.start < 8:
            continue
        truth = smooth(y)[active]
        base.append(np.corrcoef(shape[active], truth)[0, 1])
        corrected.append(np.corrcoef(model.shape(shape, stems)[active], truth)[0, 1])
    return float(np.nanmean(base)), float(np.nanmean(corrected)), len(base)


def index_charts(index: Path, exclude=()):
    with np.load(index) as arrays:
        entries = json.loads(str(arrays["entries"]))["entries"]
    titles = {(entry["maidata"], entry["slot"]): entry["title"] for entry in entries}
    return [(maidata, slot, titles[(maidata, slot)]) for (maidata, slot), level in _charts(entries, exclude).items()
            if float(level) >= 12]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("index", type=Path)
    parser.add_argument("--base", type=Path, default=Path("data/intensity-model.npz"))
    parser.add_argument("--out", type=Path, default=Path("data/arrangement-model.npz"))
    parser.add_argument("--snapshot", type=Path, default=Path("data/mert/MERT-v1-95M"))
    parser.add_argument("--stems", type=Path, default=Path("data/stems"))
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--ridge", type=float, default=RIDGE)
    args = parser.parse_args()
    intensity = IntensityModel.load(args.base)
    rows = list(song_rows(index_charts(args.index, args.exclude), intensity, args.snapshot, args.stems))
    songs = sorted({title for title, *_ in rows})
    print(f"{len(rows)} charts of {len(songs)} songs with stems")
    # hold out a fifth of the songs to check the correction before fitting on all of them
    held = set(songs[::5])
    model = fit([row for row in rows if row[0] not in held], args.ridge)
    base, corrected, count = evaluate(model, [row for row in rows if row[0] in held])
    print(f"held-out songs ({count} charts): per-bar r base {base:+.3f} -> with stems {corrected:+.3f}")
    model = fit(rows, args.ridge)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, version=VERSION, weights=model.weights, mean=model.mean, scale=model.scale)
    print(f"wrote {args.out}; weight on the base shape {model.weights[0]:+.3f}")


if __name__ == "__main__":
    main()

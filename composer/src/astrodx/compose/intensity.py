"""How dense each bar of a song should be, learned from authored charts.

Two parts, both fitted on the charts of the phrase index and the MERT bar
vectors cached when it was built:

- the shape: each bar's notes per second relative to its chart's average, in
  log space, predicted from the bar's vector and its difference from the song's
  average vector (ridge regression), then stretched back to the spread authored
  charts have, since ridge predictions are flatter than the truth;
- the level: a chart's average notes per second from its level and tempo.

Next to the MERT vectors, each bar carries how loud it is, how much bass,
mids, highs and spectral flux it has, each against the song's own average and
against the four bars before and after: a drop is loud against the build
before it even when it has fewer sharp onsets.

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
MODEL_VERSION = 2
AUDIO_RATE = 11025
AUDIO_HOP = 512
AUDIO_FFT = 2048
BANDS = ((0, 150), (150, 2000), (2000, AUDIO_RATE / 2))   # bass, mids, highs (Hz)
CONTEXT = 4                      # bars before and after a bar it is compared with
AUDIO_FEATURES = 15              # 5 measures x (song, before, after)


def audio_frames(audio: Path, ffmpeg="ffmpeg", cache_dir: Path | None = None):
    """Frame times and [loudness, bass, mids, highs, flux] in dB, cached per audio file."""
    from astrodx.dataset.alignment import decode_audio
    from astrodx.phrases.embed import audio_digest
    target = None
    if cache_dir is not None:
        target = Path(cache_dir) / f"{audio_digest(audio)}-loud.npy"
        if target.is_file():
            stored = np.load(target).astype(np.float32)
            return stored[:, 0], stored[:, 1:]
    samples = decode_audio(audio, ffmpeg, sample_rate=AUDIO_RATE).astype(np.float32)
    if len(samples) < AUDIO_FFT:
        samples = np.pad(samples, (0, AUDIO_FFT - len(samples)))
    count = 1 + (len(samples) - AUDIO_FFT) // AUDIO_HOP
    window = np.hanning(AUDIO_FFT).astype(np.float32)
    frequencies = np.fft.rfftfreq(AUDIO_FFT, 1 / AUDIO_RATE)
    rows, previous = [], None
    for chunk in range(0, count, 2048):
        starts = np.arange(chunk, min(count, chunk + 2048)) * AUDIO_HOP
        frames = np.stack([samples[start:start + AUDIO_FFT] for start in starts]) * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-10
        bands = [10 * np.log10(power[:, (frequencies >= low) & (frequencies < high)].sum(1)) for low, high in BANDS]
        loud = 10 * np.log10(power.sum(1))
        magnitude = np.log(power)
        before = np.vstack([magnitude[:1] if previous is None else previous, magnitude[:-1]])
        flux = np.maximum(magnitude - before, 0).mean(1)
        previous = magnitude[-1:]
        rows.append(np.column_stack([loud, *bands, flux]))
    values = np.vstack(rows).astype(np.float32)
    seconds = (np.arange(len(values)) * AUDIO_HOP + AUDIO_FFT / 2) / AUDIO_RATE
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, np.column_stack([seconds, values]).astype(np.float32))
    return seconds.astype(np.float32), values


def audio_bars(seconds, values, bounds, count):
    """Per-bar loudness measures against the song, the bars before and the bars after."""
    from astrodx.phrases.embed import bar_vectors
    per_bar = bar_vectors(np.asarray(seconds), np.asarray(values), bounds)
    if len(per_bar) < count:
        per_bar = np.vstack([per_bar, np.repeat(per_bar[-1:] if len(per_bar) else np.zeros((1, 5)),
                                                count - len(per_bar), axis=0)])
    per_bar = per_bar[:count]
    filled = per_bar.any(1)
    reference = per_bar[filled] if filled.any() else per_bar
    z = (per_bar - np.median(reference, 0)) / (reference.std(0) + 1e-6)
    z[~filled] = z[filled].min(0) if filled.any() else 0
    before = np.array([z[max(0, i - CONTEXT):i].mean(0) if i else z[0] for i in range(count)])
    after = np.array([z[i + 1:i + 1 + CONTEXT].mean(0) if i + 1 < count else z[-1] for i in range(count)])
    return np.hstack([z, z - before, z - after]).astype(np.float32)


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


def features(bars, loudness):
    """Each bar's vector, its difference from the song's average, and its loudness measures."""
    bars = np.asarray(bars, dtype=np.float32)
    return np.hstack([bars, bars - bars.mean(0, keepdims=True), np.asarray(loudness, dtype=np.float32),
                      np.ones((len(bars), 1), np.float32)])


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

    def shape(self, bars, loudness):
        """Each bar's density relative to the song's average, in log space (mean zero)."""
        x = (features(bars, loudness) - self.mean) / self.scale
        predicted = smooth(x @ self.weights) * self.stretch
        return predicted - predicted.mean()

    def average(self, level, bpm):
        """A chart's average notes per second at this level and tempo."""
        return float(np.exp(self.level_fit @ np.array([1.0, level, np.log(bpm)])) - SMOOTH)

    def targets(self, bars, loudness, level, bpm):
        """Notes per second each bar should have."""
        relative = self.shape(bars, loudness)
        base = np.log(self.average(level, bpm) + SMOOTH)
        return np.maximum(np.exp(base + relative) - SMOOTH, 0.0)


def _charts(entries, exclude):
    """(maidata, slot, level) for every chart in the index, minus excluded titles."""
    excluded = {title.casefold() for title in exclude}
    seen = {}
    for entry in entries:
        if entry["title"].casefold() in excluded:
            continue
        seen.setdefault((entry["maidata"], entry["slot"]), entry["level"])
    return seen


def training_rows(index: Path, snapshot: Path, exclude=(), log=print, ffmpeg="ffmpeg"):
    """Yield (bar vectors, loudness measures, per-bar density, level, bpm) for each indexed chart."""
    with np.load(index) as arrays:
        entries = json.loads(str(arrays["entries"]))["entries"]
    load = _bar_cache(snapshot, None)

    def missing(tempo, first):
        raise LookupError("bars not cached")
    documents = {}
    count = 0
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
            seconds, values = audio_frames(audio, ffmpeg, Path(snapshot).parent / "loudness")
        except (OSError, ValueError, LookupError, StopIteration, RuntimeError) as error:
            log(f"skip {path.parent.name}: {error}")
            continue
        from astrodx.phrases.embed import bar_bounds
        loudness = audio_bars(seconds, values, bar_bounds(timed.chart.tempo, timed.first or 0.0,
                                                          float(seconds[-1]) + 0.05), len(bars))
        density = bar_density(timed.chart, len(bars))
        count += 1
        if count % 200 == 0:
            log(f"{count} charts")
        yield bars.astype(np.float16), loudness, density, level, timed.chart.bpm_at(Fraction(0))


def train(index: Path, snapshot: Path, out: Path, exclude=(), log=print, ffmpeg="ffmpeg"):
    rows = list(training_rows(index, snapshot, exclude, log, ffmpeg))
    if not rows:
        raise ValueError("no indexed chart has cached bar vectors")
    log(f"{len(rows)} charts")
    # Standardise features with the statistics of all bars.
    total = sum(len(bars) for bars, *_ in rows)
    first = np.zeros(features(rows[0][0][:1], rows[0][1][:1]).shape[1])
    second = np.zeros_like(first)
    for bars, loudness, *_ in rows:
        x = features(bars, loudness).astype(np.float64)
        first += x.sum(0)
        second += (x ** 2).sum(0)
    mean = first / total
    scale = np.sqrt(np.maximum(second / total - mean ** 2, 1e-8))
    mean[-1], scale[-1] = 0.0, 1.0
    gram = np.zeros((len(mean), len(mean)))
    moment = np.zeros(len(mean))
    targets, levels = [], []
    for bars, loudness, density, level, bpm in rows:
        active = active_bars(density)
        if active.stop - active.start < 8:
            continue
        y = np.log(density[active] + SMOOTH)
        targets.append(y - y.mean())
        levels.append((level, bpm, y.mean()))
        x = (features(bars, loudness)[active] - mean) / scale
        gram += x.T @ x
        moment += x.T @ (y - y.mean())
    penalty = RIDGE * np.eye(len(mean))
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(gram + penalty, moment)
    # Ridge predictions are flatter than authored charts: stretch them back.
    predicted = []
    for bars, loudness, density, *_ in rows:
        active = active_bars(density)
        if active.stop - active.start >= 8:
            p = smooth(((features(bars, loudness) - mean) / scale) @ weights)[active]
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

"""Find a song's hype passages from audio, learned from where osu! mappers turn kiai time on.

Mappers mark the passages a song peaks in (kiai). A model trained on those marks from a few hundred ranked maps
tells the analyzer which of its parts are peaks, and a part that gets busier into a peak becomes a build.
Mappers also leave editor bookmarks where sections start; a second model trained on those places the section
starts.

  python -m astrodx.compose.hype features data/osu/corpus data/osu/audio data/osu/features
  python -m astrodx.compose.hype train data/osu/features --sets data/osu/corpus --out data/hype-model.pkl
"""

import argparse
import pickle
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

GAP, SHORT = 2, 4            # marks: gaps of at most GAP bars are filled, runs shorter than SHORT bars dropped
PEAK_SHARE, HIGH_SHARE = 0.5, 0.2   # a part this much marked is a peak; a peak marked less than this is high
BUILD_BARS = (3, 18)         # a build is this long
CUTS = np.arange(0.05, 0.75, 0.05)
START_GAP = 3                # section starts are at least this many bars apart
TIER = {"build": "high", "intro": "mid", "outro": "mid"}


def bar_features(bars, measures, shape, targets, structure, pca):
    """One row per bar: loudness and density against the song's loud passages, what the structure models hear,
    the sound (MERT, reduced), likeness to the busiest bars, and all of it over the bars around."""
    count = min(len(bars), len(measures), len(shape), len(targets), len(structure))
    bars = np.asarray(bars[:count], np.float32)
    measures = np.asarray(measures[:count], float)
    active = measures[:, 0] > measures[:, 0].max() - 40
    relative = measures - np.percentile(measures[active] if active.any() else measures, 95, axis=0)
    shape = np.asarray(shape[:count], float)
    targets = np.asarray(targets[:count], float)
    sound = pca.transform(bars - bars.mean(0))
    busiest = bars[shape >= np.percentile(shape, 75)].mean(0)
    likeness = bars @ busiest / (np.linalg.norm(bars, axis=1) * np.linalg.norm(busiest) + 1e-9)
    base = np.column_stack([relative, shape - np.percentile(shape, 95), targets / max(1e-6, np.percentile(targets, 95)),
                            np.asarray(structure[:count], float), sound, likeness - likeness.max()])
    columns = [base]
    for width in (2, 4, 8):
        kernel = np.ones(2 * width + 1) / (2 * width + 1)
        columns.append(np.column_stack([np.convolve(np.pad(column, width, mode="edge"), kernel, "valid")
                                        for column in base[:, :8].T]))
    before = np.vstack([base[:1, :8]] * 8 + [base[:-8, :8]])
    after = np.vstack([base[8:, :8]] + [base[-1:, :8]] * 8)
    place = np.arange(count)
    columns += [base[:, :8] - before, after - base[:, :8], (place / max(1, count - 1))[:, None],
                np.minimum(place, 16)[:, None] / 16, np.minimum(count - 1 - place, 16)[:, None] / 16]
    return np.hstack(columns)


def smooth_marks(marked):
    """Marks as a mapper would leave them: short gaps filled, then short runs dropped."""
    marked = np.asarray(marked, bool).copy()

    def runs():
        found, start = [], 0
        while start < len(marked):
            end = start
            while end < len(marked) and marked[end] == marked[start]:
                end += 1
            found.append((bool(marked[start]), start, end))
            start = end
        return found
    for number, (value, start, end) in enumerate(runs()):
        if not value and number > 0 and end < len(marked) and end - start <= GAP:
            marked[start:end] = True
    for value, start, end in runs():
        if value and end - start < SHORT:
            marked[start:end] = False
    return marked


def _renamed(section, name, **changes):
    return {**section, **changes, "name": name, "tier": TIER.get(name, name)}


def name_with_marks(sections, marked):
    """Sections renamed by the marks: a part splits where marks start or end inside it; a mostly marked part is
    a peak (never the intro or outro) and a peak with hardly any marks is high."""
    count = min(len(marked), sections[-1]["end_bar"]) if sections else 0
    marked = np.asarray(marked[:count], bool)
    if not marked.any():
        return sections
    edges = [bar for bar in range(1, count) if marked[bar] != marked[bar - 1]]
    starts = [section["start_bar"] for section in sections]
    named = []
    for section in sections:
        first, last = section["start_bar"], min(section["end_bar"], count)
        cuts = [edge for edge in edges if first + 1 < edge < last - 1 and all(abs(edge - start) > 1 for start in starts)]
        pieces = []
        for start, end in zip([first, *cuts], [*cuts, last]):
            share = marked[start:end].mean() if end > start else 0.0
            name = section["name"]
            if share >= PEAK_SHARE and name not in ("intro", "outro"):
                name = "peak"
            elif name == "peak" and share < HIGH_SHARE:
                name = "high"
            end = max(end, section["end_bar"]) if end == last else end
            if pieces and pieces[-1]["name"] == name:        # a split that changes no name is no split
                pieces[-1]["end_bar"] = end
            else:
                pieces.append(_renamed(section, name, start_bar=start, end_bar=end))
        named += pieces
    return named


def rising_builds(sections, shape):
    """A low, mid or high part of 3 to 18 bars that gets busier into a peak is a build (not right after a
    build: that one already leads in)."""
    named = [dict(section) for section in sections]
    for number in range(len(named) - 1):
        section = named[number]
        if number and named[number - 1]["name"] == "build":
            continue
        values = np.asarray(shape[section["start_bar"]:section["end_bar"]], float)
        half = len(values) // 2
        if (named[number + 1]["name"] == "peak" and section["name"] in ("low", "mid", "high")
                and BUILD_BARS[0] <= len(values) <= BUILD_BARS[1] and values[half:].mean() >= values[:half].mean()):
            named[number] = _renamed(section, "build")
    return named


def pick_starts(chances, cut):
    """Bars that start a section: the likeliest first, each at least START_GAP bars from those already picked."""
    picked = []
    for bar in np.argsort(-np.asarray(chances), kind="stable"):
        if chances[bar] < cut:
            break
        if bar > 0 and all(abs(bar - other) >= START_GAP for other in picked):
            picked.append(int(bar))
    return sorted(picked)


def resegment(sections, starts):
    """The song cut at the given starts instead of the sections' own: each new part takes the name most of
    its bars had. The intro and the outro stay as they were."""
    count = sections[-1]["end_bar"]
    names = np.empty(count, dtype=object)
    for section in sections:
        names[section["start_bar"]:section["end_bar"]] = section["name"]
    kept = [section["start_bar"] for number, section in enumerate(sections)
            if number and (section["name"] == "outro" or sections[number - 1]["name"] == "intro")]
    starts = {bar for bar in starts if 0 < bar < count and names[bar] not in ("intro", "outro")
              and all(abs(bar - other) > 1 for other in kept)} | set(kept)
    edges = [0, *sorted(starts), count]
    parts = []
    for start, end in zip(edges, edges[1:]):
        found, counts = np.unique(names[start:end].astype(str), return_counts=True)
        name = str(found[counts.argmax()])
        parts.append({"start_bar": start, "end_bar": end, "name": name, "tier": TIER.get(name, name)})
    return parts


def joined(sections):
    """Neighbouring parts with one name as one section."""
    whole = []
    for section in sections:
        if whole and whole[-1]["name"] == section["name"]:
            whole[-1]["end_bar"] = section["end_bar"]
        else:
            whole.append(dict(section))
    return whole


class HypeModel:
    def __init__(self, classifier, pca, cut, starts=None, starts_cut=1.0):
        self.classifier, self.pca, self.cut = classifier, pca, float(cut)
        self.starts, self.starts_cut = starts, float(starts_cut)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump({"model": self.classifier, "pca": self.pca, "cut": self.cut, "starts": self.starts,
                         "starts_cut": self.starts_cut}, handle)

    @classmethod
    def load(cls, path: Path):
        with Path(path).open("rb") as handle:
            stored = pickle.load(handle)
        return cls(stored["model"], stored["pca"], stored["cut"], stored.get("starts"), stored.get("starts_cut", 1.0))

    def _rows(self, found):
        count = len(found["bars"])
        structure = found.get("structure")
        structure = np.zeros((count, 22)) if structure is None else structure
        return bar_features(found["bars"], found["measures"], found["shape"], found["targets"], structure, self.pca)

    def chances(self, found):
        """How likely each bar of an analysed song (sections.song_bars plus "structure") is hype."""
        return self.classifier.predict_proba(self._rows(found))[:, 1]

    def section_starts(self, found):
        """Bars a mapper would bookmark as section starts ([] without the starts model)."""
        if self.starts is None:
            return []
        return pick_starts(self.starts.predict_proba(self._rows(found))[:, 1], self.starts_cut)

    def marks(self, found):
        """Which bars are hype, as a mapper would mark them."""
        return smooth_marks(self.chances(found) >= self.cut)

    def sections(self, found, sections):
        """The analyzer's sections cut where the starts model places section starts, with peaks decided by the
        marks and rising parts before a peak as builds."""
        if self.starts is not None:
            sections = resegment(sections, self.section_starts(found))
        return joined(rising_builds(name_with_marks(sections, self.marks(found)), found["shape"]))


# ---- training data: ranked osu! maps ----

def parse_osu(text):
    """(info, timing lines (ms, beat ms, meter, is a tempo line, effects), hit times in seconds) of one .osu."""
    part, info, timing, hits = None, {}, [], []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            part = line[1:-1]
        elif not line or line.startswith("//"):
            continue
        elif part in ("General", "Metadata") and ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
        elif part == "TimingPoints":
            fields = line.split(",")
            if len(fields) >= 8:
                timing.append((float(fields[0]), float(fields[1]), int(fields[2]), int(fields[6]), int(fields[7])))
        elif part == "HitObjects":
            fields = line.split(",")
            if len(fields) >= 4:
                hits.append(float(fields[2]) / 1000)
    return info, sorted(timing), np.array(sorted(hits))


def bookmarks(path):
    """Every editor bookmark (seconds) of the difficulties in one .osz: where its mappers saw sections start."""
    found = set()
    archive = zipfile.ZipFile(path)
    for name in archive.namelist():
        if name.endswith(".osu"):
            for line in archive.read(name).decode("utf-8", "replace").splitlines():
                if line.startswith("Bookmarks:"):
                    found |= {float(value) / 1000 for value in line.split(":", 1)[1].split(",") if value.strip()}
    return sorted(found)


def bookmark_bars(marks, bounds):
    """Which bars start within 0.4 of a bar of a bookmark."""
    bounds = np.asarray(bounds, float)
    marked = np.zeros(len(bounds), bool)
    for mark in marks:
        bar = int(np.argmin(np.abs(bounds[:, 0] - mark)))
        if abs(bounds[bar, 0] - mark) < 0.4 * (bounds[bar, 1] - bounds[bar, 0]):
            marked[bar] = True
    return marked


def kiai_at(timing, seconds):
    """Whether kiai is on at each time: the last timing line at or before it decides."""
    times = np.array([line[0] / 1000 for line in timing])
    flags = np.array([line[4] & 1 for line in timing], bool)
    index = np.searchsorted(times, seconds, side="right") - 1
    return np.where(index >= 0, flags[np.maximum(index, 0)], False)


def osu_bars(tempo_lines, duration):
    """Bars from a map's tempo lines: each line starts a bar and bars of its meter follow until the next line.
    A piece shorter than half a bar before a line joins the bar before it."""
    bounds = []
    length = tempo_lines[0][1] * tempo_lines[0][2] / 1000
    start = tempo_lines[0][0] / 1000
    while start - length >= 0:
        start -= length
    marks = [(start, tempo_lines[0])] + [(line[0] / 1000, line) for line in tempo_lines[1:]]
    for number, (at, line) in enumerate(marks):
        last = number + 1 == len(marks)
        end = duration if last else marks[number + 1][0]
        length = line[1] * line[2] / 1000
        while at + length <= end + 1e-6:
            bounds.append((at, at + length))
            at += length
        if not last and end - at > 0.5 * length:
            bounds.append((at, end))
        elif not last and bounds and end - at > 1e-3:
            bounds[-1] = (bounds[-1][0], end)
    return [bound for bound in bounds if bound[1] <= duration + 1e-6]


def read_set(path):
    """One .osz: its difficulties on the most used audio file, tempo lines, tempo and audio bytes; or
    (None, why it is not usable)."""
    archive = zipfile.ZipFile(path)
    maps = []
    for name in archive.namelist():
        if name.endswith(".osu"):
            info, timing, hits = parse_osu(archive.read(name).decode("utf-8", "replace"))
            if info.get("AudioFilename") and len(hits) > 50:
                maps.append((info, timing, hits))
    if not maps:
        return None, "no playable difficulty"
    audio = Counter(item[0]["AudioFilename"] for item in maps).most_common(1)[0][0]
    maps = [item for item in maps if item[0]["AudioFilename"] == audio]
    tempo_lines = next((lines for lines in ([line for line in item[1] if line[3] == 1 and line[1] > 0]
                                            for item in maps) if lines), None)
    if not tempo_lines:
        return None, "no tempo"
    if any(line[2] not in (3, 4, 6, 7) for line in tempo_lines):
        return None, "odd meter"
    held = Counter()                     # the tempo that lasts longest is the song's
    for line, following in zip(tempo_lines, tempo_lines[1:] + [(tempo_lines[-1][0] + 600000,)]):
        held[round(60000 / line[1], 1)] += following[0] - line[0]
    bpm = held.most_common(1)[0][0]
    if not 100 <= bpm <= 300:
        return None, f"bpm {bpm:.0f}"
    if not any(line[4] & 1 for item in maps for line in item[1]):
        return None, "no kiai"
    try:
        data = archive.read(audio)
    except KeyError:
        return None, "audio missing"
    return {"maps": maps, "audio_name": audio, "audio": data, "bpm": bpm, "tempo_lines": tempo_lines,
            "title": f"{maps[0][0].get('Artist', '')} - {maps[0][0].get('Title', '')}"}, None


def extract(sets: Path, audio_folder: Path, out: Path, snapshot=Path("data/mert/MERT-v1-95M"),
            intensity=Path("data/intensity-model.npz"), ffmpeg="ffmpeg", log=print):
    """Write out/<set id>.npz (per-bar features and the share of difficulties with kiai on) for every .osz in
    sets not done yet; a set that cannot be used leaves out/<set id>.skip with the reason."""
    from astrodx.phrases.embed import bar_vectors, song_embeddings

    from .intensity import IntensityModel, audio_bars, audio_frames
    from .sections import song_structure
    from .structure import confident, structure_bars
    audio_folder.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    model = IntensityModel.load(intensity)
    for path in sorted(sets.glob("*.osz")):
        done, skipped = out / f"{path.stem}.npz", out / f"{path.stem}.skip"
        if done.exists() or skipped.exists():
            continue
        try:
            found, why = read_set(path)
            if found is None:
                skipped.write_text(why, encoding="utf-8")
                log(f"skip {path.stem} {why}")
                continue
            audio = audio_folder / f"{path.stem}{Path(found['audio_name']).suffix.lower() or '.mp3'}"
            if not audio.exists():
                audio.write_bytes(found["audio"])
            seconds, frames = song_embeddings(audio, snapshot, ffmpeg=ffmpeg)
            bounds = osu_bars(found["tempo_lines"], float(seconds[-1]) + 0.02)
            bars = bar_vectors(seconds, frames, bounds)
            frame_seconds, values = audio_frames(audio, ffmpeg, Path(snapshot).parent / "loudness")
            loudness = audio_bars(frame_seconds, values, bounds, len(bars))
            bounds = np.asarray(bounds[:len(bars)], float)
            heard = song_structure(audio, require_confident=False)
            kiai = np.mean([kiai_at(item[1], bounds.mean(1)) for item in found["maps"]], axis=0)
            np.savez_compressed(
                done, title=found["title"], bpm=found["bpm"], bounds=bounds, bars=bars.astype(np.float16),
                measures=bar_vectors(frame_seconds, values, bounds), shape=model.shape(bars, loudness),
                targets=model.targets(bars, loudness, 14.0, found["bpm"]),
                structure=structure_bars(heard, bounds) if heard is not None else np.zeros((len(bars), 22)),
                confident=heard is not None and confident(heard), kiai=kiai,
                bookmarks=bookmark_bars(bookmarks(path), bounds))
            log(f"ok {path.stem} {found['title'][:50]}: {len(bars)} bars, kiai on {np.mean(kiai > 0.5):.0%}")
        except Exception as error:      # one bad archive must not stop the run
            if "out of memory" in str(error).lower():
                raise
            skipped.write_text(f"error: {error}", encoding="utf-8")
            log(f"error {path.stem} {error}")


def load_songs(folder: Path, sets: Path | None = None):
    """Extracted songs. One measured before bookmarks were kept reads them from its .osz in sets."""
    songs = []
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as stored:
            song = {key: stored[key] for key in stored.files}
        if "bookmarks" not in song and sets is not None and (Path(sets) / f"{path.stem}.osz").is_file():
            song["bookmarks"] = bookmark_bars(bookmarks(Path(sets) / f"{path.stem}.osz"), song["bounds"])
        songs.append(song)
    return songs


def _held_out(rows, truth, fit):
    """Each song's bar chances from a model that never saw it (five folds by song)."""
    folds = np.arange(len(rows)) % 5
    likely = [None] * len(rows)
    for fold in range(5):
        model = fit(np.flatnonzero(folds != fold))
        for number in np.flatnonzero(folds == fold):
            likely[number] = model.predict_proba(rows[number])[:, 1]
    return likely


def train(songs, log=print):
    """A HypeModel from extracted songs. Hype is learned from songs whose mappers marked 5% to 80% of the bars
    (the rest say little), section starts from songs with at least 4 bookmarked bars; the cut-offs are chosen
    on held-out songs."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    hyped = [song for song in songs if 0.05 <= np.mean(song["kiai"] > 0.5) <= 0.8]
    pca = PCA(16, random_state=0).fit(np.vstack([song["bars"].astype(np.float32) - song["bars"].astype(np.float32).mean(0)
                                                 for song in hyped])[::4])

    def features(song):
        return bar_features(song["bars"], song["measures"], song["shape"], song["targets"], song["structure"], pca)

    def fitter(rows, truth):
        return lambda chosen: HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            random_state=0).fit(np.vstack([rows[n] for n in chosen]), np.concatenate([truth[n] for n in chosen]))
    rows = [features(song) for song in hyped]
    marks = [song["kiai"][:len(row)] > 0.5 for song, row in zip(hyped, rows)]
    fit = fitter(rows, marks)
    likely = _held_out(rows, marks, fit)
    log(f"hype: {len(hyped)} songs; held-out bar AUC {roc_auc_score(np.concatenate(marks), np.concatenate(likely)):.3f}")
    best = (-1.0, CUTS[0])
    for cut in CUTS:
        hit = false = missed = 0
        for chance, truth in zip(likely, marks):
            guess = smooth_marks(chance >= cut)
            hit += (guess & truth).sum()
            false += (guess & ~truth).sum()
            missed += (~guess & truth).sum()
        best = max(best, (2 * hit / max(1, 2 * hit + false + missed), cut))
    log(f"hype cut-off {best[1]:.2f}: held-out marked-bar F1 {best[0]:.3f}")
    model = HypeModel(fit(np.arange(len(hyped))), pca, best[1])
    marked = [song for song in songs if "bookmarks" in song and 4 <= song["bookmarks"].sum() <= len(song["bookmarks"]) / 3]
    if len(marked) < 20:
        log(f"section starts: only {len(marked)} songs with bookmarks, not learned")
        return model
    rows = [features(song) for song in marked]
    starts = [np.asarray(song["bookmarks"][:len(row)], bool) for song, row in zip(marked, rows)]
    fit = fitter(rows, starts)
    likely = _held_out(rows, starts, fit)
    best = None                          # the cut-off that picks as many starts as the mappers bookmarked
    for cut in CUTS:
        hit = picked = wanted = 0
        for chance, truth in zip(likely, starts):
            guess, real = pick_starts(chance, cut), np.flatnonzero(truth[1:]) + 1
            hit += sum(any(abs(bar - other) <= 1 for other in guess) for bar in real)
            picked += len(guess)
            wanted += len(real)
        if best is None or abs(picked / wanted - 1) < abs(best[0] - 1):
            best = (picked / wanted, cut, hit / wanted)
    log(f"section starts: {len(marked)} songs; cut-off {best[1]:.2f} finds {best[2]:.0%} of held-out bookmarks "
        f"within a bar, picking {best[0]:.2f} starts per bookmark")
    model.starts, model.starts_cut = fit(np.arange(len(marked))), float(best[1])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    features = commands.add_parser("features", help="measure every .osz in a folder")
    features.add_argument("sets", type=Path)
    features.add_argument("audio", type=Path, help="folder the maps' audio is extracted to")
    features.add_argument("out", type=Path)
    features.add_argument("--ffmpeg", default="ffmpeg")
    training = commands.add_parser("train", help="train the model on measured maps")
    training.add_argument("features", type=Path)
    training.add_argument("--sets", type=Path, help="the .osz folder, for bookmarks of songs measured without them")
    training.add_argument("--out", type=Path, default=Path("data/hype-model.pkl"))
    training.add_argument("--labels", type=Path, help="also report agreement with your labels in this folder")
    args = parser.parse_args()
    if args.command == "features":
        extract(args.sets, args.audio, args.out, ffmpeg=args.ffmpeg, log=lambda text: print(text, flush=True))
        return
    songs = load_songs(args.features, args.sets)
    if len(songs) < 20:
        sys.exit(f"only {len(songs)} usable songs in {args.features}")
    model = train(songs)
    if args.labels:
        from .intensity import IntensityModel
        from .section_labels import agreement, analyzer_sections, labelled_songs
        before, after, found_before, found_after, wanted = [], [], [], [], []
        for title, found, labels in labelled_songs(args.labels, IntensityModel.load(Path("data/intensity-model.npz")),
                                                   Path("data/mert/MERT-v1-95M")):
            sections = analyzer_sections(found)
            renamed = model.sections(found, sections)
            before.append(agreement(sections, labels))
            after.append(agreement(renamed, labels))
            yours = [bar for bar in range(1, len(labels)) if labels[bar] != labels[bar - 1] and labels[bar] is not None]
            for parts, tally in ((sections, found_before), (renamed, found_after)):
                tally.append(sum(any(abs(bar - part["start_bar"]) <= 1 for part in parts[1:]) for bar in yours))
            wanted.append(len(yours))
            print(f"  {title[:40]:40} analyzer {before[-1]:.0%}, with the osu! models {after[-1]:.0%}")
        if before:
            print(f"your {len(before)} songs: analyzer {np.mean(before):.1%}, with the osu! models {np.mean(after):.1%}; "
                  f"your section starts found {sum(found_before)} then {sum(found_after)} of {sum(wanted)}")
    model.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

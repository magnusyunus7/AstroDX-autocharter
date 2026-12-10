"""Section naming corrected by your own labels (made on the preview page with --serve).

The analyzer names a song's parts by rules and the hype model (hype.py). This learns, from the songs you have
labelled, how you would rename those parts: each bar is described by the name the rules gave it and how likely
the hype model finds it, a logistic regression learns the name you give such a bar, and each part takes the
name its bars vote for. Checked song by song (each named by a model that never saw it), it is saved only when
it agrees with you more than the rules do; it gains about three points per labelled song.

    python -m astrodx.compose.section_labels            # train from labels/sections, check song by song
    python -m astrodx.compose.sections song.mp3 ...     # uses data/section-model.pkl when it exists
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

from .intensity import IntensityModel
from .sections import LABELS, find_sections, find_sections_structured, load_labels, song_bars, song_structure
from .structure import confident, structure_bars

NAMES = ("intro", "break", "low", "mid", "build", "high", "peak", "outro")
TIER = {"build": "high", "intro": "mid", "outro": "mid"}
MIN_SONGS = 3


def _smooth(values, width):
    kernel = np.ones(2 * width + 1) / (2 * width + 1)
    return np.convolve(np.pad(values, width, mode="edge"), kernel, "valid")


def bar_features(sections, chances):
    """One row per bar: which name the rules gave it, and the hype model's chance for it (as it is, over the
    bars around, and against the song's most hyped bar)."""
    chances = np.asarray(chances, float)
    named = np.zeros((len(chances), len(NAMES)))
    for section in sections:
        named[section["start_bar"]:section["end_bar"], NAMES.index(section["name"])] = 1.0
    return np.column_stack([named, chances, _smooth(chances, 2), _smooth(chances, 4), chances / max(1e-6, chances.max())])


class SectionLabeller:
    def __init__(self, classifier, names):
        self.classifier, self.names = classifier, list(names)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"kind": "corrector", "classifier": self.classifier, "names": self.names}))

    @classmethod
    def load(cls, path: Path):
        """The saved corrector, or None for a file of the earlier kind (retrain to replace it)."""
        stored = pickle.loads(Path(path).read_bytes())
        return cls(stored["classifier"], stored["names"]) if stored.get("kind") == "corrector" else None

    def sections(self, sections, chances):
        """The given sections renamed as you would: each takes the name its bars find most likely."""
        scores = np.log(self.classifier.predict_proba(bar_features(sections, chances)) + 1e-6)
        renamed = []
        for section in sections:
            rows = scores[section["start_bar"]:section["end_bar"]]
            name = self.names[int(rows.mean(0).argmax())] if len(rows) else section["name"]
            renamed.append({**section, "name": name, "tier": TIER.get(name, name)})
        return renamed


def bar_labels(stored, count):
    labels = np.full(count, None, dtype=object)
    sections = sorted(stored["sections"], key=lambda item: item["start_bar"])
    for number, section in enumerate(sections):
        end = sections[number + 1]["start_bar"] if number + 1 < len(sections) else count
        labels[section["start_bar"]:end] = section["name"]
    return labels


def labelled_songs(folder, model, snapshot, ffmpeg="ffmpeg", log=print):
    for title, stored in load_labels(folder).items():
        audio = Path(stored.get("audio", ""))
        if not audio.is_file() or not stored["sections"]:
            log(f"skip {title}: audio not found or no sections")
            continue
        found = song_bars(audio, model, snapshot, stored["bpm"], stored["first"], ffmpeg=ffmpeg)
        if found["stems"] is None:
            raise RuntimeError("Demucs is needed to learn from labels (see README)")
        count = min(len(found["measures"]), stored["bar_count"])
        found = {key: (value[:count] if key in {"bars", "measures", "shape", "targets", "stems", "bounds"} else value)
                 for key, value in found.items()}
        frames = song_structure(audio, require_confident=False)
        found["structure"] = structure_bars(frames, found["bounds"]) if frames is not None else None
        found["confident"] = frames is not None and confident(frames)
        yield title, found, bar_labels(stored, count)


def analyzer_sections(found):
    """What the analyzer names without your labels: the structure models' sections when they recognise the
    song's form, else the rules."""
    if found.get("confident"):
        return find_sections_structured(found["measures"], found["structure"])[0]
    return find_sections(found["bars"], found["measures"], found["targets"], found["stems"])[0]


def rule_sections(found, hype):
    """(sections, per-bar hype chance) as the analyzer has them before your corrections."""
    sections = analyzer_sections(found)
    if hype is None:
        return sections, np.zeros(len(found["measures"]))
    return hype.sections(found, sections), hype.chances(found)


def fit(songs):
    """A SectionLabeller from [(sections, chances, labels)]."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = np.vstack([bar_features(sections, chances) for sections, chances, _ in songs])
    y = np.concatenate([labels for *_, labels in songs])
    known = y != None  # noqa: E711 (object array)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, class_weight="balanced", max_iter=3000))
    classifier.fit(x[known], y[known].astype(str))
    return SectionLabeller(classifier, classifier.classes_)


def agreement(sections, labels):
    named = bar_labels({"sections": sections}, len(labels))
    known = labels != None  # noqa: E711
    return float((named[known] == labels[known]).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--model", type=Path, default=Path("data/intensity-model.npz"))
    parser.add_argument("--hype-model", type=Path, default=Path("data/hype-model.pkl"))
    parser.add_argument("--snapshot", type=Path, default=Path("data/mert/MERT-v1-95M"))
    parser.add_argument("--out", type=Path, default=Path("data/section-model.pkl"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--force", action="store_true", help="save the learned naming even when it scores lower")
    args = parser.parse_args()
    hype = None
    if args.hype_model.is_file():
        from .hype import HypeModel
        hype = HypeModel.load(args.hype_model)
    songs = []
    for title, found, labels in labelled_songs(args.labels, IntensityModel.load(args.model), args.snapshot, args.ffmpeg):
        songs.append((title, *rule_sections(found, hype), labels))
    print(f"{len(songs)} labelled songs, {sum(len(labels) for *_, labels in songs)} bars")
    if len(songs) < MIN_SONGS:
        print(f"label at least {MIN_SONGS} songs first (10 or more to trust it)")
        return
    rules, learned = [], []
    for number, (title, sections, chances, labels) in enumerate(songs):
        others = fit([song[1:] for song in songs[:number] + songs[number + 1:]])
        rules.append(agreement(sections, labels))
        learned.append(agreement(others.sections(sections, chances), labels))
        print(f"{title}: analyzer {rules[-1]:.0%}, corrected by the other songs {learned[-1]:.0%}")
    print(f"mean bar agreement with your labels: analyzer {np.mean(rules):.1%}, corrected {np.mean(learned):.1%}")
    if np.mean(learned) <= np.mean(rules) and not args.force:
        print("not saved: the corrections do not beat the analyzer yet (label more songs, or --force)")
        if args.out.is_file():
            args.out.unlink()
            print(f"removed {args.out} from an earlier run")
        return
    fit([song[1:] for song in songs]).save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

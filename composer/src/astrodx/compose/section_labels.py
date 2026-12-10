"""Section naming learned from your own labels (made on the preview page with --serve).

Each labelled bar gets a compact, song-relative description: the audio
measures against the song's full level, the stem measures (drum level, kick
and snare rate, bass, lead, vocals; each also against the bars around it), the
density shape, what the two structure models hear (structure.py; whether or
not they recognise the song's form) and where in the song it sits. A logistic regression learns
which section name you give such a bar. To name a new song, each four-bar
phrase block (the same lines `find_sections` uses) takes the name its bars
vote for, with a cost for changing name between blocks so short flickers do
not make sections.

    python -m astrodx.compose.section_labels            # train from labels/sections, check song by song
    python -m astrodx.compose.sections song.mp3 ...     # uses data/section-model.npz when it exists
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .arrangement import stem_features
from .intensity import IntensityModel
from .sections import (LABELS, find_sections, find_sections_structured, load_labels, phrase_lines, song_bars,
                       song_structure)
from .structure import confident, structure_bars

SWITCH = 1.5            # log-probability a block pays to differ from the block before
MIN_SONGS = 3


def bar_features(found):
    measures = np.asarray(found["measures"], dtype=float)
    count = len(measures)
    active = measures[:, 0] > measures[:, 0].max() - 40
    relative = (measures - np.percentile(measures[active], 85, axis=0)) / 10
    structure = found.get("structure")
    if structure is None:
        from .structure import column
        structure = np.zeros((count, column("boundary") + 1))
    position = np.arange(count) / max(1, count - 1)
    edges = np.column_stack([position, np.minimum(np.arange(count), 32) / 32, np.minimum(count - 1 - np.arange(count), 32) / 32])
    shape = np.asarray(found["shape"], float)[:, None]
    return np.hstack([relative, stem_features(found["stems"]), shape, structure[:count], edges])


class SectionLabeller:
    def __init__(self, classifier, names):
        self.classifier, self.names = classifier, list(names)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({"classifier": self.classifier, "names": self.names}))

    @classmethod
    def load(cls, path: Path):
        stored = pickle.loads(Path(path).read_bytes())
        return cls(stored["classifier"], stored["names"])

    def bar_names(self, found):
        """Per bar log-probabilities of each name (columns in self.names)."""
        return self.classifier.predict_log_proba(bar_features(found))

    def sections(self, found):
        count = len(found["measures"])
        lines = phrase_lines(found["bars"], np.asarray(found["measures"], float))
        blocks = list(zip(lines, lines[1:] + [count]))
        scores = self.bar_names(found)
        votes = np.array([scores[start:end].sum(0) for start, end in blocks])
        # best path over blocks, paying SWITCH per change of name
        total, back = votes[0].copy(), []
        for row in votes[1:]:
            stay = total[:, None] - SWITCH * (1 - np.eye(len(self.names)))
            back.append(stay.argmax(0))
            total = stay.max(0) + row
        path = [int(total.argmax())]
        for pointer in reversed(back):
            path.append(int(pointer[path[-1]]))
        path.reverse()
        sections = []
        for (start, end), choice in zip(blocks, path):
            name = self.names[choice]
            if sections and sections[-1]["name"] == name:
                sections[-1]["end_bar"] = end
            else:
                sections.append({"start_bar": start, "end_bar": end, "name": name})
        for section in sections:
            section["tier"] = {"build": "high", "intro": "mid", "outro": "mid"}.get(section["name"], section["name"])
        return sections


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


def fit(songs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = np.vstack([bar_features(found) for _, found, _ in songs])
    y = np.concatenate([labels for *_, labels in songs])
    known = y != None  # noqa: E711 (object array)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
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
    parser.add_argument("--snapshot", type=Path, default=Path("data/mert/MERT-v1-95M"))
    parser.add_argument("--out", type=Path, default=Path("data/section-model.pkl"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--force", action="store_true", help="save the learned naming even when it scores lower")
    args = parser.parse_args()
    model = IntensityModel.load(args.model)
    songs = list(labelled_songs(args.labels, model, args.snapshot, args.ffmpeg))
    print(f"{len(songs)} labelled songs, {sum(len(labels) for *_, labels in songs)} bars")
    if len(songs) < MIN_SONGS:
        print(f"label at least {MIN_SONGS} songs first (10 or more to trust it)")
        return
    rules, learned = [], []
    for number, (title, found, labels) in enumerate(songs):
        others = fit(songs[:number] + songs[number + 1:])
        rules.append(agreement(analyzer_sections(found), labels))
        learned.append(agreement(others.sections(found), labels))
        print(f"{title}: analyzer {rules[-1]:.0%}, learned from the other songs {learned[-1]:.0%}")
    print(f"mean bar agreement with your labels: analyzer {np.mean(rules):.0%}, learned {np.mean(learned):.0%}")
    if np.mean(learned) <= np.mean(rules) and not args.force:
        print(f"not saved: the learned naming does not beat the analyzer yet (label more songs, or --force)")
        if args.out.is_file():
            print(f"{args.out} from an earlier run is still there and still used")
        return
    fit(songs).save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""A searchable index of charted phrases from songs with audio, keyed by how they sound.

Each entry is four bars of a reference chart. Its key is the mean MERT vector of
those bars; the notes are read back from the reference chart when a phrase is
reused. Songs come from folders holding a maidata.txt and its track (MP3, WAV,
or OGG), so any chart with its audio can be added.
"""

import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from astrodx.chart.maidata import read_maidata
from astrodx.when.data import parse_level

from .embed import BEATS_PER_BAR, bar_bounds, bar_vectors, normalized, song_embeddings

PHRASE_BARS = 4
INDEX_VERSION = 1
AUDIO_NAMES = ("track.mp3", "track.wav", "track.ogg")


def _songs(roots):
    for root in roots:
        for path in sorted(Path(root).rglob("maidata.txt")):
            audio = next((path.with_name(name) for name in AUDIO_NAMES if path.with_name(name).is_file()), None)
            if audio is not None:
                yield path, audio


def _duration(seconds):
    return float(seconds[-1]) + 0.02 if len(seconds) else 0.0


def build_index(roots, out: Path, snapshot: Path, *, slots=(5, 6, 4), ffmpeg="ffmpeg", device=None,
                log=print) -> dict:
    """Index every four-bar phrase of the given difficulty slots in each song with audio."""
    vectors, entries = [], []
    songs = 0
    for maidata, audio in _songs(roots):
        try:
            document = read_maidata(maidata.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            log(f"skip {maidata.parent.name}: {error}")
            continue
        seconds, frames = song_embeddings(audio, snapshot, ffmpeg=ffmpeg, device=device)
        added = 0
        for difficulty in document.difficulties:
            if difficulty.slot not in slots:
                continue
            try:
                timed = document.parse(difficulty)
                level = parse_level(difficulty.level)
            except ValueError:
                continue
            tempo = timed.chart.tempo
            bounds = bar_bounds(tempo, timed.first or 0.0, _duration(seconds))
            bars = bar_vectors(seconds, frames, bounds)
            noted = {int(note.beat // BEATS_PER_BAR) for note in timed.chart.notes}
            for start in range(len(bounds) - PHRASE_BARS + 1):
                first, last = Fraction(BEATS_PER_BAR * start), Fraction(BEATS_PER_BAR * (start + PHRASE_BARS))
                if any(first < beat < last for beat, _ in tempo):
                    continue
                if not any(bar in noted for bar in range(start, start + PHRASE_BARS)):
                    continue
                vectors.append(bars[start:start + PHRASE_BARS].mean(0))
                entries.append({"title": document.title or maidata.parent.name, "maidata": str(maidata),
                                "slot": difficulty.slot, "level": level, "start_bar": start,
                                "bpm": timed.chart.bpm_at(first)})
                added += 1
        songs += bool(added)
        log(f"{document.title or maidata.parent.name}: {added} phrases")
    if not vectors:
        raise ValueError("no song folder with a maidata.txt and track audio produced phrases")
    raw = np.asarray(vectors, dtype=np.float32)
    mean, scale = raw.mean(0), raw.std(0) + 1e-6
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keys=normalized(raw, mean, scale).astype(np.float16), mean=mean, scale=scale,
                        entries=json.dumps({"version": INDEX_VERSION, "snapshot": Path(snapshot).name,
                                            "entries": entries}, ensure_ascii=False))
    return {"songs": songs, "phrases": len(entries), "out": str(out)}


class PhraseIndex:
    def __init__(self, path: Path):
        with np.load(path) as arrays:
            meta = json.loads(str(arrays["entries"]))
            if meta.get("version") != INDEX_VERSION:
                raise ValueError("rebuild the phrase index with this version of the composer")
            self.keys = arrays["keys"].astype(np.float32)
            self.mean, self.scale = arrays["mean"], arrays["scale"]
        self.entries = meta["entries"]

    def query(self, vector: np.ndarray, top: int = 8, exclude_titles=()) -> list[tuple[float, dict]]:
        """Nearest phrases by cosine similarity, skipping the excluded song titles."""
        key = normalized(vector[None, :], self.mean, self.scale)[0]
        scores = self.keys @ key
        excluded = {title.casefold() for title in exclude_titles}
        found = []
        for index in np.argsort(-scores):
            entry = self.entries[index]
            if entry["title"].casefold() in excluded:
                continue
            found.append((float(scores[index]), entry))
            if len(found) == top:
                break
        return found


@lru_cache(maxsize=64)
def _chart(maidata: str, slot: int):
    document = read_maidata(Path(maidata).read_text(encoding="utf-8-sig"))
    difficulty = next(item for item in document.difficulties if item.slot == slot)
    return document.parse(difficulty).chart


def phrase_notes(entry: dict) -> list:
    """The reference phrase's notes, counted from its first beat."""
    chart = _chart(entry["maidata"], entry["slot"])
    start = Fraction(BEATS_PER_BAR * entry["start_bar"])
    end = start + BEATS_PER_BAR * PHRASE_BARS
    from astrodx.where.transform import transform_note
    return [transform_note(note, shift=-start) for note in chart.notes if start <= note.beat < end]

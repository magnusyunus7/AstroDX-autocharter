"""The second way to make a chart: the autochart engine, which borrows whole phrases from charts players like.

It needs the pattern library in data/, built from your own charts (docs/ENGINE.md), and charts levels 13 to 15 of
songs with one constant BPM.  The composer stays the default and needs nothing.
"""
from __future__ import annotations

import threading
from pathlib import Path

LEVELS = ("13", "13+", "14", "14+", "15")
_generator = []
_lock = threading.Lock()            # one chart at a time: the models take about 2 GB


def needs() -> list[str]:
    """Files the engine cannot work without that are not there."""
    from autochart import corpus

    return [name for name in ("corpus.pkl", "library.pkl", "placement.pkl") if not Path(corpus.DATA, name).is_file()]


def generate(track: Path, *, title: str, level: str, slot: int, bpm: float, first: float, seed: int) -> tuple[str, dict]:
    """(maidata text, report) of a new chart on the confirmed beat grid."""
    from autochart import generate as engine

    with _lock:
        if not _generator:
            _generator.append(engine.Generator())
        notes, info = _generator[0].generate(str(track), level=level, seed=seed, bpm=bpm, offset=first)
    text = engine.to_maidata(notes, info, title=" ".join(title.splitlines()))
    if slot != 5:
        for name in ("lv", "des", "inote"):
            text = text.replace(f"&{name}_5=", f"&{name}_{slot}=")
    kinds = {}
    for note in notes:
        kind = {"thold": "touchhold"}.get(note["k"], note["k"])
        kinds[kind] = kinds.get(kind, 0) + 1
    return text, {"engine": "autochart", "seed": seed, "note_count": len(notes), "audio_duration_seconds": float(info["duration"]),
                  "note_types": kinds, "candidates": [{"rank": 0}], "timing_method": "autochart",
                  "borrowed_from": [name for name, _ in info.get("sources", [])[:12]]}

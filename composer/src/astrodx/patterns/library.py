"""Mine a versioned SQLite library with source provenance."""

import json
import os
import sqlite3
import struct
import tempfile
from collections import Counter
from pathlib import Path

from astrodx.chart.maidata import read_maidata
from astrodx.dataset.audit import _title_key
from astrodx.when.command import EXCLUDED
from astrodx.when.data import parse_level

from .motifs import extract_motifs

LIBRARY_VERSION = 4

SCHEMA = """
CREATE TABLE motif (
    id INTEGER PRIMARY KEY, bars INTEGER NOT NULL, moments INTEGER NOT NULL,
    family TEXT NOT NULL, rhythm BLOB NOT NULL, gestures TEXT NOT NULL,
    UNIQUE (bars, rhythm, gestures)
);
CREATE INDEX motif_size ON motif (bars, moments);
CREATE TABLE occurrence (
    motif_id INTEGER NOT NULL REFERENCES motif(id),
    song_key TEXT NOT NULL, title TEXT NOT NULL, level REAL NOT NULL, frequency INT NOT NULL,
    PRIMARY KEY (motif_id, song_key, level)
) WITHOUT ROWID;
"""


def rhythm_blob(ticks) -> bytes:
    return struct.pack(f"<{len(ticks)}H", *ticks)


def _save_chart(connection, title, key, level, chart, counters, families, transitions):
    cache = Counter()
    previous_bar, previous_family = None, None
    for bar, motif in extract_motifs(chart):
        payload = json.dumps(motif.record(), ensure_ascii=False, separators=(",", ":"))
        item = (motif.span_bars, len(motif.ticks), motif.family, rhythm_blob(motif.ticks), payload)
        cache[item] += 1
        families[motif.family] += 1
        counters[f"{motif.span_bars}_bar_occurrences"] += 1
        if motif.span_bars == 1:
            if previous_bar is not None and previous_bar + 1 == bar:
                transitions[f"{previous_family} → {motif.family}"] += 1
            previous_bar, previous_family = bar, motif.family
    connection.executemany("INSERT OR IGNORE INTO motif(bars,moments,family,rhythm,gestures) VALUES(?,?,?,?,?)",
                           cache)
    connection.executemany(
        """INSERT INTO occurrence(motif_id,song_key,title,level,frequency)
           SELECT id, ?, ?, ?, ? FROM motif WHERE bars = ? AND rhythm = ? AND gestures = ?
           ON CONFLICT(motif_id,song_key,level) DO UPDATE SET frequency = frequency + excluded.frequency""",
        ((key, title, level, count, item[0], item[3], item[4]) for item, count in cache.items()),
    )
    return bool(cache)


def _mine_into(connection, corpus, minimum, slots):
    connection.executescript(SCHEMA)
    connection.execute(f"PRAGMA user_version={LIBRARY_VERSION}")
    counters, families, transitions, failures = Counter(), Counter(), Counter(), []
    for path in sorted(corpus.rglob("maidata.txt")):
        folder = path.parent.relative_to(corpus)
        if any(part in EXCLUDED or part.startswith("[") for part in folder.parts):
            continue
        counters["maidata_files"] += 1
        try:
            doc = read_maidata(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, OverflowError) as error:
            failures.append({"path": folder.as_posix(), "error": str(error)})
            continue
        title = doc.title or path.parent.name
        key = _title_key(title) or title
        for difficulty in doc.difficulties:
            if difficulty.slot not in slots:
                continue
            try:
                level = parse_level(difficulty.level)
            except ValueError:
                counters["skipped_unlabeled_difficulties"] += 1
                continue
            if level < minimum:
                continue
            counters["eligible_difficulties"] += 1
            try:
                timed = doc.parse(difficulty)
            except (ValueError, OverflowError) as error:
                failures.append({"path": folder.as_posix(), "slot": difficulty.slot, "error": str(error)})
                continue
            if _save_chart(connection, title, key, level, timed.chart, counters, families, transitions):
                counters["contributing_difficulties"] += 1
    counters["unique_motifs"] = connection.execute("SELECT count(*) FROM motif").fetchone()[0]
    counters["source_songs"] = connection.execute("SELECT count(DISTINCT song_key) FROM occurrence").fetchone()[0]
    if not counters["unique_motifs"]:
        raise ValueError("no supported motifs found in the requested difficulties")
    return {
        "library_version": LIBRARY_VERSION, "minimum_level": minimum, "slots": list(slots),
        "counts": dict(counters), "families": dict(families), "transitions": dict(transitions),
        "failure_count": len(failures), "failures": failures,
    }


def mine(corpus: Path, database: Path, minimum: float, slots=(4, 5, 6)) -> dict:
    if not corpus.is_dir():
        raise ValueError("corpus must be an existing directory")
    if database.suffix.lower() not in {".sqlite", ".sqlite3", ".db"}:
        raise ValueError("choose a SQLite file for the motif library")
    database.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=database.parent, suffix=".sqlite3", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        connection = sqlite3.connect(temporary)
        try:
            with connection:
                report = _mine_into(connection, corpus, minimum, slots)
        finally:
            connection.close()
        os.replace(temporary, database)
    finally:
        temporary.unlink(missing_ok=True)
    return report

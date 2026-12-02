"""Compose, compare, and validate chart drafts using the same audio and timing."""

import json
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

import numpy as np

from astrodx.audio.command import build_features
from astrodx.chart.ir import Hold, Slide
from astrodx.patterns.retrieve import retrieve
from astrodx.what.select import select_patterns
from astrodx.when.command import _plan
from astrodx.when.data import candidate_grid
from astrodx.when.density import override_density
from astrodx.where.__main__ import export_text
from astrodx.where.layout import arrange
from astrodx.where.rules import musical_end

from .accents import BreakAccents


@dataclass
class Draft:
    text: str
    preview: list[dict]
    report: dict
    trace: dict


def _preview(timed):
    result = []
    for beat, notes in groupby(timed.chart.notes, key=lambda note: note.beat):
        start = timed.audio_seconds(beat)
        seconds_per_beat = 60 / timed.chart.bpm_at(beat)
        buttons, kinds, tails = [], [], []
        is_break = False
        for note in notes:
            kinds.append(type(note).__name__.lower())
            buttons.append(note.start if isinstance(note, Slide) else note.button)
            is_break |= note.brk
            tail = 0
            if isinstance(note, Hold):
                tail = note.length
            elif isinstance(note, Slide):
                path = note.paths[0]
                tail = path.wait + path.travel_beats
            tails.append(start + float(tail) * seconds_per_beat)
        result.append({"t": round(start, 6), "end": round(max(tails), 6),
                       "kinds": kinds, "buttons": buttons, "break": is_break})
    return result


def _rank(diagnostics, metrics):
    reasons = Counter(entry["reason"] for entry in diagnostics["adjustments"])
    missing = diagnostics["requested_anchors"] - diagnostics["trimmed_tail_anchors"] - diagnostics["placed_anchors"]
    simplified = reasons["sustains_to_taps"] + reasons["single_tap_fallback"]
    crowd = metrics.get("crowded_anchors", 0)
    repeats = metrics.get("rapid_same_button_hits", 0)
    return (missing, simplified, crowd + 0.4 * repeats, reasons["alternate_motif"])


def compose(audio: Path, *, title: str, level: float, slot: int, tempo, first: float,
            model: Path, library: Path, cache: Path, ffmpeg: str, seed: int = 0,
            candidates: int = 3, source_title: str | None = None, density_windows=(), density_ramps=(),
            phrases=(), festival: bool = False, slide_patterns: bool = False) -> Draft:
    """Generate a draft and its preview, retaining a trace of the selected stages."""
    if not 1 <= candidates <= 5:
        raise ValueError("choose between one and five draft candidates")
    if not model.is_file() or not library.is_file():
        raise ValueError("a WHEN model and motif library are required")
    if audio.suffix.lower() != ".mp3":
        raise ValueError("supply an MP3 for export")
    title = " ".join(title.split())
    if not title or not 1 <= slot <= 6:
        raise ValueError("provide a title and a difficulty slot from 1 to 6")
    model_data = json.loads(model.read_text(encoding="utf-8"))
    metadata, cache_hit = build_features(audio, cache, tempo, first, ffmpeg=ffmpeg)
    duration = metadata["duration_seconds"]
    with np.load(cache, allow_pickle=False) as arrays:
        current = json.loads(str(arrays["metadata_json"].item()))
        if current["identity"] != metadata["identity"]:
            raise ValueError("timing cache changed during generation")
        grid = candidate_grid(arrays, metadata, level)
        end = musical_end(arrays["frame_seconds"], arrays["rms"], duration)
        accents = BreakAccents(arrays["frame_seconds"], arrays["onset_strength"], arrays["log_mel"])
    if density_windows or density_ramps:
        adjusted = override_density(grid.seconds, grid.density_scale, density_windows, density_ramps)
        grid = replace(grid, density_scale=adjusted)
    when = _plan(grid, model_data, level, source=source_title or title)
    alternatives = retrieve(library, when, top=16, festival=festival)
    results = []
    best = None
    for number in range(candidates):
        variant_seed = None if seed == 0 and number == 0 else seed * 8 + number
        selected = select_patterns(alternatives, phrases, seed=variant_seed)
        try:
            timed, diagnostics = arrange(selected, tempo, first, duration, song_end=end, slide_patterns=slide_patterns)
            timed, removed_breaks = accents.filter(timed)
            diagnostics["removed_weak_break_flags"] = removed_breaks
            text = export_text(title, slot, level, timed)
        except ValueError as error:
            results.append({"candidate": number, "seed": variant_seed, "error": str(error)})
            continue
        rank = _rank(diagnostics, selected["metrics"]["selected"])
        if festival:
            rank = (*rank[:2], -diagnostics["festival_slides"], *rank[2:])
        if slide_patterns:
            patterns = diagnostics["slide_patterns"]
            mix = len({item["name"] for item in patterns})
            rank = (rank[0], -mix, -sum(item["stars"] for item in patterns), *rank[1:])
        results.append({"candidate": number, "seed": variant_seed, "rank": list(rank),
                        "note_count": diagnostics["note_count"], "placed_anchors": diagnostics["placed_anchors"]})
        if best is None or rank < best[0]:
            best = (rank, number, timed, diagnostics, text, selected)
    if best is None:
        raise ValueError("no draft passed arrangement and Simai checks: " + results[0]["error"])
    _, number, timed, diagnostics, text, selected = best
    minimum, maximum = model_data["training_level_range"]
    report = {
        "level_in_training_range": minimum <= level <= maximum,
        "training_level_range": [minimum, maximum], "tempo_map": [[str(beat), bpm] for beat, bpm in tempo],
        "first_seconds": first, "audio_duration_seconds": duration, "feature_cache_hit": cache_hit,
        "timing_model_song_groups": len(model_data.get("training_song_groups", ())),
        "seed": seed, "selected_candidate": number, "candidates": results,
        "simai_round_trip_passed": True, **diagnostics,
    }
    # The shortlist is already stored in the library. Save the actual chosen motif
    # and anchors, without duplicating every alternative in a trace.
    trace_windows = [{key: value for key, value in window.items() if key != "fallbacks"}
                     for window in selected["windows"]]
    trace = {"report": report, "when": when, "what": {**selected, "windows": trace_windows}}
    return Draft(text, _preview(timed), report, trace)

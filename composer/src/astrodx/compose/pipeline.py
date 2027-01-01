"""Compose, compare, and validate chart drafts using the same audio and timing."""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from math import ceil, floor
from pathlib import Path

import numpy as np

from astrodx.audio.command import build_features
from astrodx.audio.timing import grid_offset
from astrodx.chart.ir import ChartData, Hold, Slide, Touch, TouchHold
from astrodx.chart.maidata import TimedChart
from astrodx.patterns.retrieve import retrieve
from astrodx.phrases.embed import bar_bounds, bar_vectors, song_embeddings
from astrodx.phrases.index import PHRASE_BARS, PhraseIndex, phrase_notes
from astrodx.phrases.repeats import copied_repeats, repeat_plan
from astrodx.what.select import phrase_at, select_patterns
from astrodx.when.command import plan_audio_timing
from astrodx.when.data import candidate_grid, difficulty_grid
from astrodx.when.density import REFERENCE_LEVEL, difficulty_settings, override_density
from astrodx.when.rhythms import load_rhythms
from astrodx.when.rules import doubled_pulse_starts
from astrodx.where.__main__ import export_text
from astrodx.where.layout import arrange, arrangeable, motif_window_checker
from astrodx.where.transform import scale_note

from .fullref import compose_from_references, onset_peaks
from .intensity import IntensityModel, audio_bars, audio_frames
from astrodx.where.rules import musical_end

from .accents import BreakAccents, SlideAccents


# Share of isolated active hits that authored Master charts play as chords.
SPACED_CHORD_RATE = 0.45
# Authored Master slide share is close to this divided by the active hits per second.
SPACED_SLIDE_SHARE = 0.6
PACED_SLIDE_SHARE = 0.8     # charts paced by sections: 48 slides a minute, the middle of popular charts at 13+ and 14
GRID_OFFSET_WARNING = 0.015      # seconds between the grid and the attacks that a player hears
# Share of hit times that start a hold in authored Master charts.
CHORD_HOLD_SHARE = 0.10
# A reference phrase is reused when it sounds this close (cosine of index-standardized
# MERT phrase vectors), its chart is within 1.5 levels and 8% of the tempo, and its
# note positions agree this much (Jaccard) with the planned hit times.
RETRIEVE_SIMILARITY = 0.40
RETRIEVE_AGREEMENT = 0.4
RETRIEVE_LEVELS = 1.5
RETRIEVE_TEMPO = 0.08
RETRIEVE_LOOSE_SIMILARITY = 0.30  # second tier, tried after every phrase passing the thresholds above
RETRIEVE_LOOSE_AGREEMENT = 0.3
RETRIEVE_LOOSE_LEVELS = 2.0
RETRIEVE_BELOW = 0.5               # a reference chart at most this far below our level (strict), and...
RETRIEVE_LOOSE_BELOW = 0.5         # ...in the second tier: an easier chart's phrases make a block too light
RETRIEVE_FILL = 0.9                # a borrowed phrase hits at least this share of the block's planned times
RETRIEVE_SEARCH = 128              # nearest phrases examined per block
RETRIEVE_CHOICES = 24              # candidates per block, tried in order until one fits
RETRIEVE_SCALES = (1, 2, Fraction(1, 2))   # our tempo / reference tempo, timing kept in seconds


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
            if isinstance(note, (Touch, TouchHold)):
                buttons.append(note.sensor)
            else:
                buttons.append(note.start if isinstance(note, Slide) else note.button)
                is_break |= note.brk
            tail = 0
            if isinstance(note, (Hold, TouchHold)):
                tail = note.length
            elif isinstance(note, Slide):
                path = note.paths[0]
                tail = path.wait + path.travel_beats
            tails.append(start + float(tail) * seconds_per_beat)
        result.append({"t": round(start, 6), "end": round(max(tails), 6),
                       "kinds": kinds, "buttons": buttons, "break": is_break})
    return result


def _rank(diagnostics, preview):
    reasons = Counter(entry["reason"] for entry in diagnostics["adjustments"])
    missing = diagnostics["requested_anchors"] - diagnostics["trimmed_tail_anchors"] - diagnostics["placed_anchors"]
    for technique in diagnostics.get("slide_patterns", ()):
        missing += len(technique.get("added_anchors", ())) - len(technique.get("released_anchors", ()))
    simplified = diagnostics.get("simplified_contacts", reasons["sustains_to_taps"] + reasons["single_tap_fallback"])
    repeats = sum(len(set(previous["buttons"]).intersection(current["buttons"]))
                  for previous, current in zip(preview, preview[1:])
                  if current["t"] - previous["t"] < 0.16)
    return (missing, simplified, repeats, diagnostics.get("recent_movement_reuses", 0))


def _chord_accents(when, tempo, level, confidence):
    if level < 11:
        return {}
    scale = when["ticks_per_beat"]
    bpm_at = ChartData(tempo, []).bpm_at
    accents = {}
    for moment in when["moments"]:
        beat = Fraction(moment["beat_tick"], scale)
        if level < 13 and bpm_at(beat) < 90:
            continue
        strength = confidence(moment["seconds"])
        if strength > 0:
            accents[beat] = strength
    return accents


def _candidate_modes(candidates, festival, slide_patterns):
    requested = (festival, slide_patterns)
    if not any(requested):
        return [requested] * candidates
    # An enabled technique is eligible. Keep a plain candidate in the same
    # comparison, including when the caller asks for just one technical draft.
    return [(False, False)] + [requested] * max(1, candidates - 1)


def _kept_share(grid, named, shaped):
    """What shaping the bars leaves of the hits the sections ask for: notes taken from a quiet bar are gone,
    not moved into the climax."""
    audible = grid.density_scale > 0 if grid.density_scale is not None else np.ones(len(grid.seconds), bool)
    before, after = (np.nan_to_num(override_density(grid.seconds, np.ones(len(grid.seconds)), (), ramps)[audible]).sum()
                     for ramps in (named, shaped))
    return min(1.0, after / before) if before > 0 else 1.0


def _layered_pacing(windows, builds, shape, own_windows, own_ramps):
    """One list of ramps in which later ones win: the sections, their builds, the sound of each bar, your own edits."""
    def flat(items):
        return [(start, stop, scale, scale) for start, stop, scale in items]
    return (*flat(windows), *builds, *flat(shape), *flat(own_windows), *own_ramps)


def _choose_timing(grid, model, level, source, density_windows, density_ramps, *, automatic, shares=False, phrase_lines=(),
                   rhythms=None):
    def plan(selected_model, at_level, **pacing):
        feature_level, multiplier = difficulty_settings(at_level, selected_model)
        # Models predating calibrated pacing read the level directly from the grid.
        legacy = selected_model is not None and "difficulty_step" not in selected_model
        source_grid = difficulty_grid(grid, feature_level, reference_quiet=False) if legacy and at_level != level else grid
        timed = plan_audio_timing(source_grid, selected_model, at_level, feature_level, source=source,
                                 active_multiplier=multiplier, guide=model if selected_model is None else None,
                                 **pacing)
        return timed, multiplier

    pacing = {"density_windows": density_windows, "density_ramps": density_ramps, "shares": shares,
              "phrase_lines": phrase_lines, "rhythms": rhythms}
    if not automatic or model is None:
        timed, multiplier = plan(model, level, **pacing)
        return timed, model, multiplier, None

    lower, upper = model["training_level_range"]
    if not lower <= level <= upper:
        timed, multiplier = plan(None, level, **pacing)
        return timed, None, multiplier, "outside_training_range"

    @lru_cache(maxsize=None)
    def unedited(use_model, at_level):
        return plan(model if use_model else None, at_level)

    def active_hits(use_model, at_level):
        timed, _ = unedited(use_model, at_level)
        return sum(moment["phrase"] == "active" for moment in timed["moments"])

    # Decide once for the confirmed grid. Using the requested level to choose
    # between methods can turn a higher difficulty into a much lighter chart.
    reference = min(upper, max(lower, REFERENCE_LEVEL))
    trained_hits = active_hits(True, reference)
    audio_hits = active_hits(False, reference)
    fallback = max(trained_hits, audio_hits) > 1.5 * min(trained_hits, audio_hits)
    first_level, last_level = ceil(2 * lower) / 2, floor(2 * upper) / 2
    if not fallback and 10 < first_level <= min(15, last_level):
        fallback = active_hits(True, first_level) < active_hits(False, first_level - 0.5)
    if not fallback and max(10, first_level) <= last_level < 15:
        fallback = active_hits(True, last_level) > active_hits(False, last_level + 0.5)
    selected = None if fallback else model
    timed, multiplier = plan(selected, level, **pacing) if density_windows or density_ramps else unedited(not fallback, level)
    return timed, selected, multiplier, "model_pacing" if fallback else None


def _retrieved_choices(index, bars, bar, span, scale, ours, level, bpm, excluded):
    """Reference phrases for our bars [bar, bar+span) whose chart runs at our tempo / `scale`.

    Phrases passing the main thresholds come first; looser ones follow, so a
    block whose close matches do not fit still borrows a real phrase."""
    choices = []
    for score, entry in index.query(bars[bar:bar + span].mean(0), top=RETRIEVE_SEARCH, exclude_titles=excluded):
        if score < RETRIEVE_LOOSE_SIMILARITY:
            break
        gap = entry["level"] - level
        if gap > RETRIEVE_LOOSE_LEVELS or gap < -RETRIEVE_LOOSE_BELOW or abs(entry["bpm"] * scale / bpm - 1) > RETRIEVE_TEMPO:
            continue
        notes = phrase_notes(entry)
        if not all(arrangeable(note) for note in notes):
            continue
        if scale != 1:
            notes = [scale_note(note, scale) for note in notes]
        theirs = {note.beat for note in notes}
        if len(theirs) < RETRIEVE_FILL * len(ours):
            continue                   # keeps the planned density: a sparse phrase would thin a busy block
        agreement = len(ours & theirs) / len(ours | theirs)
        if agreement < RETRIEVE_LOOSE_AGREEMENT:
            continue
        strict = (score >= RETRIEVE_SIMILARITY and agreement >= RETRIEVE_AGREEMENT
                  and -RETRIEVE_BELOW <= gap <= RETRIEVE_LEVELS)
        # Prefer the reference chart nearest in level when sound and rhythm tie.
        rank = score * agreement - 0.05 * abs(entry["level"] - level) + (0 if strict else -1)
        timing = "" if scale == 1 else f" at {'double' if scale > 1 else 'half'} time"
        choices.append((rank, {"notes": notes, "source_key": (entry["title"], entry["start_bar"]),
                               "source": f"{entry['title']} [{entry['level']}] bar {entry['start_bar']}{timing}",
                               "similarity": round(score, 3), "agreement": round(agreement, 3)}))
    choices.sort(key=lambda item: -item[0])
    return choices


def phrase_block_fits(grid, bar, span):
    """Whether a block of `span` bars from `bar` keeps to a phrase grid (lines, section starts): it starts and
    ends on phrase lines and no section starts inside it. Without a grid every block fits."""
    if not grid:
        return True
    lines, sections = grid
    return bar in lines and (bar + span in lines or bar + span >= max(lines)) and not any(
        start in sections for start in range(bar + 1, bar + span))


def _retrieved_plan(index, bars, when, level, tempo, excluded, phrase_grid=None):
    """Ranked reference phrases that sound like each block and agree with its planned hits.

    Reference phrases are four bars long. One charted at half our tempo covers
    eight of our bars in the same seconds (and one at double tempo two), so it
    is matched against those bars and its times are scaled to keep its rhythm
    in seconds; very fast and very slow songs find references this way.
    """
    chart = ChartData(tempo, [])
    planned = [Fraction(moment["beat_tick"], when["ticks_per_beat"]) for moment in when["moments"]]
    plan = []
    bar = 0
    while bar + 2 <= len(bars):
        if phrase_grid and bar not in phrase_grid[0]:
            bar = min((line for line in phrase_grid[0] if line > bar), default=len(bars))
            continue
        best = None
        for scale in RETRIEVE_SCALES:
            span = int(PHRASE_BARS * scale)
            start, end = Fraction(4 * bar), Fraction(4 * (bar + span))
            if (bar + span > len(bars) or any(start < beat < end for beat, _ in tempo)
                    or not phrase_block_fits(phrase_grid, bar, span)):
                continue
            ours = {beat - start for beat in planned if start <= beat < end}
            if len(ours) < 4 or not bars[bar:bar + span].any():
                continue
            choices = _retrieved_choices(index, bars, bar, span, scale, ours, level, chart.bpm_at(start), excluded)
            if choices and (best is None or choices[0][0] > best[0]):
                best = (choices[0][0], span, choices)
        if best is None:
            bar += 1 if phrase_grid else PHRASE_BARS      # on a grid: on to the next phrase line
            continue
        _, span, choices = best
        plan.append({"kind": "retrieved", "target_bar": bar, "bars": span,
                     "choices": [choice for _, choice in choices[:RETRIEVE_CHOICES]]})
        bar += span
    return plan


def _reference_draft(audio, title, slot, level, tempo, first, duration, end, when, model_data, density_multiplier,
                     timing_fallback, cache_hit, seed, *, mert_model, mert_device, ffmpeg, phrase_index, excluded,
                     intensity_model=None, onsets=None, log):
    """A draft whose every note comes from a phrase of an authored chart."""
    seconds, frames = song_embeddings(audio, mert_model, ffmpeg=ffmpeg, device=mert_device)
    bars = bar_vectors(seconds, frames, bar_bounds(tempo, first, duration))
    targets = None
    if intensity_model is not None:
        model = IntensityModel.load(intensity_model)
        frame_seconds, values = audio_frames(audio, ffmpeg, Path(mert_model).parent / "loudness")
        loudness = audio_bars(frame_seconds, values, bar_bounds(tempo, first, duration), len(bars))
        targets = model.targets(bars, loudness, level, tempo[0][1])
    timed, report = compose_from_references(PhraseIndex(phrase_index), bars, when, level, tempo, first, duration,
                                            excluded=excluded, end=end, touch_holds=touch_hold_count(level),
                                            targets=targets, onsets=onsets, log=log)
    text = export_text(title, slot, level, timed)
    preview = _preview(timed)
    training_range = model_data["training_level_range"] if model_data is not None else None
    report = {
        "pattern_source": "reference_phrases",
        "timing_method": "audio_rules" if model_data is None else "trained",
        "timing_fallback": timing_fallback,
        "level_in_training_range": training_range[0] <= level <= training_range[1] if training_range else None,
        "training_level_range": training_range,
        "active_density_multiplier": round(density_multiplier, 4),
        "tempo_map": [[str(beat), bpm] for beat, bpm in tempo],
        "first_seconds": first, "audio_duration_seconds": duration, "feature_cache_hit": cache_hit,
        "seed": seed, "simai_round_trip_passed": True, **report,
    }
    return Draft(text, preview, report, {"report": report, "when": when})


def touch_hold_count(level):
    """Touch holds per chart: authored charts average 0.7 at level 13 and 1.3-1.8 from 13.5."""
    return 0 if level < 13 else 1 if level < 13.5 else 2


def _phrase_reuse(audio, tempo, first, duration, when, level, *, mert_model, mert_device, ffmpeg,
                  phrase_index, repeat_sections, excluded, phrase_grid=None):
    seconds, frames = song_embeddings(audio, mert_model, ffmpeg=ffmpeg, device=mert_device)
    bars = bar_vectors(seconds, frames, bar_bounds(tempo, first, duration))
    reuse = []
    if phrase_index is not None:
        reuse.extend(_retrieved_plan(PhraseIndex(phrase_index), bars, when, level, tempo, excluded, phrase_grid))
    if repeat_sections:
        reuse.extend(copied_repeats(repeat_plan(bars)))
    return reuse


def compose(audio: Path, *, title: str, level: float, slot: int, tempo, first: float,
            model: Path | None, library: Path | None, cache: Path, ffmpeg: str, seed: int = 0,
            candidates: int = 3, source_title: str | None = None, density_windows=(), density_ramps=(),
            phrases=(), festival: bool = False, slide_patterns: bool = False, excluded_sources=(),
            automatic_timing: bool = False, mert_model: Path | None = None, mert_device: str | None = None,
            phrase_index: Path | None = None, repeat_sections: bool = True, reference_only: bool = False,
            intensity_model: Path | None = None, section_shares: bool | float = False, phrase_grid=None,
            section_windows=(), section_ramps=(), section_shape=None,
            log=lambda message: None) -> Draft:
    """Generate a draft and its preview, retaining a trace of the selected stages."""
    if not 1 <= candidates <= 5:
        raise ValueError("choose between one and five draft candidates")
    if library is not None and not library.is_file():
        raise ValueError("a motif library is required")
    if festival and library is None:
        raise ValueError("festival slides require a festival motif library")
    if model is not None and not model.is_file():
        raise ValueError("the timing model file does not exist")
    if phrase_index is not None and (mert_model is None or not phrase_index.is_file()):
        raise ValueError("reusing indexed phrases needs the phrase index file and a MERT snapshot")
    if reference_only and phrase_index is None:
        raise ValueError("a chart built only from reference phrases needs the phrase index and a MERT snapshot")
    if audio.suffix.lower() != ".mp3":
        raise ValueError("supply an MP3 for export")
    title = " ".join(title.split())
    if not title or not 1 <= slot <= 6:
        raise ValueError("provide a title and a difficulty slot from 1 to 6")
    model_data = json.loads(model.read_text(encoding="utf-8")) if model is not None else None
    feature_level, _ = difficulty_settings(level, model_data)
    metadata, cache_hit = build_features(audio, cache, tempo, first, ffmpeg=ffmpeg)
    duration = metadata["duration_seconds"]
    with np.load(cache, allow_pickle=False) as arrays:
        current = json.loads(str(arrays["metadata_json"].item()))
        if current["identity"] != metadata["identity"]:
            raise ValueError("timing cache changed during generation")
        grid = candidate_grid(arrays, metadata, feature_level)
        end = musical_end(arrays["frame_seconds"], arrays["rms"], duration)
        accents = BreakAccents(arrays["frame_seconds"], arrays["onset_strength"], arrays["log_mel"])
        slide_accents = SlideAccents(arrays["frame_seconds"], arrays["onset_strength"], arrays["rms"], tempo)
        onsets = onset_peaks(arrays["frame_seconds"], arrays["onset_strength"])
        frame_seconds, onset_strength, loudness = arrays["frame_seconds"], arrays["onset_strength"], arrays["rms"]
    late = grid_offset(frame_seconds, onset_strength, tempo[0][1], first) if len(tempo) == 1 else None
    if late is not None and abs(late) >= GRID_OFFSET_WARNING:
        log(f"warning: the first beat ({first:.3f} s) looks {abs(late) * 1000:.0f} ms {'late' if late < 0 else 'early'} "
            f"against the music; {first + late if first + late >= 0 else first + late + 240 / tempo[0][1]:.3f} s fits it")
    if section_windows or section_ramps:
        named = _layered_pacing(section_windows, section_ramps, (), density_windows, density_ramps)
        if section_shape is not None:
            def measure(values):
                def mean(start, stop):
                    low, high = np.searchsorted(frame_seconds, [start, stop])
                    return float(values[low:high].mean()) if high > low else 0.0
                return mean
            shape = section_shape(measure(loudness), measure(onset_strength))
            shaped = _layered_pacing(section_windows, section_ramps, shape, density_windows, density_ramps)
            if section_shares is not True:
                section_shares *= _kept_share(grid, named, shaped)
            named = shaped
        density_windows, density_ramps = (), named
    slide_support = lru_cache(maxsize=8192)(slide_accents.score)
    hold_support = lru_cache(maxsize=8192)(slide_accents.hold_score)
    when, model_data, density_multiplier, timing_fallback = _choose_timing(
        grid, model_data, level, source_title or title, density_windows, density_ramps, automatic=automatic_timing,
        shares=section_shares, phrase_lines=phrase_grid[0] if phrase_grid else (),
        rhythms=load_rhythms(library, level) if section_shares and library is not None else None,
    )
    if reference_only:
        return _reference_draft(audio, title, slot, level, tempo, first, duration, end, when, model_data,
                                density_multiplier, timing_fallback, cache_hit, seed, mert_model=mert_model,
                                mert_device=mert_device, ffmpeg=ffmpeg, phrase_index=phrase_index,
                                excluded=(source_title or title, *excluded_sources),
                                intensity_model=intensity_model, onsets=onsets, log=log)
    repeat_accents = frozenset(
        Fraction(moment["beat_tick"], when["ticks_per_beat"]) for moment in when["moments"]
        if phrase_at(moment, phrases) == "active"
        and accents.supports_repeat(moment["seconds"])
    )
    chord_accents = _chord_accents(when, tempo, level, accents.chord_confidence)
    chord_strength = {int(beat * when["ticks_per_beat"]): value for beat, value in chord_accents.items()}
    driving_ticks = frozenset(moment["beat_tick"] for moment in when["moments"] if accents.driving(moment["seconds"]))
    paired_starts = ()
    if slide_patterns and level >= 14 and when["moments"]:
        protected = [(start, stop) for start, stop, *_ in (*density_windows, *density_ramps)]
        protected.extend((directive.start, directive.end) for directive in phrases)
        last_beat = Fraction(when["moments"][-1]["beat_tick"], when["ticks_per_beat"])
        timing = TimedChart(ChartData(tempo, []), first, {})
        paired_starts = slide_accents.paired_slide_starts(timing, last_beat, end, protected, doubled_pulse_starts(grid))
    reuse = []
    if mert_model is not None and (repeat_sections or phrase_index is not None):
        reuse = _phrase_reuse(audio, tempo, first, duration, when, level, mert_model=mert_model,
                              mert_device=mert_device, ffmpeg=ffmpeg, phrase_index=phrase_index,
                              repeat_sections=repeat_sections, excluded=(source_title or title, *excluded_sources),
                              phrase_grid=phrase_grid)
    modes = _candidate_modes(candidates, festival, slide_patterns)
    check_window = motif_window_checker(tempo, first)
    alternatives = {
        enabled: retrieve(library, when, excluded=excluded_sources, top=16, festival=enabled, tempo=tempo,
                          phrase_grid=phrase_grid,
                          check_window=check_window)
        for enabled in dict.fromkeys(mode[0] for mode in modes)
    }
    results = []
    best = None
    for number, (allow_festival, allow_slide_patterns) in enumerate(modes):
        index = max(0, number - 1) if festival or slide_patterns else number
        variant_seed = None if seed == 0 and index == 0 else seed * 8 + index
        selected = select_patterns(alternatives[allow_festival], phrases, seed=variant_seed,
                                   slide_support=slide_support, hold_support=hold_support, driving_ticks=driving_ticks,
                                   chord_strength=chord_strength, steady=bool(section_shares))
        result = {"candidate": number, "seed": variant_seed,
                  "festival_enabled": allow_festival, "slide_patterns_enabled": allow_slide_patterns}
        try:
            timed, diagnostics = arrange(selected, tempo, first, duration, song_end=end,
                                         slide_patterns=allow_slide_patterns, repeat_accents=repeat_accents,
                                         repeat_pair_support=accents.supports_repeat_pair,
                                         slide_support=slide_support if level >= 13 else None,
                                         chord_accents=chord_accents, paired_slide_starts=paired_starts,
                                         slow_chords=level >= 14,
                                         spaced_chord_strength=accents.attack_strength if level >= 13 else None,
                                         spaced_chord_rate=SPACED_CHORD_RATE,
                                         spaced_slide_share=(PACED_SLIDE_SHARE if section_shares else SPACED_SLIDE_SHARE) if level >= 13 else 0.0,
                                         paced=bool(section_shares),
                                         hold_support=hold_support if level >= 13 else None,
                                         chord_hold_share=CHORD_HOLD_SHARE,
                                         touch_holds=touch_hold_count(level),
                                         landing_support=slide_accents.landing_strength if level >= 13 else None,
                                         reuse=reuse)
            timed, removed_breaks = accents.filter(timed)
            diagnostics["removed_weak_break_flags"] = removed_breaks
            text = export_text(title, slot, level, timed)
        except ValueError as error:
            results.append({**result, "error": str(error)})
            continue
        preview = _preview(timed)
        rank = _rank(diagnostics, preview)
        missing, simplified, rapid_repeats, motif_reuses = rank
        results.append({**result, "rank": list(rank), "note_count": diagnostics["note_count"],
                        "placed_anchors": diagnostics["placed_anchors"],
                        "missing_anchors": missing, "simplified_contacts": simplified,
                        "rapid_same_pad_repeats": rapid_repeats, "recent_movement_reuses": motif_reuses,
                        "varied_recent_motifs": diagnostics["varied_recent_motifs"],
                        "festival_slides": diagnostics["festival_slides"],
                        "slide_patterns": diagnostics["slide_patterns"]})
        paired = any(item["name"] == "paired_slides" for item in diagnostics["slide_patterns"])
        preference = (*rank, not paired)
        if best is None or preference < best[0]:
            best = (preference, number, preview, diagnostics, text, selected)
    if best is None:
        raise ValueError("no draft passed arrangement and Simai checks: " + results[0]["error"])
    _, number, preview, diagnostics, text, selected = best
    training_range = model_data["training_level_range"] if model_data is not None else None
    report = {
        "pattern_source": "starter" if library is None else "library",
        "timing_method": "audio_rules" if model_data is None else "trained",
        "timing_fallback": timing_fallback,
        "level_in_training_range": training_range[0] <= level <= training_range[1] if training_range else None,
        "training_level_range": training_range,
        "active_density_multiplier": round(density_multiplier, 4), "tempo_map": [[str(beat), bpm] for beat, bpm in tempo],
        "first_seconds": first, "grid_offset_ms": None if late is None else round(late * 1000),
        "audio_duration_seconds": duration, "feature_cache_hit": cache_hit,
        "timing_model_song_groups": len((model_data or {}).get("training_song_groups", ())),
        "phrase_reuse_planned": {"repeats": sum(item["kind"] == "repeat" for item in reuse),
                                 "retrieved": sum(item["kind"] == "retrieved" for item in reuse)},
        "seed": seed, "selected_candidate": number, "candidates": results,
        "simai_round_trip_passed": True, **diagnostics,
    }
    # The shortlist is already stored in the library. Save the actual chosen motif
    # and anchors, without duplicating every alternative in a trace.
    trace_windows = [{key: value for key, value in window.items() if key != "fallbacks"}
                     for window in selected["windows"]]
    trace = {"report": report, "when": when, "what": {**selected, "windows": trace_windows}}
    return Draft(text, preview, report, trace)

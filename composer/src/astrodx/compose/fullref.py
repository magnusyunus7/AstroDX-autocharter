"""Charts built entirely from phrases of authored charts.

The timing planner still says where the song has hits, and MERT bar vectors say
how each bar sounds. Every note comes from a phrase of an authored chart: a beam
search walks the song bar by bar, choosing for each block a reference phrase
(and a rotation or mirror of it) that sounds alike, matches the planned hits
and density, and joins its neighbours playably. Clashes inside one phrase are
how its charter wrote it; clashes between two phrases are not allowed.
"""

from bisect import bisect_left
from dataclasses import dataclass, replace
from fractions import Fraction
from math import log

import numpy as np

from astrodx.chart.ir import ChartData, Slide, Tap, TouchHold
from astrodx.chart.maidata import TimedChart
from astrodx.phrases.index import PHRASE_BARS, _chart, phrase_notes
from astrodx.phrases.repeats import copied_repeats, repeat_plan
from astrodx.where.layout import (EMPTY_HANDS, CONTACT, _LayoutTiming, _actions, _moment_actions, _authored_key, _flow_cost,
                                  _note_end, _schedule, _slide_spans, _untriggered_landings, arrangeable)
from astrodx.where.rules import has_pad_conflict
from astrodx.where.transform import scale_note, transform_note, transform_notes

BEATS_PER_BAR = 4
SCALES = (1, 2, Fraction(1, 2), Fraction(1, 3))   # our tempo / reference tempo; the phrase keeps its seconds
SCALE_NAMES = {2: "double", Fraction(1, 2): "half", Fraction(1, 3): "a third of the"}
SEARCH = 300                          # nearest phrases examined per block and scale
WIDE_SEARCH = 1200                    # when nothing close fits
CHOICES = 10                          # candidates per block carried into the search
BEAM = 5                              # partial charts kept per bar position
TRANSFORMS = ((0, False), (0, True), (2, False), (6, False), (4, False), (2, True), (6, True), (4, True))
TRANSFORMS_PER_CHOICE = 2             # valid transforms of one phrase kept per state
LEVELS = 1.5                          # reference chart level within this of the target
EASIER_LEVELS = 1.0                   # ...and at most this far below it, when density targets are known
WIDE_LEVELS = 2.5
TEMPO = 0.08
MIN_SIMILARITY = 0.25
MIN_AGREEMENT = 0.25
WINDOW_SECONDS = 2.5                  # earlier notes checked against a new phrase for pad clashes
SEAM_SECONDS = 0.4                    # either side of a join, checked for a hand schedule
# Limits that authored level 14 phrases mostly keep (the generator's are stricter):
# a tap holds the hand 45 ms, and a hand needs 20 ms (two buttons) or 30 ms to shift.
SEAM_CONTACT = 0.045
SEAM_FLOORS = ({2: 0.02}, 0.03)
UNJUDGED_SEAM_COST = 0.5
EPSILON_SECONDS = 1e-6
SAME_SONG_COST = 0.15                 # per earlier phrase from the same reference song: vary the charters
TOUCH_HOLD_BONUS = 0.35               # until the chart has as many touch holds as its level calls for
JOIN_COST = 0.5                       # per block: longer phrases keep their charter's flow
OFF_GRID_COST = 0.4                   # a block that does not start on the four-bar grid


@dataclass(frozen=True)
class Choice:
    span: int                          # our bars covered
    notes: tuple                       # from beat zero, scaled to our tempo
    source: str
    key: tuple                         # (title, start bar) of the reference phrase
    value: float
    kind: str = "retrieved"
    similarity: float = 0.0
    agreement: float = 0.0
    touch_holds: int = 0


@dataclass
class State:
    position: int
    score: float
    notes: tuple = ()
    groups: tuple = ()                 # block number of each note
    used: frozenset = frozenset()
    placements: tuple = ()
    hand_cost: float = 0.0
    touch_holds: int = 0


def _bar_beats(bar):
    return Fraction(BEATS_PER_BAR * bar)


def _steady(tempo, start, end):
    return not any(start < beat < end for beat, _ in tempo)


ONSET_WINDOW = 0.035                 # seconds between a hit and an audible onset that supports it
FIT_WEIGHTS = {"beat": 0.5, "eighth": 1.0, "other": 1.5}   # off-beat hits must land on the music most
MIN_FIT = 0.75                        # weighted share of a phrase's hit times on planned hits or onsets
WIDE_MIN_FIT = 0.6
DENSITY_RANGE = (0.6, 1.7)           # phrase notes per second over the block's target, when targets are known


def _value(similarity, agreement, density, level_gap, scale, targeted=False):
    """How well a phrase fits a block: sound, planned hits, density, level.

    With density targets, `agreement` is the share of planned hits the phrase
    covers, `density` the phrase's notes per second over the target, and a
    phrase from an easier chart costs more than one from a harder chart."""
    if targeted:
        level_cost = (0.6 if level_gap < 0 else 0.08) * abs(level_gap)
        return similarity + agreement - 1.2 * abs(log(density)) - level_cost - (0.05 if scale != 1 else 0.0)
    return (similarity + 1.5 * agreement - 0.5 * abs(log(density)) - 0.15 * abs(level_gap)
            - (0.05 if scale != 1 else 0.0))


def _plain(value):
    """True when every time in a note is a fraction simai writes: denominators of 2s and 3s only."""
    if isinstance(value, Fraction):
        q = value.denominator
        for factor in (2, 3):
            while q % factor == 0:
                q //= factor
        return q == 1 and value.denominator <= 4608
    if isinstance(value, (tuple, list)):
        return all(_plain(item) for item in value)
    if hasattr(value, "__dataclass_fields__"):
        return all(_plain(getattr(value, name)) for name in value.__dataclass_fields__)
    return True


def _phrase(entry, cache):
    """An entry's notes from beat zero, each reference chart parsed once per composition."""
    if "maidata" not in entry:
        return tuple(phrase_notes(entry))
    key = (entry["maidata"], entry["slot"], entry["start_bar"])
    if key in cache:
        return cache[key]
    chart_key = (entry["maidata"], entry["slot"])
    if chart_key not in cache:
        try:
            notes = _chart(*chart_key).notes
        except (ValueError, KeyError, StopIteration, OSError):
            notes = []
        cache[chart_key] = (notes, [note.beat for note in notes])
    notes, beats = cache[chart_key]
    start = Fraction(BEATS_PER_BAR * entry["start_bar"])
    end = start + BEATS_PER_BAR * PHRASE_BARS
    cache[key] = tuple(transform_note(note, shift=-start)
                       for note in notes[bisect_left(beats, start):bisect_left(beats, end)])
    return cache[key]


def onset_peaks(seconds, strength, threshold=0.75):
    """Times of clear onsets: local maxima more than `threshold` deviations above the song's mean."""
    strength = np.asarray(strength, dtype=float)
    z = (strength - strength.mean()) / (strength.std() + 1e-9)
    inner = z[1:-1]
    peaks = np.flatnonzero((inner > threshold) & (inner >= z[:-2]) & (inner >= z[2:])) + 1
    return [float(value) for value in np.asarray(seconds)[peaks]]


def _position(beat):
    offset = beat % 1
    return "beat" if offset == 0 else "eighth" if offset == Fraction(1, 2) else "other"


def rhythm_fit(beats, planned, timing, onsets):
    """Weighted share of hit times on a planned hit or an audible onset of this song."""
    if onsets is None or not beats:
        return 1.0
    total = hit = 0.0
    for beat in beats:
        weight = FIT_WEIGHTS[_position(beat)]
        total += weight
        if beat in planned:
            hit += weight
            continue
        seconds = timing.audio_seconds(beat)
        index = bisect_left(onsets, seconds)
        nearest = min((abs(onsets[i] - seconds) for i in (index - 1, index) if 0 <= i < len(onsets)), default=1.0)
        hit += weight * (nearest <= ONSET_WINDOW)
    return hit / total


def block_choices(index, bars, bar, planned, level, tempo, timing, excluded, *, wide=False, cache=None,
                  touch_holds=0, targets=None, onsets=None):
    """Reference phrases for blocks starting at `bar`, best first.

    A block is 1, 2 or 4 of our bars from a chart at our tempo, or the same
    seconds from a chart at half, double or three times our tempo."""
    chart = ChartData(tempo, [])
    found = []
    seen = set()
    for scale in SCALES:
        span = int(PHRASE_BARS * scale)
        for part in ((span,) if scale != 1 else (PHRASE_BARS, PHRASE_BARS // 2, 1)):
            start, end = _bar_beats(bar), _bar_beats(bar + part)
            if bar + part > len(bars) or not _steady(tempo, start, end) or not bars[bar:bar + part].any():
                continue
            ours = {beat - start for beat in planned if start <= beat < end}
            planned_set = {beat + start for beat in ours}
            if len(ours) < 2:
                continue
            bpm = chart.bpm_at(start)
            limit = WIDE_LEVELS if wide else LEVELS
            seconds = part * BEATS_PER_BAR * 60 / bpm
            want = float(np.mean(targets[bar:bar + part])) if targets is not None else None
            for similarity, entry in index.query(bars[bar:bar + part].mean(0), top=WIDE_SEARCH if wide else SEARCH,
                                                 exclude_titles=excluded):
                if similarity < (0.0 if wide else MIN_SIMILARITY):
                    break
                if abs(entry["level"] - level) > limit or abs(entry["bpm"] * scale / bpm - 1) > TEMPO:
                    continue
                if want is not None and not wide and entry["level"] < level - EASIER_LEVELS:
                    continue
                key = (entry["title"], entry["start_bar"], part)
                if key in seen:
                    continue
                seen.add(key)
                notes = _phrase(entry, {} if cache is None else cache)
                if not notes or not all(arrangeable(note) for note in notes):
                    continue
                if scale != 1:
                    notes = [scale_note(note, scale) for note in notes]
                notes = [note for note in notes if note.beat < 4 * part]
                if not notes or not all(_plain(note) for note in notes):
                    continue
                theirs = {note.beat for note in notes}
                if want is None:
                    agreement = len(ours & theirs) / len(ours | theirs)
                    density = len(theirs) / len(ours)
                else:
                    agreement = len(ours & theirs) / len(ours)
                    density = (len(notes) / seconds + 0.5) / (want + 0.5)
                    if not wide and not DENSITY_RANGE[0] <= density <= DENSITY_RANGE[1]:
                        continue
                if agreement < (0.1 if wide else MIN_AGREEMENT):
                    continue
                fit = rhythm_fit([beat + start for beat in theirs], planned_set, timing, onsets)
                if fit < (WIDE_MIN_FIT if wide else MIN_FIT):
                    continue
                shifted = transform_notes(notes, shift=start)
                keys = frozenset(_authored_key(note) for note in shifted if isinstance(note, Slide))
                if not all(_slide_spans(note, timing, keys) for note in shifted):
                    continue
                if _untriggered_landings(ChartData(tempo, list(shifted)).canonical().notes, timing):
                    continue
                timing_note = "" if scale == 1 else f" at {SCALE_NAMES[scale]} time"
                used = Fraction(part) / scale               # bars of the reference chart
                part_note = "" if used >= PHRASE_BARS else f", first {used} bar{'s' if used > 1 else ''}"
                holds = sum(isinstance(note, TouchHold) for note in notes)
                found.append(Choice(part, tuple(notes),
                                    f"{entry['title']} [{entry['level']}] bar {entry['start_bar']}{timing_note}{part_note}",
                                    (entry["title"], entry["start_bar"]),
                                    _value(similarity, agreement, density, entry["level"] - level, scale,
                                           targeted=want is not None) + 1.5 * (fit - 1.0),
                                    similarity=round(similarity, 3), agreement=round(agreement, 3),
                                    touch_holds=holds))
    # The order the search will score them in: longer phrases first unless a short one fits far better.
    found.sort(key=lambda choice: -(choice.value * choice.span / PHRASE_BARS
                                     + (TOUCH_HOLD_BONUS if touch_holds and choice.touch_holds else 0)))
    return found


def _last_single(notes):
    if not notes:
        return None
    last = notes[-1].beat
    at_last = [note for note in notes if note.beat == last]
    return at_last[0] if len(at_last) == 1 and isinstance(at_last[0], Tap) else None


def _join(state, phrase, block, timing):
    """Check a phrase against the end of a partial chart; the hand cost of the joined window, or None."""
    start = timing.audio_seconds(phrase[0].beat) if phrase else 0.0
    tail = [(note, group) for note, group in zip(state.notes[-80:], state.groups[-80:])
            if _note_end(note, timing) > start - WINDOW_SECONDS]
    joined = sorted([*tail, *((note, block) for note in phrase)], key=lambda item: item[0].beat)
    notes = [note for note, _ in joined]
    # Earlier joins were clean, so a slide landing untriggered here lands on this phrase.
    if tail and _untriggered_landings(notes, timing):
        return None
    try:
        actions = _actions(notes, timing)
    except (ValueError, TypeError):
        return None
    group_of = {}
    # Map each action back to its note's phrase through its start time and place.
    owners = {}
    for note, group in joined:
        for action in _note_actions(note, timing):
            owners.setdefault((round(action.start, 6), action.button, action.kind), group)
    for index, action in enumerate(actions):
        group = owners.get((round(action.start, 6), action.button, action.kind))
        if group is not None:
            group_of[index] = group
    if has_pad_conflict(actions, group_of):
        return None
    if not tail:
        return 0.0
    # Authored phrases are playable as written; judge only the seam between two.
    before = [action for index, action in enumerate(actions)
              if group_of.get(index) != block and action.end + action.recovery > start - SEAM_SECONDS]
    after = [action for index, action in enumerate(actions)
             if group_of.get(index) == block and action.start < start + SEAM_SECONDS]
    if _three_handed(before, after):
        return None
    seam = _seam_cost(sorted(before + after, key=lambda action: action.start))
    if seam is not None:
        return seam
    if _seam_cost(before) is None or _seam_cost(after) is None:
        return UNJUDGED_SEAM_COST       # one side alone already exceeds the model: the charter's call
    return None


def _three_handed(before, after):
    """True when, at some press of the new phrase, notes of both phrases together need three hands."""
    def holding(action, moment):
        end = action.start + SEAM_CONTACT if action.kind in {"tap", "touch"} else action.end
        return action.start <= moment + EPSILON_SECONDS and end > moment + EPSILON_SECONDS
    for press in after:
        earlier = sum(holding(action, press.start) for action in before)
        if earlier and earlier + sum(holding(action, press.start) for action in after) > 2:
            return True
    return False


def _seam_cost(actions):
    """Hand cost under limits authored charts keep, or None when no schedule exists."""
    if not actions:
        return 0.0
    loose = [replace(action, end=action.start + SEAM_CONTACT) if action.kind in {"tap", "touch"} else action
             for action in actions]
    schedules = _schedule(loose, EMPTY_HANDS, SEAM_FLOORS)
    if not schedules or len(schedules[0][2]) != len(loose):
        return None
    return schedules[0][0]


_ACTIONS = {}                         # per composition: note -> its actions


def _note_actions(note, timing):
    try:
        return _ACTIONS[note]
    except KeyError:
        found = _ACTIONS[note] = tuple(_moment_actions(note, timing))
        return found
    except TypeError:
        return tuple(_moment_actions(note, timing))


def _extend(state, choice, transform, block, timing, touch_holds=0):
    start = _bar_beats(state.position)
    rotation, mirror = transform
    shift = start if choice.kind == "retrieved" else Fraction(0)
    phrase = transform_notes(list(choice.notes), rotation=rotation, mirror=mirror, shift=shift)
    phrase = ChartData(timing.chart.tempo, phrase).canonical().notes
    cost = _join(state, phrase, block, timing)
    if cost is None:
        return None
    flow = _flow_cost(_last_single(state.notes), list(phrase))
    used = state.used | ({choice.key} if choice.kind == "retrieved" else set())
    notes = tuple(sorted((*state.notes, *phrase), key=lambda note: note.beat))
    groups_by_note = {**{id(n): g for n, g in zip(state.notes, state.groups)}, **{id(n): block for n in phrase}}
    placement = {"kind": choice.kind, "target_bar": state.position, "bars": choice.span, "source": choice.source,
                 "rotation": rotation, "mirror": mirror, "similarity": choice.similarity,
                 "agreement": choice.agreement}
    # Scores count per bar covered, so splitting a phrase gains nothing.
    gain = choice.value * choice.span / PHRASE_BARS - JOIN_COST
    if state.position % PHRASE_BARS and choice.kind == "retrieved":
        gain -= OFF_GRID_COST
    if choice.kind == "retrieved":
        gain -= SAME_SONG_COST * sum(title == choice.key[0] for title, _ in state.used)
    holds = state.touch_holds + (choice.touch_holds if choice.kind == "retrieved" else 0)
    if choice.kind == "retrieved" and choice.touch_holds:
        if holds > touch_holds:
            return None
        gain += TOUCH_HOLD_BONUS
    return State(state.position + choice.span, state.score + gain - 0.15 * cost - flow,
                 notes, tuple(groups_by_note[id(note)] for note in notes), frozenset(used),
                 state.placements + (placement,), state.hand_cost + cost, holds)


def _used(state, key):
    title, bar = key
    return any((title, bar + shift) in state.used for shift in range(-3, 4))


def _repeat_choice(state, item):
    """Copy what the chart already holds at a repeat's source bars."""
    source, target = _bar_beats(item["source_bar"]), _bar_beats(item["target_bar"])
    end = source + _bar_beats(item["bars"])
    notes = tuple(note for note in state.notes if source <= note.beat < end)
    if not notes:
        return None
    moved = tuple(transform_notes(list(notes), shift=target - source))
    return Choice(item["bars"], moved, f"repeat of bar {item['source_bar']}", ("repeat", item["target_bar"]),
                  1.2 + item["similarity"], kind="repeat", similarity=item["similarity"])


def compose_from_references(index, bars, when, level, tempo, first, duration, *, excluded=(), end=None,
                            touch_holds=0, targets=None, onsets=None, log=lambda message: None):
    """Notes for the whole song from reference phrases, and a report of where each came from.

    `targets`, when given, holds the notes per second each bar should have
    (see `intensity.py`); phrases are then chosen to match it. `onsets`, sorted
    seconds of audible onsets, keeps copied rhythms on this song's music."""
    timing = _LayoutTiming(ChartData(tempo, []), first, {})
    _ACTIONS.clear()
    planned = sorted(Fraction(moment["beat_tick"], when["ticks_per_beat"]) for moment in when["moments"])
    cutoff = end if end is not None else duration
    last_bar = len(bars)
    while last_bar > 0 and timing.audio_seconds(_bar_beats(last_bar)) > cutoff + 1e-6:
        last_bar -= 1
    repeats = {item["target_bar"]: item for item in copied_repeats(repeat_plan(bars))}
    choices_at = {}
    parsed = {}

    def choices(bar, wide=False):
        key = (bar, wide)
        if key not in choices_at:
            found = block_choices(index, bars[:last_bar], bar, planned, level, tempo, timing, excluded, wide=wide,
                                  cache=parsed, touch_holds=touch_holds, targets=targets, onsets=onsets)
            choices_at[key] = found[:CHOICES * 3]
        return choices_at[key]

    def search():
        frontier = {0: [State(0, 0.0)]}
        block = 0
        finished = []
        for position in range(0, last_bar + 1):
            states = sorted(frontier.pop(position, []), key=lambda state: -state.score)[:BEAM]
            if not states:
                continue
            if position >= last_bar:
                finished.extend(states)
                continue
            hits = [beat for beat in planned if _bar_beats(position) <= beat < _bar_beats(position + 1)]
            for state in states:
                block += 1
                options = []
                if position in repeats:
                    repeat = _repeat_choice(state, repeats[position])
                    if repeat is not None:
                        options.append(repeat)
                found = [choice for choice in choices(position)
                         if not _used(state, choice.key)][:CHOICES]
                options.extend(found)
                extended = 0
                for choice in options:
                    if position + choice.span > last_bar:
                        continue
                    kept = 0
                    order = TRANSFORMS if choice.kind == "retrieved" else ((0, True), (0, False), (4, False), (4, True))
                    for transform in order:
                        child = _extend(state, choice, transform, block, timing, touch_holds)
                        if child is None:
                            continue
                        frontier.setdefault(child.position, []).append(child)
                        kept += 1
                        extended += 1
                        if kept >= TRANSFORMS_PER_CHOICE:
                            break
                if not extended and hits:
                    for choice in [c for c in choices(position, wide=True)
                                   if not _used(state, c.key)][:CHOICES]:
                        if position + choice.span > last_bar:
                            continue
                        child = next((child for transform in TRANSFORMS
                                      if (child := _extend(state, choice, transform, block, timing, touch_holds)) is not None), None)
                        if child is not None:
                            frontier.setdefault(child.position, []).append(child)
                            extended += 1
                            break
                # A bar can stay empty: free when it has no planned hits, costly otherwise.
                rest = State(position + 1, state.score - 0.6 * len(hits), state.notes, state.groups, state.used,
                             state.placements + (({"kind": "empty", "target_bar": position, "bars": 1,
                                                   "planned_hits": len(hits),
                                                   "target_nps": None if targets is None
                                                   else round(float(targets[position]), 2)},) if hits else ()),
                             state.hand_cost, state.touch_holds)
                frontier.setdefault(position + 1, []).append(rest)
        if not finished:
            return None
        return max(finished, key=lambda state: state.score)

    best = search()
    if best is None:
        raise ValueError("no reference arrangement reached the end of the song")
    chart = ChartData(tempo, list(best.notes)).canonical()
    retrieved = [item for item in best.placements if item["kind"] == "retrieved"]
    covered = sum(item["bars"] for item in best.placements if item["kind"] in {"retrieved", "repeat"})
    with_hits = len({int(beat // BEATS_PER_BAR) for beat in planned if beat < _bar_beats(last_bar)})
    report = {
        "reference_only": True,
        "phrase_reuse": [item for item in best.placements if item["kind"] != "empty"],
        "empty_bars_with_planned_hits": [item for item in best.placements if item["kind"] == "empty"],
        "bars_from_references": covered, "bars_with_planned_hits": with_hits,
        "reference_songs": len({item["source"].split(" [")[0] for item in retrieved}),
        "note_count": len(chart.notes),
        "note_types": _types(chart.notes),
        "hand_cost": round(best.hand_cost, 3),
    }
    if targets is not None:
        notes_per_bar = np.zeros(last_bar)
        for note in chart.notes:
            if int(note.beat // BEATS_PER_BAR) < last_bar:
                notes_per_bar[int(note.beat // BEATS_PER_BAR)] += 1
        seconds = np.array([BEATS_PER_BAR * 60 / chart.bpm_at(_bar_beats(bar)) for bar in range(last_bar)])
        achieved = notes_per_bar / seconds
        active = slice(*(lambda found: (found[0], found[-1] + 1) if len(found) else (0, 0))(np.flatnonzero(achieved)))
        report["density"] = {
            "target_mean": round(float(np.mean(targets[:last_bar][active])), 2),
            "target_p90": round(float(np.percentile(targets[:last_bar][active], 90)), 2),
            "achieved_mean": round(float(np.mean(achieved[active])), 2),
            "achieved_p90": round(float(np.percentile(achieved[active], 90)), 2),
            "correlation": round(float(np.corrcoef(targets[:last_bar][active], achieved[active])[0, 1]), 3),
        }
    return TimedChart(chart, first, {}), report


def _types(notes):
    counts = {}
    for note in notes:
        name = type(note).__name__.lower()
        counts[name] = counts.get(name, 0) + 1
    return counts

"""Charts built entirely from phrases of authored charts.

The timing planner still says where the song has hits, and MERT bar vectors say
how each bar sounds. Every note comes from a phrase of an authored chart: a beam
search walks the song bar by bar, choosing for each block a reference phrase
(and a rotation or mirror of it) that sounds alike, matches the planned hits
and density, and joins its neighbours playably. Clashes inside one phrase are
how its charter wrote it; clashes between two phrases are not allowed.
"""

from bisect import bisect_left
from dataclasses import dataclass, field
from fractions import Fraction
from math import log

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
SEARCH = 160                          # nearest phrases examined per block and scale
WIDE_SEARCH = 1200                    # when nothing close fits
CHOICES = 10                          # candidates per block carried into the search
BEAM = 5                              # partial charts kept per bar position
TRANSFORMS = ((0, False), (0, True), (2, False), (6, False), (4, False), (2, True), (6, True), (4, True))
TRANSFORMS_PER_CHOICE = 2             # valid transforms of one phrase kept per state
LEVELS = 1.5                          # reference chart level within this of the target
WIDE_LEVELS = 2.5
TEMPO = 0.08
MIN_SIMILARITY = 0.25
MIN_AGREEMENT = 0.25
WINDOW_SECONDS = 2.5                  # earlier notes checked against a new phrase
REPAIRS = 12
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
    banned: frozenset = field(default_factory=frozenset)
    touch_holds: int = 0


def _bar_beats(bar):
    return Fraction(BEATS_PER_BAR * bar)


def _steady(tempo, start, end):
    return not any(start < beat < end for beat, _ in tempo)


def _value(similarity, agreement, density, level_gap, scale):
    """How well a phrase fits a block: sound, planned hits, density, level."""
    return (similarity + 1.5 * agreement - 0.5 * abs(log(density)) - 0.15 * level_gap
            - (0.05 if scale != 1 else 0.0))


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


def block_choices(index, bars, bar, planned, level, tempo, timing, excluded, *, wide=False, cache=None,
                  touch_holds=0):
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
            if len(ours) < 2:
                continue
            bpm = chart.bpm_at(start)
            limit = WIDE_LEVELS if wide else LEVELS
            for similarity, entry in index.query(bars[bar:bar + part].mean(0), top=WIDE_SEARCH if wide else SEARCH,
                                                 exclude_titles=excluded):
                if similarity < (0.0 if wide else MIN_SIMILARITY):
                    break
                if abs(entry["level"] - level) > limit or abs(entry["bpm"] * scale / bpm - 1) > TEMPO:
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
                if not notes:
                    continue
                theirs = {note.beat for note in notes}
                agreement = len(ours & theirs) / len(ours | theirs)
                if agreement < (0.1 if wide else MIN_AGREEMENT):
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
                                    _value(similarity, agreement, len(theirs) / len(ours),
                                           abs(entry["level"] - level), scale),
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
    schedules = _schedule(actions, EMPTY_HANDS)
    if not schedules or len(schedules[0][2]) != len(actions):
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
    holds = state.touch_holds + (choice.touch_holds if choice.kind == "retrieved" else 0)
    if choice.kind == "retrieved" and choice.touch_holds:
        if holds > touch_holds:
            return None
        gain += TOUCH_HOLD_BONUS
    return State(state.position + choice.span, state.score + gain - 0.15 * cost - flow,
                 notes, tuple(groups_by_note[id(note)] for note in notes), frozenset(used),
                 state.placements + (placement,), state.hand_cost + cost, state.banned, holds)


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
                            touch_holds=0, log=lambda message: None):
    """Notes for the whole song from reference phrases, and a report of where each came from."""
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
                                  cache=parsed, touch_holds=touch_holds)
            choices_at[key] = found[:CHOICES * 3]
        return choices_at[key]

    def search(banned=frozenset()):
        frontier = {0: [State(0, 0.0, banned=banned)]}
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
                         if not _used(state, choice.key) and (position, choice.key) not in banned][:CHOICES]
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
                                   if not _used(state, c.key) and (position, c.key) not in banned][:CHOICES]:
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
                                                   "planned_hits": len(hits)},) if hits else ()),
                             state.hand_cost, state.banned, state.touch_holds)
                frontier.setdefault(position + 1, []).append(rest)
        if not finished:
            return None
        return max(finished, key=lambda state: state.score)

    banned = frozenset()
    best = search()
    for attempt in range(REPAIRS):
        failing = _first_unplayable(best, timing)
        if failing is None:
            break
        log(f"repair {attempt + 1}: block at bar {failing['target_bar']} ({failing.get('source')}) does not join")
        banned = banned | {(failing["target_bar"], _source_key(failing))}
        best = search(banned)
    else:
        if _first_unplayable(best, timing) is not None:
            raise ValueError("no reference arrangement passed the full hand check")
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
    return TimedChart(chart, first, {}), report


def _source_key(placement):
    source = placement.get("source", "")
    title, _, rest = source.rpartition(" [")
    if not title:
        return ("repeat", placement["target_bar"])
    bar = int(rest.split("bar ")[1].split(" ")[0].split(",")[0])
    return (title, bar)


def _types(notes):
    counts = {}
    for note in notes:
        name = type(note).__name__.lower()
        counts[name] = counts.get(name, 0) + 1
    return counts


def _first_unplayable(state, timing):
    """The first placed block after which the whole chart no longer has a hand schedule."""
    placements = [item for item in state.placements if item["kind"] in {"retrieved", "repeat"}]
    notes = list(state.notes)
    if not notes:
        return None
    actions = _actions(ChartData(timing.chart.tempo, notes).canonical().notes, timing)
    schedules = _schedule(actions, EMPTY_HANDS)
    if schedules and len(schedules[0][2]) == len(actions):
        return None
    low, high = 0, len(placements)
    while low < high:
        middle = (low + high) // 2
        end = _bar_beats(placements[middle]["target_bar"] + placements[middle]["bars"])
        prefix = [note for note in notes if note.beat < end]
        actions = _actions(ChartData(timing.chart.tempo, prefix).canonical().notes, timing)
        schedules = _schedule(actions, EMPTY_HANDS)
        if schedules and len(schedules[0][2]) == len(actions):
            low = middle + 1
        else:
            high = middle
    return placements[min(low, len(placements) - 1)]

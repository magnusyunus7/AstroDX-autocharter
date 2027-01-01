"""Assign relative motifs to the ring and construct a two-hand schedule."""

from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, lru_cache
from itertools import chain, groupby, islice, pairwise, product
from math import dist, isfinite
from random import Random

from astrodx.chart.ir import GRID, ChartData, Hold, Path, Segment, SENSOR_GROUPS, Slide, Tap, Touch, TouchHold, valid_grand_v
from astrodx.chart.maidata import TimedChart
from astrodx.patterns.motifs import MIRROR, PATTERN_MEMORY_BARS, SIMPLE_SLIDES, movement_signature

from .rules import (CONTACT, EPSILON, HOLD_HAND_RECOVERY, QUICK_SLIDE, SLIDE_HAND_RECOVERY, SPLASH_TRAIL,
                    forced_short_anchors, has_pad_conflict,
                    slide_duration, slide_landing_gap)

from .repeats import repeat_allowed, run_contact, tap_history, tap_groups
from .slide_style import MIRRORED, group_preference, ranked_routes, star_preference
from .techniques import paired_slide_cells, preserve_surroundings, technique_options
from .touch import point, slide_touch_ranges, turn_fraction
from .transform import transform_notes

TRAVEL_PER_BUTTON = 0.012
GRAND_V_MIN_TRAVEL_SECONDS = 0.27
LAYOUT_BEAM = 4
HAND_BEAM = 4
MOTIF_VARIATION_LIMIT = 8
RAPID_TAP_VARIATION_LIMIT = 6
RAPID_TAP_GAP_SECONDS = 0.16
QUICK_RETURN_COST = 0.22
# Time a hand has between finishing one action and starting the next, when it must
# move two or more buttons. In 103 authored Master charts (levels 13-15) the fastest
# twentieth of such moves leave about 0.04 s (two buttons) and 0.06 s (three or
# more), and a quarter leave under 0.10 s. Moves below the floor are unplayable;
# moves under the comfortable gap cost more, so layouts keep room to shift hands.
HAND_SHIFT_FLOOR = {2: 0.04}
HAND_SHIFT_FAR_FLOOR = 0.06
HAND_SHIFT_COMFORT = 0.10
HAND_SHIFT_COST = 0.35
MOTIF_VARIATION_EXTRA_COST = 0.25
# Section-paced charts weigh a whole hand-over: how hard the move is in the time there is, whose half the button
# is on, and whether the arms end up crossed. Seconds a hand needs to act again, still and per ring radius, from
# 553,000 same-hand moves of official charts (autochart/player.py); a move that takes all of its time costs 1.
MOVE_SECONDS, MOVE_SECONDS_PER_RADIUS = 0.0107, 0.0583
# How rarely the left hand presses buttons 1 to 8 in official charts, scaled to 1; the right hand mirrors it.
FAR_SIDE = (0.47, 0.99, 0.94, 0.26, 0.08, 0.01, 0.0, 0.08)
FAR_SIDE_COST = 0.5
# Arms cross when the left hand is this far to the right of the right hand, in ring radii. In hand videos a hand
# that had ended a slide on the far side was home 0.65 s later, unless its next slide started from there.
CROSSED_BY = 0.35
CROSSED_COST = 0.5
HOME_SECONDS = 0.65
# Until then such a hand takes no other hit, and the other hand keeps off the buttons beyond it.
DEEP_END = 0.9                  # of FAR_SIDE: the middle buttons of the other half
DEEP_END_COST = 1.0
# An added slide takes the easiest hand-over among the first routes drawn from authored charts. A later route has
# to be easier by this much per place, so that the mix of routes stays theirs.
SLIDE_ROUTES_WEIGHED = 4
SLIDE_ROUTE_COST = 0.15
TRIPLET_SLIDE_DURATIONS = (Fraction(1, 6), Fraction(1, 3))
SLOW_SLIDE_WAITS = (Fraction(1), Fraction(5, 6), Fraction(3, 4), Fraction(2, 3))


@dataclass(frozen=True)
class Action:
    start: float
    end: float
    button: int
    destination: int
    kind: str
    recovery: float = 0.0
    pad_gap: float = 0.0
    waypoint: tuple[int, float, float] | None = None
    handoffs: tuple[tuple[int, float, float], ...] = ()
    affinity: tuple[Fraction, int] | None = None
    sweep: tuple[tuple[int, float, float], ...] = ()
    sensor: str | None = None
    touch_sweep: tuple[tuple[str, float, float], ...] = ()
    linked: bool = False            # cost this action as part of a hand-over (section-paced charts)


@dataclass(frozen=True)
class Hand:
    until: float = -1.0
    button: int = -1
    sensor: str | None = None
    slid: bool = False              # got there on a slide (section-paced charts)


EMPTY_HANDS = (Hand(), Hand())


@dataclass(frozen=True)
class Layout:
    cost: float = 0
    hands: tuple[Hand, Hand] = EMPTY_HANDS
    notes: tuple = ()
    schedule: tuple = ()
    adjustments: tuple = ()
    dropped: int = 0
    techniques: tuple = ()
    # (beat, start button) of slides copied from authored charts: they keep the
    # reference's shapes and speeds, so only shape validity is checked, not the
    # limits that keep generated slides simple.
    authored: frozenset = frozenset()
    # Beat ranges [start, end) copied from authored charts (or copies of them);
    # later passes leave their notes as written.
    locked: tuple = ()


class _LayoutTiming(TimedChart):
    linked_hands = False

    @cached_property
    def _cached_audio_seconds(self):
        return lru_cache(maxsize=4096)(super().audio_seconds)

    def audio_seconds(self, beat):
        return self._cached_audio_seconds(beat)


def _distance(a, b):
    return min((a - b) % 8, (b - a) % 8)


@lru_cache(maxsize=None)
def _far_side(button, side):
    return FAR_SIDE[button if side == 0 else 7 - button]


def _ended_deep(hand, side, now):
    return (hand.slid and hand.until + HOME_SECONDS > now and not hand.sensor
            and _far_side(hand.button, side) >= DEEP_END)


def _hand_over_cost(hands, action, side):
    """What it takes one hand to go on from where it is, and whether the arms cross while the other is still there."""
    hand, other = hands[side], hands[1 - side]
    to = point(action.button, action.sensor)
    far = 0.0 if action.sensor == "C" else _far_side(action.button, side)
    cost = 0.0
    if hand.button != -1:
        # `until` holds the time a finger stays down; the official figures count from press to press.
        free = max(0.03, action.start - hand.until + CONTACT)
        needed = MOVE_SECONDS + MOVE_SECONDS_PER_RADIUS * dist(point(hand.button, hand.sensor), to)
        cost += (needed / free) ** 2
        if (not hand.sensor and hand.until + HOME_SECONDS > action.start
                and _distance(hand.button, action.button) <= 1
                and (action.kind == "slide" or (action.kind == "star" and hand.slid))):
            far = 0.0           # already there from its last slide, or its star: the next slide takes it on
        elif _ended_deep(hand, side, action.start):
            cost += DEEP_END_COST
    cost += FAR_SIDE_COST * far
    if other.button != -1 and other.until + HOME_SECONDS > action.start:
        across = to[0] - point(other.button, other.sensor)[0]
        if (across if side == 0 else -across) > CROSSED_BY:
            cost += DEEP_END_COST if _ended_deep(other, 1 - side, action.start) else CROSSED_COST
    return cost


def _hand_cost(hands, action, side, floors=None):
    hand = hands[side]
    other = hands[1 - side]
    if ((other.button, other.sensor) == (action.button, action.sensor)
            and other.until > action.start + EPSILON):
        return None
    movement = 0
    if hand.button != -1:
        if hand.sensor or action.sensor:
            movement = 2 * dist(point(hand.button, hand.sensor), point(action.button, action.sensor))
        else:
            movement = _distance(hand.button, action.button)
    travel = max(0, movement - 1) * TRAVEL_PER_BUTTON
    if action.start + EPSILON < hand.until + travel:
        return None
    shift = 0.0
    if hand.button != -1 and movement >= 2 and not (hand.sensor or action.sensor):
        free = action.start - hand.until
        near, far = floors if floors is not None else (HAND_SHIFT_FLOOR, HAND_SHIFT_FAR_FLOOR)
        if free + EPSILON < near.get(int(movement), far):
            return None
        # Farther moves need more room, so the cost grows with the distance.
        shift = HAND_SHIFT_COST * (movement - 1) * max(0.0, HAND_SHIFT_COMFORT - free) / HAND_SHIFT_COMFORT
    if action.linked:
        return _hand_over_cost(hands, action, side)
    away = action.sensor != "C" and (action.button >= 4) == (side == 1)
    return 0.075 * movement + 0.18 * away + shift


def _hand_after(action):
    return Hand(action.end + action.recovery, action.destination, action.sensor,
                action.linked and action.kind == "slide")


def _replace_hand(hands, side, action):
    replacement = _hand_after(action)
    return (replacement, hands[1]) if side == 0 else (hands[0], replacement)


def _schedule(actions, initial_hands, floors=None):
    """The cheapest hand assignments; `floors` overrides the shift floors (near, far)."""
    affinities = any(action.affinity is not None for action in actions)
    states = [(0.0, initial_hands, ())]
    for action in actions:
        candidates = {}
        group, opposite = action.affinity if action.affinity is not None else (None, 0)
        replacement = _hand_after(action)
        for total, hands, used in states:
            sides = (0, 1)
            if affinities:
                assigned = {prior.affinity[0]: hand ^ prior.affinity[1] for prior, hand in used
                            if prior.affinity is not None}
                if group in assigned:
                    sides = (assigned[group] ^ opposite,)
                assigned_key = tuple(assigned.items())
            for side in sides:
                cost = _hand_cost(hands, action, side, floors)
                if cost is None:
                    continue
                updated = (replacement, hands[1]) if side == 0 else (hands[0], replacement)
                key = (updated, assigned_key, side if action.affinity is not None else None) if affinities else updated
                score = total + cost
                old = candidates.get(key)
                if old is None or score < old[0]:
                    candidates[key] = (score, updated, used + ((action, side),))
        states = sorted(candidates.values(), key=lambda item: item[0])[:HAND_BEAM]
        if not states:
            break
    return states


def _segment_sweep(segment, source, start, end):
    """Estimate when a slide hand covers each outer pad along the route."""
    target = segment.end - 1
    width = min(CONTACT / 2, (end - start) / 2)
    yield source, start, start + width
    clockwise = (target - source) % 8
    if segment.shape in {"cw", "ccw", "^"}:
        direction = 1 if segment.shape == "cw" or (segment.shape == "^" and clockwise < 4) else -1
        steps = ((target - source) * direction) % 8 or 8   # back to its own pad: a full circle
        per_pad = (end - start) / steps
        margin = min(per_pad / 2, max(CONTACT / 2, per_pad / 3))
        for step in range(1, steps):
            center = start + step * per_pad
            # A tap on this pad shortly after the star passes is already open for
            # early judgment, so the sliding hand would splash it.
            yield (source + step * direction) % 8, center - margin, center + max(margin, SPLASH_TRAIL)
    if segment.shape == "V":
        mid = segment.mid - 1
        turn = start + (end - start) * turn_fraction(source, mid, target)
        yield mid, max(start, turn - width), min(end, turn + width)
    yield target, end - width, end


def _path_sweep(path, source, start, end, seconds_per_beat):
    if path.segments[0].length is None:
        # Shared Festival timing has no explicit turn time. Protect the union
        # of the two routes for the whole swipe.
        pads = set()
        for segment in path.segments:
            pads.update(pad for pad, _, _ in _segment_sweep(segment, source, start, end))
            source = segment.end - 1
        return tuple((pad, start, end) for pad in sorted(pads))
    sweep = []
    for segment in path.segments:
        stop = start + float(segment.length) * seconds_per_beat
        sweep.extend(_segment_sweep(segment, source, start, stop))
        source, start = segment.end - 1, stop
    return tuple(sweep)


def _path_touch_sweep(path, source, start, end, seconds_per_beat):
    for segment in path.segments:
        target = segment.end - 1
        mid = segment.mid - 1 if segment.mid is not None else None
        ranges = slide_touch_ranges(segment.shape, source, target, mid)
        if path.segments[0].length is None:
            for sensor, _, _ in ranges:
                yield sensor, start, end
        else:
            duration = float(segment.length) * seconds_per_beat
            for sensor, entry, exit in ranges:
                yield sensor, start + entry * duration, start + exit * duration
            start += duration
        source = target


def _moment_actions(note, timing):
    start = timing.audio_seconds(note.beat)
    if isinstance(note, Tap):
        return [Action(start, start + CONTACT, note.button - 1, note.button - 1, "tap")]
    if isinstance(note, Touch):
        button = int(note.sensor[1]) - 1 if note.sensor != "C" else 0
        return [Action(start, start + CONTACT, button, button, "touch", sensor=note.sensor)]
    bpm = timing.chart.bpm_at(note.beat)
    seconds_per_beat = 60 / bpm
    if isinstance(note, TouchHold):
        # One hand stays on the sensor for the whole hold.
        button = int(note.sensor[1]) - 1 if note.sensor != "C" else 0
        end = start + float(note.length) * seconds_per_beat
        return [Action(start, max(start + CONTACT, end), button, button, "touch", HOLD_HAND_RECOVERY,
                       sensor=note.sensor)]
    if isinstance(note, Hold):
        end = start + float(note.length) * seconds_per_beat
        return [Action(start, max(start + CONTACT, end), note.button - 1, note.button - 1, "hold", HOLD_HAND_RECOVERY)]
    path = note.paths[0]
    travel = start + float(path.wait) * seconds_per_beat
    finish = travel + float(path.travel_beats) * seconds_per_beat
    source, destination = note.start - 1, path.segments[-1].end - 1
    sweep = _path_sweep(path, source, travel, finish, seconds_per_beat)
    touch_sweep = tuple(_path_touch_sweep(path, source, travel, finish, seconds_per_beat))
    waypoint = None
    if len(path.segments) == 2:
        first = path.segments[0]
        # A total-duration path does not specify the time of the turn.
        entry, exit = travel, finish
        if first.length is not None:
            turn = travel + float(first.length) * seconds_per_beat
            entry, exit = max(travel, turn - CONTACT / 2), min(finish, turn + CONTACT / 2)
        waypoint = (first.end - 1, entry, exit)
    # The note's Simai duration uses its head BPM. Clearance applies on the
    # chart grid at the landing, which can be in a different tempo segment.
    landing_gap = slide_landing_gap(timing.bpm_at_audio_time(finish + EPSILON))
    if travel - start < CONTACT:
        return [Action(start, max(start + CONTACT, finish), source, destination, "slide", SLIDE_HAND_RECOVERY,
                       landing_gap, waypoint, sweep=sweep, touch_sweep=touch_sweep)]
    return [Action(start, start + CONTACT, source, source, "star"),
            Action(travel, finish, source, destination, "slide", SLIDE_HAND_RECOVERY, landing_gap,
                   waypoint, sweep=sweep, touch_sweep=touch_sweep)]


def _slide_launch(note, timing):
    """Seconds at which a slide's star starts moving, or None if it moves at once."""
    start = timing.audio_seconds(note.beat)
    travel = start + float(note.paths[0].wait) * 60 / timing.chart.bpm_at(note.beat)
    return travel if travel - start >= CONTACT else None


def _launch_contacts(notes, timing):
    """(seconds, pad) where a waiting star starts to move."""
    launches = set()
    for note in notes:
        if isinstance(note, Slide) and note.paths:
            travel = _slide_launch(note, timing)
            if travel is not None:
                launches.add((round(travel, 6), note.start))
    return launches


def _is_trigger(note, timing, launches):
    """A tap on a waiting star's pad as it starts to move is the press that drags it."""
    return (isinstance(note, Tap) and bool(launches)
            and (round(timing.audio_seconds(note.beat), 6), note.button) in launches)


def _actions(notes, timing, techniques=()):
    launches = _launch_contacts(notes, timing)
    merges = {}
    affinity = {}
    for technique in techniques:
        if technique.name == "continuous":
            merges.update(dict.fromkeys(technique.beats, technique.beats[0]))
        else:
            for i in range(0, len(technique.beats), 3):
                start, middle, _ = technique.beats[i:i + 3]
                hand_group = (technique.beats[0], i // 3)
                affinity.update({start: hand_group, middle: hand_group})
    actions = []
    linked = {}
    for note in notes:
        if _is_trigger(note, timing, launches):
            continue
        for action in _moment_actions(note, timing):
            if isinstance(note, Slide) and note.beat in merges and action.kind == "slide":
                linked.setdefault(merges[note.beat], []).append(action)
            else:
                actions.append(replace(action, affinity=affinity[note.beat])
                               if note.beat in affinity else action)
    for parts in linked.values():
        if len(parts) not in (2, 3) or any(left.destination != right.button or abs(left.end - right.start) > EPSILON
                                  for left, right in zip(parts, parts[1:])):
            raise ValueError("continuous slide bodies must meet at the same pad and time")
        first, last = parts[0], parts[-1]
        turns = tuple((part.destination, part.end - CONTACT / 2, part.end + CONTACT / 2) for part in parts[:-1])
        actions.append(replace(first, end=last.end, destination=last.destination,
                               pad_gap=last.pad_gap, handoffs=turns,
                               sweep=tuple(contact for part in parts for contact in part.sweep),
                               touch_sweep=tuple(contact for part in parts for contact in part.touch_sweep)))
    if getattr(timing, "linked_hands", False):
        actions = [replace(action, linked=True) for action in actions]
    return sorted(actions, key=lambda action: (action.start, action.end, action.button, action.destination))


def _carry(layout, since):
    return [action for action, _ in layout.schedule
            if action.kind in {"hold", "slide", "touch"} and action.end + action.pad_gap + EPSILON >= since]


def _last_single(notes):
    if not notes or not isinstance(notes[-1], (Tap, Touch)):
        return None
    if len(notes) > 1 and notes[-2].beat == notes[-1].beat:
        return None
    return notes[-1]


def _quiet_contact(note):
    if isinstance(note, Tap):
        return note.button
    return note.sensor if isinstance(note, Touch) and note.sensor != "C" else None


# Consecutive single taps within half a beat in 1,288 authored Master charts
# (levels 13-14+): 53% step to a neighbouring button, 16% two buttons, 10%
# three, 5% across, 15% repeat the button. Joining two motifs costs the log of
# how much rarer its step is than a neighbouring one.
FLOW_STEP_COST = {0: 1.25, 1: 0.0, 2: 1.2, 3: 1.7, 4: 2.3}
FLOW_COST = 0.12
FLOW_WINDOW = Fraction(1, 2)


def _flow_cost(previous, notes):
    """Cost of the step from the last single tap before a motif to its first single tap."""
    if previous is None or not isinstance(previous, Tap) or not notes:
        return 0.0
    first = notes[0].beat
    if first - previous.beat > FLOW_WINDOW:
        return 0.0
    at_first = [note for note in notes if note.beat == first]
    if len(at_first) != 1 or not isinstance(at_first[0], Tap):
        return 0.0
    distance = (at_first[0].button - previous.button) % 8
    return FLOW_COST * FLOW_STEP_COST[min(distance, 8 - distance)]


def _quiet_repeat(previous, notes, quiet):
    if not quiet:
        return 0
    penalty = 0
    for _, notes_at_anchor in groupby(notes, key=lambda note: note.beat):
        current = _last_single(tuple(notes_at_anchor))
        contact = _quiet_contact(current)
        if contact is not None and current.beat in quiet and contact == _quiet_contact(previous):
            penalty += 0.55
        previous = current
    return penalty


def _ring(position, shift, mirror):
    if not isinstance(position, int) or not 0 <= position < 8:
        raise ValueError("relative ring positions must be integers from 0 to 7")
    return (mirror * position + shift) % 8 + 1


def _make_notes(anchors, groups, motif_scale, rotation, mirror, timing, simplify, short):
    if len(groups) != len(anchors):
        raise ValueError("a motif must match the number of WHEN anchors")
    notes = []
    for (beat, _), group in zip(anchors, groups, strict=True):
        if not 1 <= len(group) <= 2:
            raise ValueError("the starter vocabulary supports one or two gestures per anchor")
        for gesture in group:
            button = _ring(gesture["ring_offset"], rotation, mirror)
            flags = gesture.get("flags", "")
            brk, ex = "b" in flags, "x" in flags
            kind = gesture["kind"]
            if kind not in {"tap", "hold", "slide", "touch"}:
                raise ValueError("unsupported gesture")
            if kind == "tap" or simplify:
                note = Tap(beat, button, brk, ex)
            elif kind == "touch":
                sensor = gesture["sensor_group"]
                if sensor in SENSOR_GROUPS:
                    if mirror == -1 and sensor in {"D", "E"}:
                        button = button % 8 + 1
                    sensor += str(button)
                elif sensor != "C":
                    raise ValueError("unsupported touch sensor")
                note = Touch(beat, sensor, "f" in flags, ex)
            else:
                duration = Fraction(gesture["duration_ticks"], motif_scale)
                if duration <= 0:
                    raise ValueError("sustained gestures require a positive duration")
                if kind == "hold":
                    note = Hold(beat, button, duration, brk, ex)
                else:
                    wait = Fraction(gesture["wait_ticks"], motif_scale)
                    if wait < 0:
                        raise ValueError("slide wait cannot be negative")
                    records = gesture.get("segments")
                    if records:
                        if len(records) != 2:
                            raise ValueError("a festival slide needs two segments")
                    else:
                        if gesture["shape"] != "V":
                            bpm = timing.chart.bpm_at(beat)
                            if not (bpm < 90 and gesture.get("triplet_release") and duration in TRIPLET_SLIDE_DURATIONS):
                                duration = slide_duration(duration, bpm, beat in short)
                        records = [{**gesture, "duration_ticks": duration * motif_scale}]
                    source = button
                    segments = []
                    for index, record in enumerate(records):
                        end = _ring(record["end_ring_offset"], rotation, mirror)
                        shape = record["shape"] if mirror == 1 else MIRROR.get(record["shape"], record["shape"])
                        ticks = record["duration_ticks"]
                        length = Fraction(ticks, motif_scale) if ticks is not None else None
                        if shape not in SIMPLE_SLIDES or end == source or (
                            length is None and (index != 0 or len(records) != 2)
                        ) or (length is not None and length <= 0):
                            raise ValueError("unsupported slide segment")
                        mid = None
                        if shape == "V":
                            mid = _ring(record["mid_ring_offset"], rotation, mirror)
                            if not valid_grand_v(source, mid, end):
                                raise ValueError("invalid grand V route")
                        segments.append(Segment(shape, end, mid=mid, length=length))
                        source = end
                    path = Path(tuple(segments), wait, "B" in flags)
                    if path.travel_beats != duration:
                        raise ValueError("slide segment durations must match the total travel duration")
                    note = Slide(beat, button, (path,), brk=brk, ex=ex)
            notes.append(note)
    return tuple(notes)


def _ordinary_slide_span(start, segment):
    clockwise = (segment.end - start) % 8
    counterclockwise = (start - segment.end) % 8
    return {"cw": clockwise, "ccw": counterclockwise}.get(segment.shape, min(clockwise, counterclockwise))


def _crosses(note):
    """Whether a slide runs straight to the button across the ring, in half a beat or more."""
    if not isinstance(note, Slide) or len(note.paths[0].segments) != 1:
        return False
    path, segment = note.paths[0], note.paths[0].segments[0]
    return path.travel_beats >= QUICK_SLIDE and segment.shape == "-" and (segment.end - note.start) % 8 == 4


def _authored_key(note):
    return (note.beat, note.start) if isinstance(note, Slide) else None


def _slide_spans(note, timing, authored=frozenset()):
    if not isinstance(note, Slide):
        return True
    start = note.start
    path = note.paths[0]
    if _authored_key(note) in authored:
        for segment in path.segments:
            if segment.shape == "V" and not valid_grand_v(start, segment.mid, segment.end):
                return False
            start = segment.end
        return True
    total_span = 0
    for segment in path.segments:
        if segment.shape == "V":
            if not valid_grand_v(start, segment.mid, segment.end) or segment.length is None:
                return False
            if float(segment.length) * 60 / timing.chart.bpm_at(note.beat) < GRAND_V_MIN_TRAVEL_SECONDS:
                return False
            span = 2 + _distance(segment.mid, segment.end)
        else:
            span = _ordinary_slide_span(start, segment)
            quick = segment.length is not None and segment.length <= QUICK_SLIDE
            if span < 2 or ((segment.shape == "^" or quick) and span > 3):
                return False
        total_span += span
        start = segment.end
    # A Festival path with one shared duration must fit both segments into it.
    return not (path.segments[0].length is None and path.travel_beats <= QUICK_SLIDE and total_span > 3)


def _nearby_slide_endings(note, timing, shifts):
    path = note.paths[0]
    segment = path.segments[0]
    for shift in shifts:
        end = (segment.end - 1 + shift) % 8 + 1
        adjusted = replace(path, segments=(replace(segment, end=end),))
        if _slide_spans(replace(note, paths=(adjusted,)), timing):
            yield end


def _notes_fit_two_hands(notes, timing, authored=frozenset()):
    if any(not _slide_spans(note, timing, authored) for note in notes):
        return False
    actions = _actions(notes, timing)
    return not has_pad_conflict(actions) and bool(_schedule(actions, EMPTY_HANDS))


def _repair_wide_quick_routes(notes, groups, anchors, motif_scale, timing, quiet):
    fixes = []
    notes_by_gesture = iter(notes)
    for row, group in enumerate(groups):
        for column, gesture in enumerate(group):
            note = next(notes_by_gesture)
            if not isinstance(note, Slide) or note.beat in quiet:
                continue
            path = note.paths[0]
            segment = path.segments[0]
            if (len(path.segments) != 1 or segment.shape == "V" or path.travel_beats > QUICK_SLIDE
                    or _ordinary_slide_span(note.start, segment) <= 3):
                continue
            shifts = (-1, 1, -2, 2)
            if timing.chart.bpm_at(note.beat) < 120:
                shifts += (-3, 3)
            endings = _nearby_slide_endings(note, timing, shifts)
            choices = [(row, column, {**gesture, "end_ring_offset": end - 1}) for end in islice(endings, 2)]
            if choices:
                fixes.append(choices)
    if fixes:
        for combination in islice(product(*fixes), 6):
            adjusted = [list(group) for group in groups]
            for row, column, gesture in combination:
                adjusted[row][column] = gesture
            placed = _make_notes(anchors, adjusted, motif_scale, 0, 1, timing, False, frozenset())
            if _notes_fit_two_hands(placed, timing):
                return adjusted
    return None


def _paired_slide_route_alternatives(notes, groups, anchors, timing, quiet):
    """Keep both heads and durations while looking for nearby paired landings."""
    notes_by_gesture = iter(notes)
    for index, ((beat, _), group) in enumerate(zip(anchors, groups, strict=True)):
        hits = tuple(islice(notes_by_gesture, len(group)))
        if beat in quiet or len(group) != 2:
            continue
        left, right = hits
        if not all(isinstance(note, Slide) and len(note.paths[0].segments) == 1
                   and _slide_spans(note, timing) for note in (left, right)):
            continue
        left_ends = _nearby_slide_endings(left, timing, (-1, 1, -2, 2))
        right_ends = _nearby_slide_endings(right, timing, (-1, 1, -2, 2))
        for left_end, right_end in product(left_ends, right_ends):
            alternative = list(groups)
            alternative[index] = [
                {**group[0], "end_ring_offset": left_end - 1},
                {**group[1], "end_ring_offset": right_end - 1},
            ]
            yield alternative


def motif_window_checker(tempo, first, motif_scale=GRID):
    """Annotate supplied motifs and report whether any playable hold or slide fits."""
    timing = _LayoutTiming(ChartData(tempo, []), first, {})

    def check(motifs, anchors, anchor_scale):
        moments = [(Fraction(row["beat_tick"], anchor_scale), row["seconds"]) for row in anchors]
        quiet = {beat for (beat, _), row in zip(moments, anchors, strict=True)
                 if row.get("phrase") in {"break", "pre-drop"}}
        has_playable_sustain = False
        for motif in motifs:
            try:
                notes = _make_notes(moments, motif["gestures_by_anchor"], motif_scale, 0, 1, timing,
                                    False, frozenset())
            except ValueError:
                motif["playable_on_its_own"] = False
                continue
            playable = _notes_fit_two_hands(notes, timing)
            if not playable:
                repaired = _repair_wide_quick_routes(
                    notes, motif["gestures_by_anchor"], moments, motif_scale, timing, quiet,
                )
                if repaired is not None:
                    motif["gestures_by_anchor"] = repaired
                    motif["quick_route_adapted"] = True
                    playable = True
            if not playable:
                repairs = _paired_slide_route_alternatives(
                    notes, motif["gestures_by_anchor"], moments, timing, quiet,
                )
                for repaired in islice(repairs, 8):
                    placed = _make_notes(moments, repaired, motif_scale, 0, 1, timing, False, frozenset())
                    if _notes_fit_two_hands(placed, timing):
                        motif["gestures_by_anchor"] = repaired
                        motif["paired_route_adapted"] = True
                        playable = True
                        break
            motif["playable_on_its_own"] = playable
            has_playable_sustain |= playable and any(isinstance(note, (Hold, Slide)) for note in notes)
        return has_playable_sustain

    return check


def check_retrieved_motifs(retrieval, tempo, first):
    check = motif_window_checker(tempo, first, retrieval["motif_ticks_per_beat"])
    for window in retrieval["windows"]:
        check(window["alternatives"], window["anchors"], retrieval["when_ticks_per_beat"])


def _place_extra_taps(notes, technique, timing):
    """Move optional taps to reachable pads away from the active slide route."""
    fixed = [note for note in notes if note.beat in technique.beats]
    actions = _actions(fixed, timing, (technique,))
    if has_pad_conflict(actions):
        return None
    result = []
    previous = None
    for note in notes:
        if note.beat not in technique.beats:
            time = timing.audio_seconds(note.beat)
            nearby = [action for action in actions
                      if action.start <= time + CONTACT and action.end + action.pad_gap + EPSILON >= time]
            swept = {pad for action in nearby for pad, start, end in action.sweep
                     if start <= time + CONTACT and end >= time}
            turns = {pad for action in nearby for pad, entry, exit in action.handoffs
                     if entry <= time + 2 * CONTACT and exit >= time - CONTACT}
            preferred = note.button - 1
            last = previous.button - 1 if previous is not None else preferred
            lanes = sorted(range(8), key=lambda pad: (
                _distance(pad, preferred) + 0.6 * _distance(pad, last) + 1.5 * (pad == last)
                + 1.5 * any(_distance(pad, covered) == 1 for covered in swept) + 3 * (pad in turns), pad))
            for lane in lanes:
                tap = Action(time, time + CONTACT, lane, lane, "tap")
                if not has_pad_conflict([*nearby, tap]):
                    actions.append(tap)
                    note = replace(note, button=lane + 1)
                    break
            else:
                return None
        result.append(note)
        previous = note if isinstance(note, Tap) else None
    return tuple(result)


def _recent_ring_contacts(notes, seconds, timing):
    if not notes:
        return set()
    beat = notes[-1].beat
    if seconds - timing.audio_seconds(beat) >= RAPID_TAP_GAP_SECONDS:
        return set()
    pads = set()
    for note in reversed(notes):
        if note.beat != beat:
            break
        if isinstance(note, Slide):
            pads.add(note.start)
        elif isinstance(note, (Tap, Hold)):
            pads.add(note.button)
    return pads


def _layout_candidates(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                       adjustment=None, short=frozenset(), technique=None, repeat_accents=frozenset(),
                       vary_repeats=False, next_anchors=(), relocate_technique_taps=True):
    next_first = next_anchors[0] + EPSILON if next_anchors else float("inf")
    next_second = float("inf")
    if len(next_anchors) == 2 and next_anchors[1] - next_anchors[0] < CONTACT - EPSILON:
        next_second = next_anchors[1] + EPSILON
    variants = []
    seen = set()
    for mirror in (1, -1):
        for rotation in range(8):
            notes = _make_notes(anchors, groups, motif_scale, rotation, mirror, timing,
                                adjustment == "sustains_to_taps", short)
            if not all(_slide_spans(note, timing) for note in notes):
                continue
            if technique is not None and relocate_technique_taps:
                notes = _place_extra_taps(notes, technique, timing)
                if notes is None:
                    continue
            if notes in seen:
                continue
            seen.add(notes)
            actions = _actions(notes, timing, (technique,) if technique else ())
            # Sustained tails and delayed slide bodies must fit the window in seconds,
            # since the meaning of a beat can change at a tempo marker.
            if any(action.kind in {"hold", "slide"} and action.end > boundary + EPSILON for action in actions):
                continue
            if not has_pad_conflict(actions):
                variants.append((notes, actions))
    best = {}
    first_beat = anchors[0][0]
    avoid_quick_returns = first_beat not in quiet and first_beat not in repeat_accents
    for state in states:
        carried = _carry(state, anchors[0][1])
        previous = _last_single(state.notes)
        previous_pads = (_recent_ring_contacts(state.notes, timing.audio_seconds(first_beat), timing)
                         if avoid_quick_returns else set())
        recent = tap_history(state.notes)
        for notes, actions in variants:
            if carried and has_pad_conflict([*carried, *actions]):
                continue
            varied = _fit_repeats(recent, notes, repeat_accents, timing if vary_repeats else None, carried)
            if varied is None:
                continue
            if varied != notes:
                notes = varied
                actions = _actions(notes, timing)
            elif vary_repeats:
                continue
            variety = _quiet_repeat(previous, notes, quiet)
            if first_beat not in repeat_accents:   # an audible repeat may ask for the same pad
                variety += _flow_cost(previous, notes)
            if previous_pads:
                variety += QUICK_RETURN_COST * sum(
                    isinstance(note, Tap) and not note.brk and not note.ex and note.button in previous_pads
                    for note in notes if note.beat == first_beat
                )
            for cost, hands, schedule in _schedule(actions, state.hands):
                first_hand, second_hand = hands[0].until, hands[1].until
                if min(first_hand, second_hand) > next_first or max(first_hand, second_hand) > next_second:
                    continue
                prior = best.get(hands)
                total = state.cost + cost + variety
                if prior is None or (state.dropped, total) < (prior.dropped, prior.cost):
                    changes = ((bar, adjustment),) if adjustment else ()
                    techniques = state.techniques + ((technique,) if technique else ())
                    best[hands] = Layout(total, hands, state.notes + notes, state.schedule + schedule,
                                         state.adjustments + changes, state.dropped, techniques)
    return sorted(best.values(), key=lambda item: (item.dropped, item.cost))[:LAYOUT_BEAM]


def _fit_repeats(history, notes, accents, timing=None, carried=()):
    recent = history.copy()
    varied = list(notes)
    for start, stop in tap_groups(notes):
        mode, tap = run_contact(varied[start:stop], recent)
        if mode == "clear":
            recent.clear()
            continue
        if mode == "pass":
            continue
        if not repeat_allowed(tap, recent, accents):
            if timing is None or mode == "chord":
                return None
            latest = recent[-1].button if recent else tap.button
            for button in sorted(range(1, 9), key=lambda b: (
                _distance(b, latest) + 0.5 * _distance(b, tap.button) + 0.8 * (b == latest), b
            )):
                alternate = replace(tap, button=button)
                if not repeat_allowed(alternate, recent, accents):
                    continue
                varied[start] = alternate
                if not has_pad_conflict([*carried, *_actions(varied, timing)]):
                    tap = alternate
                    break
            else:
                return None
        recent.append(tap)
    return tuple(varied)


def _single_taps(start, anchors, bar, fallback, quiet, repeat_accents, linked=False):
    state = start
    dropped = start.dropped
    adjustments = ((bar, "single_tap_fallback"),) if fallback else ()
    recent = tap_history(state.notes)
    for beat, time in anchors:
        best = None
        carried = _carry(state, time)
        previous = _last_single(state.notes)
        for side in range(2):
            natural = 6 if side == 0 else 1
            current = state.hands[side].button
            nearby = current if current != -1 else natural
            preferred = {natural, nearby, (nearby - 1) % 8, (nearby + 1) % 8}
            for lane in range(8):
                farther = lane not in preferred
                if farther and best is not None and not best[0]:
                    continue
                tap = Tap(beat, lane + 1)
                if not repeat_allowed(tap, recent, repeat_accents):
                    continue
                action = Action(time, time + CONTACT, lane, lane, "tap", linked=linked)
                cost = _hand_cost(state.hands, action, side)
                if cost is None or (carried and has_pad_conflict([*carried, action])):
                    continue
                penalty = _quiet_repeat(previous, (Tap(beat, lane + 1),), quiet)
                item = (farther, cost + penalty + 0.03 * (lane == current), side, lane, action)
                if best is None or item[:4] < best[:4]:
                    best = item
        if best is None:
            dropped += 1
            adjustments += ((bar, f"dropped_anchor:{beat}"),)
            continue
        _, cost, side, lane, action = best
        tap = Tap(beat, lane + 1)
        recent.append(tap)
        state = Layout(state.cost + cost, _replace_hand(state.hands, side, action),
                       state.notes + (tap,), state.schedule + ((action, side),),
                       state.adjustments, techniques=state.techniques)
    return replace(state, adjustments=state.adjustments + adjustments, dropped=dropped)


def _stationary_contact(group):
    contact = next((gesture for gesture in group if gesture["kind"] in {"tap", "touch"}), None)
    return [contact] if contact is not None else [{"kind": "tap", "ring_offset": group[0]["ring_offset"]}]


def _mixed_stationary_backup(primary, alternate):
    """Keep the rhythm of a nearly uniform fallback while adding ring movement."""
    counts = Counter(row[0]["kind"] for row in alternate if len(row) == 1)
    if max(counts["touch"], counts["hold"]) < len(alternate) - 1:
        return None
    mixed = list(alternate)
    for index in range(1, len(mixed), 2):
        row = mixed[index]
        if len(row) == 1 and row[0]["kind"] in {"touch", "hold"} and not row[0].get("flags"):
            gesture = row[0]
            lane = primary[index][0]["ring_offset"] if gesture.get("sensor_group") == "C" else gesture["ring_offset"]
            mixed[index] = [{"kind": "tap", "ring_offset": lane}]
    return mixed if mixed != alternate else None


def _partial_motif(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                   repeat_accents, next_anchors):
    """Salvage independently reachable parts of a motif before a full fallback."""
    if len(anchors) < 6:
        return []
    cut = max(range(3, len(anchors) - 2), key=lambda i: (
        anchors[i - 1][0] // 4 != anchors[i][0] // 4,
        round(anchors[i][1] - anchors[i - 1][1], 6),
        -abs(i - len(anchors) / 2),
    ))
    early, late = anchors[:cut], anchors[cut:]
    late_starts = tuple(seconds for _, seconds in late[:2])
    early_groups, late_groups = groups[:cut], groups[cut:]
    early_plain = [_stationary_contact(group) for group in early_groups]
    late_plain = [_stationary_contact(group) for group in late_groups]
    early_loss = sum(original != plain for original, plain in zip(early_groups, early_plain, strict=True))
    late_loss = sum(original != plain for original, plain in zip(late_groups, late_plain, strict=True))
    early_choices = _layout_candidates(
        states, early, early_groups, timing, motif_scale, boundary, bar, quiet,
        "partial_motif", repeat_accents=repeat_accents, next_anchors=late_starts,
    )
    if early_choices:
        complete = _layout_candidates(
            early_choices, late, late_groups, timing, motif_scale, boundary, bar, quiet,
            repeat_accents=repeat_accents, next_anchors=next_anchors,
        )
        if complete:
            return complete
    options = []
    if early_choices and early_loss and late_loss:
        options.extend((late_loss, state) for state in _layout_candidates(
            early_choices, late, late_plain, timing, motif_scale, boundary, bar, quiet,
            repeat_accents=repeat_accents, next_anchors=next_anchors,
        ))
    if early_loss and late_loss:
        prefix = _layout_candidates(
            states, early, early_plain, timing, motif_scale, boundary, bar, quiet,
            repeat_accents=repeat_accents, next_anchors=late_starts,
        )
        if prefix:
            options.extend((early_loss, state) for state in _layout_candidates(
                prefix, late, late_groups, timing, motif_scale, boundary, bar, quiet,
                "partial_motif", repeat_accents=repeat_accents, next_anchors=next_anchors,
            ))
    return [state for _, state in sorted(options, key=lambda item: (item[1].dropped, item[0], item[1].cost))[:LAYOUT_BEAM]]


def _verify(layout, timing, duration, repeat_accents):
    actions = _actions(layout.notes, timing, layout.techniques)
    if not actions:
        raise ValueError("arrangement contains no notes")
    if _fit_repeats(tap_history(()), layout.notes, repeat_accents) is None:
        raise ValueError("arrangement contains a long tap repeat without an audible pulse")
    if not all(_slide_spans(note, timing, layout.authored) for note in layout.notes):
        raise ValueError("arrangement contains an invalid slide shape or a span that does not fit its duration")
    if has_pad_conflict(actions, _authored_actions(actions, timing, layout.locked)):
        raise ValueError("arrangement contains a slide-path clash, release collision, or duplicate contact")
    if Counter(actions) != Counter(action for action, _ in layout.schedule):
        raise ValueError("hand schedule differs from chart actions")
    hands = EMPTY_HANDS
    assigned = {}
    for action, side in sorted(layout.schedule, key=lambda item: item[0].start):
        if action.start < -EPSILON or action.start >= duration or (
            action.kind in {"hold", "slide"} and action.end > duration + EPSILON
        ):
            raise ValueError("gesture extends outside the audio")
        if _hand_cost(hands, action, side) is None:
            raise ValueError("hand schedule has overlapping or unreachable actions")
        if action.affinity is not None:
            group, opposite = action.affinity
            base_side = side ^ opposite
            if assigned.setdefault(group, base_side) != base_side:
                raise ValueError("umiyuri must keep each star, middle tap and slide on one hand and alternate hands")
        hands = _replace_hand(hands, side, action)


def _active_simple_slides(anchors, groups, quiet):
    return sum(gesture["kind"] == "slide" and not gesture.get("segments")
               for (beat, _), group in zip(anchors, groups, strict=True) if beat not in quiet
               for gesture in group)


def _simplified_contacts(windows, notes, adjustments, scale):
    """Count planned contacts removed at hits that survived explicit simplification."""
    reasons = {"single_tap_fallback", "sustains_to_taps", "one_slide_to_tap", "partial_motif"}
    affected = {bar for bar, reason in adjustments if reason in reasons}
    if not affected:
        return 0
    actual = defaultdict(Counter)
    for note in notes:
        actual[note.beat][type(note).__name__.lower()] += 1
    lost = 0
    for window in windows:
        if window["start_bar"] not in affected or not window["selected"]:
            continue
        for anchor, group in zip(window["anchors"], window["selected"]["gestures_by_anchor"], strict=True):
            contacts = actual.get(Fraction(anchor["beat_tick"], scale))
            if contacts:
                lost += sum((Counter(gesture["kind"] for gesture in group) - contacts).values())
    return lost


def _move_tap(groups, index, position, lane):
    alternate = list(groups)
    alternate[index] = list(groups[index])
    alternate[index][position] = {**groups[index][position], "ring_offset": lane}
    return alternate


def _tap_variations(anchors, groups, repeat_accents):
    """Move one plain interior tap, keeping chords, sustains and accents intact."""
    for index, (beat, _) in enumerate(anchors[1:-1], 1):
        group = groups[index]
        if len(group) != 1 or group[0]["kind"] != "tap" or group[0].get("flags") or beat in repeat_accents:
            continue
        tap = group[0]
        nearby = {note["ring_offset"] for row in (groups[index - 1], groups[index + 1]) for note in row}
        for step in (1, -1, 2, -2):
            lane = (tap["ring_offset"] + step) % 8
            if lane not in nearby:
                yield _move_tap(groups, index, 0, lane)


def _quiet_contact_variations(anchors, groups, quiet):
    """Vary isolated repeats within their pad or sensor ring, keeping center touches in place."""
    original = list(groups)
    for direction in (1, -1):
        variation = original.copy()
        previous = None
        for index, ((beat, seconds), group) in enumerate(zip(anchors, groups, strict=True)):
            if beat not in quiet or len(group) != 1 or group[0]["kind"] not in {"tap", "touch"}:
                previous = None
                continue
            gesture = group[0]
            sensor = gesture.get("sensor_group")
            lane = gesture["ring_offset"]
            if (sensor != "C" and previous == (sensor, lane) and not gesture.get("flags")
                    and seconds - anchors[index - 1][1] >= 0.22):
                lane = (lane + direction) % 8
                variation[index] = [{**gesture, "ring_offset": lane}]
            previous = sensor, lane
        if variation != original:
            yield variation


def _rapid_tap_variations(anchors, groups, repeat_accents, repeat_pair_support=None):
    """Vary a fast return on an unaccented tap without changing its note type or time."""
    for index in range(1, len(anchors)):
        beat, seconds = anchors[index]
        previous = anchors[index - 1][1]
        if seconds - previous >= RAPID_TAP_GAP_SECONDS:
            continue
        if beat in repeat_accents and (repeat_pair_support is None or repeat_pair_support(previous, seconds)):
            continue
        previous_pads = {note["ring_offset"] for note in groups[index - 1] if note["kind"] != "touch"}
        for position, tap in enumerate(groups[index]):
            if tap["kind"] != "tap" or tap.get("flags") or tap["ring_offset"] not in previous_pads:
                continue
            nearby = previous_pads | {note["ring_offset"] for row in groups[index:index + 2]
                                      for note in row if note["kind"] != "touch"}
            for step in (1, -1, 2, -2):
                lane = (tap["ring_offset"] + step) % 8
                if lane not in nearby:
                    yield _move_tap(groups, index, position, lane)


def _single_slide_to_tap_alternatives(anchors, groups, quiet):
    """Keep a motif's rhythm and other gestures when one slide has to go."""
    for index, ((beat, _), group) in enumerate(zip(anchors, groups, strict=True)):
        if beat in quiet:
            continue
        for position, gesture in enumerate(group):
            if gesture["kind"] != "slide" or gesture.get("segments"):
                continue
            row = list(group)
            row[position] = {"kind": "tap", "ring_offset": gesture["ring_offset"],
                             "flags": gesture.get("flags", "").replace("B", "")}
            alternative = list(groups)
            alternative[index] = row
            yield alternative


def _slide_route_alternatives(anchors, groups, timing, motif_scale, quiet):
    """Try a nearby landing for one otherwise valid active slide."""
    originals = iter(_make_notes(anchors, groups, motif_scale, 0, 1, timing, False, frozenset()))
    for index, ((beat, _), group) in enumerate(zip(anchors, groups, strict=True)):
        for position, gesture in enumerate(group):
            note = next(originals)
            if beat in quiet or not isinstance(note, Slide) or not _slide_spans(note, timing):
                continue
            path = note.paths[0]
            if len(path.segments) != 1:
                continue
            for end in _nearby_slide_endings(note, timing, (-1, 1, -2, 2)):
                row = list(group)
                row[position] = {**gesture, "end_ring_offset": end - 1}
                alternative = list(groups)
                alternative[index] = row
                yield alternative


def _aligned_triplet_slides(anchors, groups, timing, motif_scale, landing_support):
    if min(timing.chart.bpm_at(beat) for beat, _ in anchors) >= 90:
        return
    notes = iter(_make_notes(anchors, groups, motif_scale, 0, 1, timing, False, frozenset()))
    alternatives = []
    for index, ((beat, seconds), group) in enumerate(zip(anchors, groups, strict=True)):
        local = anchors[max(0, index - 2):index + 3]
        ternary = any((right[0] - left[0]).denominator in (3, 6, 12) for left, right in zip(local, local[1:]))
        for position, _ in enumerate(group):
            note = next(notes)
            if not ternary or not isinstance(note, Slide) or timing.chart.bpm_at(beat) >= 90:
                continue
            path = note.paths[0]
            if len(path.segments) != 1 or path.segments[0].shape == "V" or path.travel_beats > QUICK_SLIDE:
                continue
            old_support = landing_support(beat, seconds, path.wait, path.travel_beats)
            for duration in TRIPLET_SLIDE_DURATIONS:
                if (duration * motif_scale).denominator != 1:
                    continue
                support = landing_support(beat, seconds, path.wait, duration)
                if support >= 1.25 and support - old_support >= 0.45:
                    alternatives.append((support - old_support, index, position, duration))

    for _, index, position, duration in sorted(alternatives, reverse=True)[:4]:
        row = list(groups[index])
        row[position] = {**row[position], "duration_ticks": int(motif_scale * duration), "triplet_release": True}
        variant = list(groups)
        variant[index] = row
        yield variant


def _place_accent_slide(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                        slide_support, repeat_accents, next_anchors, *, paired=False):
    if len(anchors) < 3:
        return []
    spacing = 1.55
    last_slide = next((timing.audio_seconds(note.beat) for note in reversed(states[0].notes)
                       if isinstance(note, Slide)), -float("inf"))
    slide_heads = [seconds for (_, seconds), group in zip(anchors, groups, strict=True)
                   if any(gesture["kind"] == "slide" for gesture in group)]
    accents = []
    for index, ((beat, seconds), group) in enumerate(zip(anchors, groups, strict=True)):
        if beat in quiet or len(group) != (2 if paired else 1):
            continue
        if any(gesture["kind"] != "tap" for gesture in group):
            continue
        if seconds - last_slide < spacing or any(abs(seconds - head) < spacing for head in slide_heads):
            continue
        bpm = timing.chart.bpm_at(beat)
        duration = slide_duration(QUICK_SLIDE, bpm)
        usual_wait = Fraction(1)
        waits = SLOW_SLIDE_WAITS if bpm < 90 else (usual_wait,)
        usual_strength = slide_support(beat, seconds, usual_wait, duration)
        for wait in waits:
            if (wait * motif_scale).denominator != 1:
                continue
            start = seconds + float(wait) * 60 / bpm
            finish = start + float(duration) * 60 / bpm + SLIDE_HAND_RECOVERY
            if finish > boundary or any(
                start - HOLD_HAND_RECOVERY <= other_time < finish and (other_beat in quiet or len(other_group) == 2)
                for (other_beat, other_time), other_group in zip(anchors, groups, strict=True)
            ):
                continue
            strength = usual_strength if wait == usual_wait else slide_support(beat, seconds, wait, duration)
            if strength >= 0.63 and (wait == usual_wait or strength >= usual_strength + 0.08):
                accents.append((strength, index, duration, wait))
    limit = 4 if any(wait != 1 for _, _, _, wait in accents) else 2
    for _, index, duration, wait in sorted(accents, reverse=True)[:limit]:
        for position, tap in enumerate(groups[index]):
            for offset in (3, -3, 2, -2):
                row = list(groups[index])
                row[position] = {
                    **tap, "kind": "slide", "shape": "-", "end_ring_offset": (tap["ring_offset"] + offset) % 8,
                    "wait_ticks": int(wait * motif_scale), "duration_ticks": int(duration * motif_scale),
                }
                variation = list(groups)
                variation[index] = row
                placements = _layout_candidates(
                    states, anchors, variation, timing, motif_scale, boundary, bar, quiet,
                    ("accent_slide_early_launch" if wait < 1 else "accent_slide"), repeat_accents=repeat_accents, next_anchors=next_anchors,
                )
                if placements:
                    return placements
    return []


def _place_accent_chord(states, choices, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                        chord_accents, repeat_accents, next_anchors):
    if quiet or len(anchors) < 3:
        return []
    existing = [seconds for (_, seconds), group in zip(anchors, groups, strict=True) if len(group) > 1]
    accents = []
    for index in range(1, len(anchors) - 1):
        beat, seconds = anchors[index]
        group = groups[index]
        if beat not in chord_accents or len(group) != 1 or group[0]["kind"] != "tap":
            continue
        gap = min(seconds - anchors[index - 1][1], anchors[index + 1][1] - seconds)
        if gap + EPSILON >= CONTACT and all(abs(seconds - chord) > 0.50 for chord in existing):
            priority = chord_accents[beat] + min(gap, 0.30) if isinstance(chord_accents, Mapping) else gap
            accents.append((priority, index))

    for _, index in sorted(accents, reverse=True)[:2]:
        tap = groups[index][0]
        nearby = {note["ring_offset"] for group in groups[index - 1:index + 2]
                  for note in group if note["kind"] != "touch"}
        for shift in (4, 3, -3):
            lane = (tap["ring_offset"] + shift) % 8
            if lane in nearby:
                continue
            variant = list(groups)
            variant[index] = [tap, {"kind": "tap", "ring_offset": lane, "flags": ""}]
            placements = _layout_candidates(
                states, anchors, variant, timing, motif_scale, boundary, bar, quiet,
                "accent_chord", repeat_accents=repeat_accents, next_anchors=next_anchors,
            )
            if (placements and placements[0].dropped <= choices[0].dropped
                    and placements[0].cost <= choices[0].cost + 0.55):
                return placements
    return []


def _lighten_break_motifs(window):
    """Keep slide gestures out of rests while preserving pre-drop and active patterns."""
    phases = window.get("phrase_by_anchor", ())
    if "break" not in phases:
        return window

    def trim(motif):
        groups = []
        for phase, group in zip(phases, motif["gestures_by_anchor"], strict=True):
            if phase != "break" or all(gesture["kind"] != "slide" for gesture in group):
                groups.append(group)
                continue
            groups.append(_stationary_contact(group))
        return {**motif, "gestures_by_anchor": groups}

    selected = window.get("selected")
    return {**window, "selected": trim(selected) if selected is not None else None,
            "fallbacks": [trim(option) for option in window.get("fallbacks", ())]}


def _accented_slide_releases(layout, timing, quiet, cutoff, slide_support, landing_support, repeat_accents=frozenset()):
    """Give clear launch and landing cues a short slide without moving either head contact."""
    contacts = Counter(note.beat for note in layout.notes)
    heads = [timing.audio_seconds(note.beat) for note in layout.notes if isinstance(note, Slide)]
    boundaries = sorted({timing.audio_seconds(beat) for beat, _ in timing.chart.tempo}
                        | {timing.audio_seconds(beat) for beat in quiet})
    options = []
    for note in layout.notes:
        if not isinstance(note, Tap) or note.brk or note.ex or note.star or contacts[note.beat] != 1:
            continue
        now = timing.audio_seconds(note.beat)
        if note.beat in quiet or any(abs(now - time) < 0.85 for time in heads):
            continue
        bpm = timing.chart.bpm_at(note.beat)
        duration = slide_duration(QUICK_SLIDE, bpm)
        seconds_per_beat = 60 / bpm
        usual = slide_support(note.beat, now, 1, duration)
        waits = SLOW_SLIDE_WAITS if bpm < 90 else (Fraction(1),)
        for wait in waits:
            end = now + float(wait + duration) * seconds_per_beat
            if end >= cutoff or any(now < time <= end for time in boundaries):
                continue
            strength = usual if wait == 1 else slide_support(note.beat, now, wait, duration)
            if strength < 0.63 or (wait != 1 and strength < usual + 0.08):
                continue
            if landing_support(note.beat, now, wait, duration) >= 1.4:
                options.append((strength, now, note, wait, duration))
    added = []
    for _, now, tap, wait, duration in sorted(options, key=lambda item: (-item[0], item[1])):
        if any(abs(now - time) < 3.5 for time in added):
            continue
        surrounding = [note for note in layout.notes if note != tap]
        context = [note for note in surrounding if abs(timing.audio_seconds(note.beat) - now) < 5]
        for step in (2, -2, 3, -3):
            button = (tap.button - 1 + step) % 8 + 1
            slide = Slide(tap.beat, tap.button, (Path((Segment("-", button, length=duration),), wait),))
            if not _notes_fit_two_hands([*context, slide], timing):
                continue
            ordered = ChartData(timing.chart.tempo, [*surrounding, slide]).canonical().notes
            actions = _actions(ordered, timing, layout.techniques)
            if has_pad_conflict(actions) or not (schedules := _schedule(actions, EMPTY_HANDS)):
                continue
            # A slide head no longer separates the taps around it, so a same-pad run can grow.
            if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
                break
            _, hands, schedule = schedules[0]
            layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                             adjustments=layout.adjustments + ((int(tap.beat // 4), "accented_slide_landing"),))
            added.append(now)
            break
    return layout


def _finish_slow_chords(layout, timing, quiet, chord_accents):
    """Add an answering contact to a strong, unpaired attack in a slow phrase."""
    moments = [(timing.audio_seconds(beat), tuple(notes))
               for beat, notes in groupby(layout.notes, key=lambda note: note.beat)]
    chords = [seconds for seconds, notes in moments if len(notes) > 1]
    candidates = []
    for (left, before), (seconds, current), (right, after) in zip(moments, moments[1:], moments[2:]):
        tap = current[0]
        if len(current) != 1 or not isinstance(tap, Tap) or tap.star or tap.ex or tap.brk:
            continue
        if timing.chart.bpm_at(tap.beat) >= 90 or any(row[0].beat in quiet for row in (before, current, after)):
            continue
        strength = chord_accents.get(tap.beat, 0)
        if strength < 1.45 or min(seconds - left, right - seconds) < 0.11:
            continue
        if any(abs(seconds - chord) < 0.72 for chord in chords):
            continue
        occupied = {note.start if isinstance(note, Slide) else note.button
                    for note in (*before, *after) if isinstance(note, (Tap, Hold, Slide))}
        candidates.append((strength, seconds, tap, occupied))

    added = []
    for _, seconds, tap, occupied in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if any(abs(seconds - other) < 2.2 for other in added):
            continue
        context = [note for note in layout.notes if abs(timing.audio_seconds(note.beat) - seconds) < 5]
        for step in (4, 3, -3):
            button = (tap.button - 1 + step) % 8 + 1
            if button in occupied:
                continue
            partner = Tap(tap.beat, button)
            if not _notes_fit_two_hands([*context, partner], timing):
                continue
            ordered = ChartData(timing.chart.tempo, [*layout.notes, partner]).canonical().notes
            actions = _actions(ordered, timing, layout.techniques)
            if has_pad_conflict(actions) or not (schedules := _schedule(actions, EMPTY_HANDS)):
                continue
            _, hands, schedule = schedules[0]
            layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                             adjustments=layout.adjustments + ((int(tap.beat // 4), "slow_accent_chord"),))
            added.append(seconds)
            break
    return layout


# Authored Master charts play these shares of active hits as chords, by the
# time to the nearer neighbouring hit (seconds).
SPACED_CHORD_BANDS = ((0.25, 1.0), (0.15, 0.85))
CHORD_SHARE_CAP = 0.27            # authored Master charts: chords per hit time
MIRROR_SHAPE = {"cw": "ccw", "ccw": "cw", "-": "-", "^": "^"}


def _mirror(button):
    return 9 - button


def _chord_partners(note, occupied):
    """Partner gestures for a lone contact, mirrored across the ring when it moves."""
    if isinstance(note, Slide) and len(note.paths) == 1:
        path = note.paths[0]
        if all(segment.shape in MIRROR_SHAPE and segment.mid is None for segment in path.segments):
            start = _mirror(note.start)
            if start != note.start and start not in occupied:
                segments = tuple(replace(segment, shape=MIRROR_SHAPE[segment.shape], end=_mirror(segment.end))
                                 for segment in path.segments)
                yield Slide(note.beat, start, (replace(path, segments=segments),))
    if isinstance(note, Hold):
        button = _mirror(note.button)
        if button != note.button and button not in occupied:
            yield Hold(note.beat, button, note.length)
    button = note.start if isinstance(note, Slide) else note.button
    for step in (4, 3, -3, 2, -2):
        partner = (button - 1 + step) % 8 + 1
        if partner not in occupied:
            yield Tap(note.beat, partner)


def _finish_spaced_chords(layout, timing, quiet, strength, rate, repeat_accents):
    """Pair the strongest spaced hits until about the authored share are chords.

    Authored Master charts play close to half of their spaced active hits as
    chords, slide pairs or hold pairs. `rate` is that share for the widest
    gaps; closer hits use a smaller share. The strongest attacks go first.
    """
    moments = [(timing.audio_seconds(beat), tuple(notes))
               for beat, notes in groupby(layout.notes, key=lambda note: note.beat)]
    bands = [[0, 0, []] for _ in SPACED_CHORD_BANDS]
    for index, (seconds, notes) in enumerate(moments):
        before = seconds - moments[index - 1][0] if index else float("inf")
        after = moments[index + 1][0] - seconds if index + 1 < len(moments) else float("inf")
        gap = min(before, after)
        band = next((bands[i] for i, (low, _) in enumerate(SPACED_CHORD_BANDS) if gap >= low), None)
        if band is None or notes[0].beat in quiet:
            continue
        band[0] += 1
        if len(notes) > 1:
            band[1] += 1
            continue
        note = notes[0]
        if isinstance(note, Touch) or getattr(note, "brk", False) or getattr(note, "ex", False):
            continue
        if isinstance(note, Tap) and note.star:
            continue
        neighbours = (*(moments[index - 1][1] if index else ()),
                      *(moments[index + 1][1] if index + 1 < len(moments) else ()))
        occupied = {item.start if isinstance(item, Slide) else item.button
                    for item in neighbours if isinstance(item, (Tap, Hold, Slide))}
        band[2].append((strength(seconds), seconds, note, occupied))
    room = round(CHORD_SHARE_CAP * len(moments)) - sum(len(notes) > 1 for _, notes in moments)
    for (_, share), (spaced, chords, candidates) in zip(SPACED_CHORD_BANDS, bands, strict=True):
        wanted = round(rate * share * spaced) - chords
        for _, seconds, note, occupied in sorted(candidates, key=lambda item: (-item[0], item[1])):
            if wanted <= 0 or room <= 0:
                break
            context = [item for item in layout.notes if abs(timing.audio_seconds(item.beat) - seconds) < 5]
            for partner in _chord_partners(note, occupied):
                if not _notes_fit_two_hands([*context, partner], timing):
                    continue
                ordered = ChartData(timing.chart.tempo, [*layout.notes, partner]).canonical().notes
                if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
                    continue
                actions = _actions(ordered, timing, layout.techniques)
                if has_pad_conflict(actions) or not (schedules := _schedule(actions, EMPTY_HANDS)):
                    continue
                _, hands, schedule = schedules[0]
                kind = type(partner).__name__.lower()
                layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                                 adjustments=layout.adjustments + ((int(note.beat // 4), f"spaced_{kind}_chord"),))
                wanted -= 1
                room -= 1
                break
    return layout


SPACED_SLIDE_GAP = 0.15           # seconds to the neighbouring hits on both sides
PACED_SLIDE_GAP = 0.14            # ... so that 8ths at 200 BPM still qualify
DENSE_SLIDE_GAP = 0.07            # ... and 16ths, where the hand model finds room
SLIDE_ROUNDS = 3
STAR_PASS = 0.15                  # seconds a button stays taken after a star passes it
STAR_REPRESS = 0.125              # seconds before the button of a star can be hit again
LONG_SLIDE_SHARE = 0.25           # slides that travel a beat or more in the middle authored chart
SLIDE_SHARE_CAP = 0.35


def _spaced_slide_wait(bpm):
    """Authored charts on a halved slow grid (below 90 BPM) launch after half a beat."""
    return Fraction(1, 2) if bpm < 90 else Fraction(1)
LONG_SLIDE_TRAVEL = (Fraction(2), Fraction(1))    # beats
LONG_SLIDE_SPACING = 2.0          # seconds between the long slides added here
SPACED_SLIDE_ROUTES = ((2, "-"), (-2, "-"), (3, "-"), (-3, "-"), (2, "^"), (-2, "^"), (3, "^"), (-3, "^"))


def _paths_cross(first, second):
    """Two ring chords cross when exactly one end of the second lies strictly inside the first's arc."""
    (a, b), (c, d) = first, second
    if len({a, b, c, d}) < 4:
        return True
    inside = lambda x: 0 < (x - a) % 8 < (b - a) % 8
    return inside(c) != inside(d)


def _spaced_slide_options(taps, timing, rotation):
    """Slides launched from these taps: one route, mirrored for a pair."""
    bpm = timing.chart.bpm_at(taps[0].beat)
    duration = slide_duration(QUICK_SLIDE, bpm)
    routes = SPACED_SLIDE_ROUTES[rotation % len(SPACED_SLIDE_ROUTES):] + SPACED_SLIDE_ROUTES[:rotation % len(SPACED_SLIDE_ROUTES)]
    for step, shape in routes:
        slides = []
        for index, tap in enumerate(taps):
            direction = step if index == 0 else -step
            end = (tap.button - 1 + direction) % 8 + 1
            segment_shape = shape if index == 0 else MIRROR_SHAPE[shape]
            slides.append(Slide(tap.beat, tap.button,
                                (Path((Segment(segment_shape, end, length=duration),), _spaced_slide_wait(bpm)),)))
        if len(slides) == 2 and _paths_cross(*((slide.start, slide.paths[0].segments[-1].end) for slide in slides)):
            continue
        yield slides


def _styled_slide_options(taps, timing, travel, others):
    """Slides launched from these taps, in the order authored charts suggest; of a pair, one may stay a tap."""
    beat, bpm = taps[0].beat, timing.chart.bpm_at(taps[0].beat)
    wait, travel = _spaced_slide_wait(bpm), travel or slide_duration(QUICK_SLIDE, bpm)

    def slide(tap, step, shape):
        end = (tap.button - 1 + step) % 8 + 1
        return Slide(beat, tap.button, (Path((Segment(shape, end, length=travel),), wait),))
    if len(taps) == 2:
        first, second = taps
        for step, shape in ranked_routes(beat, first.button, wait, travel, others):
            for pair in ((slide(first, step, shape), slide(second, -step, MIRRORED[shape])),
                         (slide(first, step, shape), slide(second, step, shape))):
                if not _paths_cross(*((star.start, star.paths[0].segments[-1].end) for star in pair)):
                    yield list(pair)
    for tap in taps:
        rest = [other for other in taps if other is not tap]
        for step, shape in ranked_routes(beat, tap.button, wait, travel, [*others, *rest]):
            yield [slide(tap, step, shape), *rest]


def _easiest_first(options, context, timing):
    """Of the first routes, the one that leaves the hands best placed for what comes next, then the others."""
    first = list(islice(options, SLIDE_ROUTES_WEIGHED))
    weighed, others = [], []
    for rank, slides in enumerate(first):
        # A lone slide always asks less of the hands than a pair, so only like is weighed against like.
        if sum(isinstance(note, Slide) for note in slides) != sum(isinstance(note, Slide) for note in first[0]):
            others.append(slides)
            continue
        notes = sorted([*context, *slides], key=lambda note: note.beat)
        states = _schedule(_actions(notes, timing), EMPTY_HANDS)
        weighed.append((states[0][0] + SLIDE_ROUTE_COST * rank if states else float("inf"), rank, slides))
    yield from (slides for _, _, slides in sorted(weighed, key=lambda item: item[:2]))
    yield from others
    yield from options


def _brushes(notes, timing):
    """How many buttons are hit just as a star passes them, or right after a star on the same button.

    A straight slide to the second button over passes the one between them."""
    heads = defaultdict(list)
    for note in notes:
        if isinstance(note, (Tap, Hold, Slide)):
            heads[note.start if isinstance(note, Slide) else note.button].append(timing.audio_seconds(note.beat))
    count = 0
    for slide in notes:
        if not isinstance(slide, Slide) or not slide.paths:
            continue
        star = timing.audio_seconds(slide.beat)
        count += sum(EPSILON < time - star < STAR_REPRESS for time in heads[slide.start])
        path = slide.paths[0]
        if len(path.segments) != 1 or path.segments[0].shape == "V":
            continue
        beat = 60 / timing.chart.bpm_at(slide.beat)
        launch, travel = star + float(path.wait) * beat, float(path.travel_beats) * beat
        segment = path.segments[0]
        clockwise = (segment.end - slide.start) % 8
        if segment.shape == "-":
            steps, direction = (2, 1 if clockwise == 2 else -1) if clockwise in (2, 6) else (1, 1)
        else:
            direction = 1 if segment.shape == "cw" or (segment.shape == "^" and clockwise < 4) else -1
            steps = clockwise * direction % 8 or 8
        for step in range(1, steps):
            passing = launch + travel * step / steps
            early = 0.05 + (0 if segment.shape == "-" else 0.4 * travel / steps)
            count += sum(passing - early <= time <= passing + STAR_PASS
                         for time in heads[(slide.start - 1 + step * direction) % 8 + 1])
    return count


def _nearby(notes, timing, seconds, reach=3.5):
    return [note for note in notes if abs(timing.audio_seconds(note.beat) - seconds) < reach]


STAR_REPRESS_SECONDS = 0.125        # a star's button hit again this soon is one blurred press


def _pressed_again(slides, others, timing):
    """Whether a hit lands on the button of one of these stars right after it."""
    return any(isinstance(star, Slide) and isinstance(note, (Tap, Hold, Slide))
               and star.start == (note.start if isinstance(note, Slide) else note.button)
               and 0 < timing.audio_seconds(note.beat) - timing.audio_seconds(star.beat) < STAR_REPRESS_SECONDS
               for star in slides for note in others)


def _finish_spaced_slides(layout, timing, quiet, support, density_share, cutoff, *, gap=SPACED_SLIDE_GAP, long_share=0.0,
                          skip=frozenset(), failed=None, repeat_accents=frozenset()):
    """Launch slides from spaced taps until the song carries its share of slides.

    Authored Master charts give sparser songs more slides: the share of hit
    times carrying one is close to `density_share` divided by the active hits
    per second. The best supported launches go first, and tap pairs become
    mirrored slide pairs. `long_share` of the slides travel a beat or more:
    those go first, where the fewest hits fall during the travel. Taps at the
    `skip` beats stay taps. With a set of `failed` tries, which it grows, the
    slides take authored habits (see slide_style), and none may pass a button
    as that is hit.
    """
    moments = [(timing.audio_seconds(beat), tuple(notes))
               for beat, notes in groupby(layout.notes, key=lambda note: note.beat)]
    active = [(seconds, notes) for seconds, notes in moments if notes[0].beat not in quiet]
    if len(active) < 2:
        return layout
    seconds_active = max(1e-6, active[-1][0] - active[0][0])
    target = min(SLIDE_SHARE_CAP, density_share * seconds_active / len(active))
    have = sum(any(isinstance(note, Slide) for note in notes) for _, notes in active)
    wanted = round(target * len(active)) - have
    if wanted <= 0:
        return layout
    boundaries = sorted(timing.audio_seconds(beat) for beat, _ in timing.chart.tempo)
    times = [seconds for seconds, _ in moments]
    candidates, long_candidates = [], []
    for index, (seconds, notes) in enumerate(moments):
        before = seconds - moments[index - 1][0] if index else float("inf")
        after = moments[index + 1][0] - seconds if index + 1 < len(moments) else float("inf")
        if (min(before, after) < gap or notes[0].beat in quiet or notes[0].beat in skip or len(notes) > 2
                or _locked(layout, notes[0].beat)):
            continue
        if not all(isinstance(note, Tap) and not (note.brk or note.ex or note.star) for note in notes):
            continue
        beat = notes[0].beat
        bpm = timing.chart.bpm_at(beat)
        duration = slide_duration(QUICK_SLIDE, bpm)
        wait = _spaced_slide_wait(bpm)
        for travel in LONG_SLIDE_TRAVEL if long_share > 0 else ():
            launch = seconds + float(wait) * 60 / bpm
            end = launch + float(travel) * 60 / bpm
            inside = bisect_left(times, end - EPSILON) - bisect_right(times, launch + EPSILON)
            if inside <= 1 and end < cutoff and not any(seconds < time <= end for time in boundaries):
                long_candidates.append((inside, -support(beat, seconds, wait, travel), seconds, notes, travel))
        end = seconds + float(wait + duration) * 60 / bpm
        if end >= cutoff or any(seconds < time <= end for time in boundaries):
            continue
        strength = support(beat, seconds, wait, duration)
        if strength > 0:
            candidates.append((strength, seconds, notes))
    already = sum(isinstance(note, Slide) and note.paths[0].travel_beats >= 1 for note in layout.notes)
    long_wanted = min(wanted, round(long_share * target * len(active)) - already)
    queue = [(seconds, taps, travel) for _, _, seconds, taps, travel in
             sorted(long_candidates, key=lambda item: (item[0], -item[4], item[1], item[2]))]
    hits = [notes[0].beat for _, notes in moments]
    stars = [float(notes[0].beat) for _, notes in moments if any(isinstance(note, Slide) for note in notes)]

    def short_slides():
        """The best supported first; with authored habits, each choice also looks at the slides placed so far."""
        left = sorted(candidates, key=lambda item: (-item[0], item[1]))
        if failed is None:
            yield from ((seconds, taps, None) for _, seconds, taps in left)
            return
        scored = []
        for strength, seconds, taps in left:
            beat = taps[0].beat
            bpm = timing.chart.bpm_at(beat)
            landing = beat + _spaced_slide_wait(bpm) + slide_duration(QUICK_SLIDE, bpm)
            low, high = bisect_left(hits, landing - 1), bisect_right(hits, landing + 1)
            scored.append((strength * star_preference(beat, landing, hits[low:high]), float(beat), seconds, taps))
        while scored:
            best = max(range(len(scored)), key=lambda index: scored[index][0] * group_preference(scored[index][1], stars))
            _, _, seconds, taps = scored.pop(best)
            yield seconds, taps, None
    added = 0
    long_times, used = [], set()
    for seconds, taps, travel in chain(queue, short_slides()):
        if wanted <= 0:
            break
        if seconds in used or (travel is not None and (
                long_wanted <= 0 or any(abs(seconds - time) < LONG_SLIDE_SPACING for time in long_times))):
            continue
        others = [note for note in layout.notes if note not in taps]
        context = _nearby(others, timing, seconds, 5 if failed is None else 3)
        if failed is not None:
            if (seconds, travel) in failed:
                continue
            brushes = _brushes([*context, *taps], timing)
        options = (_spaced_slide_options(taps, timing, added) if failed is None
                   else _easiest_first(_styled_slide_options(taps, timing, travel, context), context, timing))
        for slides in options:
            # Half a beat is enough to cross the ring in a straight line, as a quarter of authored slides do.
            keys = layout.authored | {_authored_key(slide) for slide in slides if failed is not None and _crosses(slide)}
            if not all(_slide_spans(slide, timing, keys) for slide in slides):
                continue
            if failed is not None and (_brushes([*context, *slides], timing) > brushes
                                       or _pressed_again(slides, context, timing)):
                continue
            if not _notes_fit_two_hands([*context, *slides], timing, keys):
                continue
            ordered = ChartData(timing.chart.tempo, [*others, *slides]).canonical().notes
            actions = _actions(ordered, timing, layout.techniques)
            if (has_pad_conflict(actions, _authored_actions(actions, timing, layout.locked))
                    or not (schedules := _schedule(actions, EMPTY_HANDS))):
                continue
            # A chord that loses a note to a slide can leave its other tap in a run on one button.
            if failed is not None and _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
                continue
            _, hands, schedule = schedules[0]
            launched = sum(isinstance(note, Slide) for note in slides)
            reason = "spaced_slide_pair" if launched == 2 else "spaced_slide"
            used.add(seconds)
            insort(stars, float(taps[0].beat))
            if travel is not None:
                reason = "long_" + reason
                long_wanted -= 1
                long_times.append(seconds)
            layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule, authored=frozenset(keys),
                             adjustments=layout.adjustments + ((int(taps[0].beat // 4), reason),))
            wanted -= 1
            added += 1
            break
        else:
            if failed is not None:
                failed.add((seconds, travel))
    return layout


def _launch_moment(slide, timing):
    """Chart beat where a waiting star starts to move, if a hit could sit there."""
    if _slide_launch(slide, timing) is None:
        return None
    beat = slide.beat + slide.paths[0].wait
    if abs(timing.audio_seconds(beat) - _slide_launch(slide, timing)) > 1e-6:
        return None             # a tempo change inside the wait: no shared grid moment
    return beat


def _authored_actions(actions, timing, locked):
    """Indices of actions that start inside a range copied from an authored chart."""
    if not locked:
        return frozenset()
    spans = [(timing.audio_seconds(low) - EPSILON, timing.audio_seconds(high) - EPSILON) for low, high in locked]
    return frozenset(index for index, action in enumerate(actions)
                     if any(low <= action.start < high for low, high in spans))


def _locked(layout, start, end=None):
    """Whether a beat (or any of [start, end)) lies in a range copied from an authored chart."""
    if end is None:
        return any(low <= start < high for low, high in layout.locked)
    return any(low < end and start < high for low, high in layout.locked)


def _jack_neighbour(layout, slide, beat):
    """Whether the hit just before or just after `beat` (other than the star) is on the star's pad."""
    hits = sorted({note.beat for note in layout.notes
                   if isinstance(note, (Tap, Hold, Slide)) and note is not slide and note.beat != beat
                   and abs(note.beat - beat) <= 1})
    before = [moment for moment in hits if moment < beat]
    after = [moment for moment in hits if moment > beat]
    near = ([before[-1]] if before else []) + ([after[0]] if after else [])
    return any(note.beat in near and note is not slide and isinstance(note, (Tap, Hold))
               and note.button == slide.start for note in layout.notes)


FLOW_SECONDS = 0.25                # quick hits: the hands follow their direction


def _raggedness(notes, timing, beat):
    """How badly the quick single hits around a beat flow: a roll counts -1, back and forth between two buttons 0,
    a turn to a third button or an uneven leap 1, for each three hits in even time."""
    rows = {}
    for note in notes:
        if abs(note.beat - beat) <= 4:
            rows.setdefault(note.beat, []).append(note)
    beats = sorted(rows)
    here = bisect_left(beats, beat)
    window = [(timing.audio_seconds(moment), rows[moment]) for moment in beats[max(0, here - 2):here + 3]]
    total = 0
    for three in zip(window, window[1:], window[2:]):
        gaps = three[1][0] - three[0][0], three[2][0] - three[1][0]
        if max(gaps) > FLOW_SECONDS or abs(gaps[0] - gaps[1]) > 0.01 or any(
                len(row) != 1 or not isinstance(row[0], (Tap, Hold, Slide)) for _, row in three):
            continue
        first, second, third = (row[0].start if isinstance(row[0], Slide) else row[0].button for _, row in three)
        step, following = (second - first + 4) % 8 - 4, (third - second + 4) % 8 - 4
        if step == following and abs(step) == 1:
            total -= 1
        elif first != third and step and following:
            total += 1
    return total


def _finish_trigger_taps(layout, timing, repeat_accents, drop_landings=False, clear=False):
    """Let a tap start each slide: the lone tap at a star's launch moves onto the star's pad.

    Authored Master charts press the star's pad again as it starts to move on
    about half their slides, so the swipe begins from a hit instead of a
    silent wait.
    """
    slides = [note for note in layout.notes if isinstance(note, Slide) and note.paths]
    landings = set(_untriggered_landings(layout.notes, timing)) if clear else ()
    for slide in slides:
        beat = _launch_moment(slide, timing)
        if beat is None:
            continue
        here = [note for note in layout.notes if note.beat == beat]
        if len(here) != 1 or not isinstance(here[0], Tap):
            continue
        tap = here[0]
        if tap.button == slide.start or tap.brk or tap.ex or tap.star or tap.sub:
            continue
        # Leave authored phrases as written, and do not make a jack on the star's pad.
        if _locked(layout, beat) or _jack_neighbour(layout, slide, beat):
            continue
        others = [note for note in layout.notes if note is not tap]
        trigger = replace(tap, button=slide.start)
        if clear:
            # Authored charts let about half of these stars leave without a tap; one that ends on a hit needs it.
            if slide not in landings and Random(f"{beat}").random() < 0.5:
                continue
            near = _nearby(others, timing, timing.audio_seconds(beat))
            if _brushes([*near, trigger], timing) > _brushes([*near, tap], timing):
                continue
            # A run that rolls on past the star reads better than one that jumps back to it.
            if _raggedness([*near, trigger], timing, beat) > _raggedness([*near, tap], timing, beat):
                continue
        ordered = ChartData(timing.chart.tempo, [*others, trigger]).canonical().notes
        actions = _actions(ordered, timing, layout.techniques)
        if (has_pad_conflict(actions, _authored_actions(actions, timing, layout.locked))
                or not (schedules := _schedule(actions, EMPTY_HANDS))):
            continue
        if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
            continue
        _, hands, schedule = schedules[0]
        layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                         adjustments=layout.adjustments + ((int(beat // 4), "trigger_tap"),))
    return _drop_untriggered_landings(layout, timing, repeat_accents) if drop_landings else layout


LANDING_HIT_WINDOW = 0.012         # seconds: a hit this close to a slide's end lands with it


def _untriggered_landings(notes, timing, skip=frozenset()):
    """Slides that start moving on their own and end on a hit (`{8}1^4[8:1],8,7,1`).

    A press on the star's pad as it starts to move (a tap, a hold, or the next
    star of a chain) triggers it."""
    contacts = [(timing.audio_seconds(note.beat), note) for note in notes if isinstance(note, (Tap, Hold, Slide))]
    found = []
    for slide in [note for note in notes if isinstance(note, Slide) and note.paths]:
        travel = _slide_launch(slide, timing)
        if travel is None or slide.beat in skip or len(slide.paths) != 1:
            continue
        finish = travel + float(slide.paths[0].travel_beats) * 60 / timing.chart.bpm_at(slide.beat)
        triggered = any(abs(seconds - travel) < 1e-6 and note is not slide
                        and (note.start if isinstance(note, Slide) else note.button) == slide.start
                        for seconds, note in contacts)
        landing = any(abs(seconds - finish) <= LANDING_HIT_WINDOW for seconds, _ in contacts)
        if landing and not triggered:
            found.append(slide)
    return found


def _drop_untriggered_landings(layout, timing, repeat_accents):
    """A slide that starts on its own and ends on a hit plays it the wrong way round; keep its star as a tap.

    Borrowed phrases are chosen without this pattern and are left as written."""
    technique_beats = {beat for item in layout.techniques for beat in item.beats}
    return _stars_to_taps(layout, timing, repeat_accents, _untriggered_landings(layout.notes, timing, technique_beats),
                          "untriggered_slide_to_tap")


def _drop_blurred_stars(layout, timing, repeat_accents):
    """Keep a star as a tap where its button is hit again at once; a fallback pattern can bring one."""
    technique_beats = {beat for item in layout.techniques for beat in item.beats}
    blurred = [note for note in layout.notes if isinstance(note, Slide) and note.beat not in technique_beats
               and _pressed_again([note], _nearby(layout.notes, timing, timing.audio_seconds(note.beat)), timing)]
    return _stars_to_taps(layout, timing, repeat_accents, blurred, "blurred_star_to_tap")


def _stars_to_taps(layout, timing, repeat_accents, slides, reason):
    for slide in slides:
        if _locked(layout, slide.beat) or slide not in layout.notes:
            continue
        others = [note for note in layout.notes if note is not slide]
        star = Tap(slide.beat, slide.start, brk=slide.brk, ex=slide.ex, sub=slide.sub)
        ordered = ChartData(timing.chart.tempo, [*others, star]).canonical().notes
        actions = _actions(ordered, timing, layout.techniques)
        if (has_pad_conflict(actions, _authored_actions(actions, timing, layout.locked))
                or not (schedules := _schedule(actions, EMPTY_HANDS))):
            continue
        if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
            continue
        _, hands, schedule = schedules[0]
        layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                         adjustments=layout.adjustments + ((int(slide.beat // 4), reason),))
    return layout


# (rotation, mirror) tried in order. A repeated section prefers its mirror image,
# so the chart answers itself left-right; a retrieved phrase is kept as charted first.
REUSE_TRANSFORMS = {
    "repeat": ((0, True), (0, False), (4, False), (4, True)),   # authored copies: mirror, same, half turn
    "retrieved": ((0, False), (0, True), (2, False), (6, False), (2, True), (6, True), (4, False), (4, True)),
}
REUSE_DENSITY = (0.67, 1.5)        # copied hit times relative to the generated phrase


def arrangeable(note):
    """Notes the hand model covers: taps, holds, touches, touch holds, and single-path slides from a star."""
    if isinstance(note, Slide):
        return len(note.paths) == 1 and note.head == "star"
    return isinstance(note, (Tap, Hold, Touch, TouchHold))


def _transplant(layout, timing, start, end, phrase, repeat_accents, authored=frozenset(), written=False):
    """Replace the notes in [start, end) with `phrase`, or None if the result is unplayable.

    `authored` holds the keys of phrase slides copied from authored charts;
    `written` says the whole phrase is as an authored chart wrote it."""
    if not all(arrangeable(note) and _slide_spans(note, timing, authored) for note in phrase):
        return None
    authored = frozenset(key for key in layout.authored if not start <= key[0] < end) | authored
    others = [note for note in layout.notes if not start <= note.beat < end]
    ordered = ChartData(timing.chart.tempo, [*others, *phrase]).canonical().notes
    actions = _actions(ordered, timing, layout.techniques)
    locked = tuple(span for span in layout.locked if not (span[0] < end and start < span[1]))
    locked += ((start, end),) if written else ()
    if (has_pad_conflict(actions, _authored_actions(actions, timing, locked))
            or not (schedules := _schedule(actions, EMPTY_HANDS))):
        return None
    if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
        return None
    _, hands, schedule = schedules[0]
    return replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule, authored=authored)


def _playable_alone(phrase, timing, repeat_accents, authored):
    """Cheap first check: the phrase on its own passes the slide, pad, repeat and hand rules.

    Many authored phrases do not (a tap on a slide's landing, a fast hand
    shift), and those would fail the full-chart check under every transform."""
    if not all(arrangeable(note) and _slide_spans(note, timing, authored) for note in phrase):
        return False
    ordered = ChartData(timing.chart.tempo, list(phrase)).canonical().notes
    actions = _actions(ordered, timing)
    # The phrase is as written, so its own clashes are how the chart plays.
    return (not _untriggered_landings(ordered, timing)
            and _fit_repeats(tap_history(()), ordered, repeat_accents) is not None
            and bool(_schedule(actions, EMPTY_HANDS)))


def _steady(timing, start, end):
    """One tempo through [start, end), so a phrase moved there keeps its timing."""
    return not any(start < beat < end for beat, _ in timing.chart.tempo)


def _apply_reuse(layout, timing, reuse, repeat_accents, cutoff):
    """Copy earlier phrases onto repeated sections and retrieved phrases onto similar ones.

    Each item names a target bar range and either a source bar range in this
    chart ("repeat") or ranked choices of notes from reference charts counted
    from beat zero ("retrieved"). Items run in order, so a repeat of a repeat
    copies the finished copy. A phrase is used only if it keeps the generated
    density and the whole chart stays playable with one of the allowed
    transforms. Each reference phrase is used once per chart (start bars within
    three bars count as the same phrase); repetition comes from the repeats.
    """
    report = []
    preferred = {}
    used_sources = set()
    technique_beats = {beat for item in layout.techniques for beat in item.beats}
    for item in reuse:
        kind = item["kind"]
        start = Fraction(4 * item["target_bar"])
        end = start + 4 * item["bars"]
        if timing.audio_seconds(end) > cutoff or not _steady(timing, start, end):
            continue
        if any(start <= beat < end for beat in technique_beats):
            continue
        if kind == "repeat":
            source = Fraction(4 * item["source_bar"])
            if (not _steady(timing, source, source + 4 * item["bars"])
                    or timing.chart.bpm_at(source) != timing.chart.bpm_at(start)
                    or any(source <= beat < source + 4 * item["bars"] for beat in technique_beats)):
                continue
            raw = [note for note in layout.notes if source <= note.beat < source + 4 * item["bars"]]
            options = [(raw, start - source, {"source_bar": item["source_bar"], "similarity": item.get("similarity")})]
        else:
            options = []
            for choice in item.get("choices", ()) or ({"notes": item["notes"], "source": item.get("source")},):
                title, bar = choice.get("source_key", (None, None))
                if title is not None and any((title, bar + shift) in used_sources for shift in range(-3, 4)):
                    continue
                meta = {key: choice[key] for key in ("source", "similarity", "agreement") if key in choice}
                options.append((list(choice["notes"]), start, {**meta, "source_key": (title, bar)}))
        current = {note.beat for note in layout.notes if start <= note.beat < end}
        run = item.get("run")
        placed_entry = None
        for raw, shift, meta in options:
            copied = {note.beat + shift for note in raw}
            if not raw or not current or not REUSE_DENSITY[0] <= len(copied) / len(current) <= REUSE_DENSITY[1]:
                continue
            if kind == "retrieved":
                shifted = transform_notes(raw, shift=shift)
                keys = frozenset(_authored_key(note) for note in shifted if isinstance(note, Slide))
                if not _playable_alone(shifted, timing, repeat_accents, keys):
                    continue
            order = list(REUSE_TRANSFORMS[kind])
            if run in preferred:
                order.remove(preferred[run])
                order.insert(0, preferred[run])
            for rotation, mirror in order:
                phrase = transform_notes(raw, rotation=rotation, mirror=mirror, shift=shift)
                # Retrieved notes all come from authored charts; a repeat copies
                # whatever earlier notes were.
                authored = frozenset(_authored_key(new) for old, new in zip(raw, phrase)
                                     if isinstance(new, Slide)
                                     and (kind == "retrieved" or _authored_key(old) in layout.authored))
                written = kind == "retrieved" or _locked(layout, start - shift, end - shift)
                placed = _transplant(layout, timing, start, end, phrase, repeat_accents, authored, written)
                if placed is None:
                    continue
                if run is not None:
                    preferred[run] = (rotation, mirror)
                layout = replace(placed, adjustments=placed.adjustments + ((item["target_bar"], f"reused_{kind}"),))
                kept = tuple(span for span in layout.locked if not (span[0] < end and start < span[1]))
                layout = replace(layout, locked=kept + (((start, end),) if written else ()))
                placed_entry = {"kind": kind, "target_bar": item["target_bar"], "bars": item["bars"],
                                "rotation": rotation, "mirror": mirror}
                placed_entry.update({key: value for key, value in meta.items()
                                     if key != "source_key" and value is not None})
                if meta.get("source_key", (None,))[0] is not None:
                    used_sources.add(meta["source_key"])
                break
            if placed_entry is not None:
                break
        if placed_entry is not None:
            report.append(placed_entry)
    return layout, report


CHORD_HOLD_LENGTHS = (Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 3), Fraction(1, 4))
CHORD_HOLD_SECONDS = (0.17, 0.6)


# Touch holds in 1,288 authored Master charts (levels 13-14+): in 37% of charts,
# one or two when present; 65% on C; 1 to 2 beats (median 0.75 s); 85% start on
# a beat and half on a bar's first beat; 55% have nothing else at their start
# and 78% nothing during; 22% are fireworks.
TOUCH_HOLD_LENGTHS = (Fraction(2), Fraction(3, 2), Fraction(1))
TOUCH_HOLD_SECONDS = (0.4, 2.5)
TOUCH_HOLD_ROOM = Fraction(1, 2)   # beats left free after the hold ends
TOUCH_HOLD_SPACING = 16            # beats between touch holds


def _finish_touch_holds(layout, timing, support, count, repeat_accents):
    """Turn up to `count` lone on-beat hits followed by a rest into touch holds on C."""
    if count <= 0:
        return layout
    beats = sorted({note.beat for note in layout.notes})
    following = dict(zip(beats, beats[1:]))
    candidates = []
    for beat in beats:
        here = [note for note in layout.notes if note.beat == beat]
        if (beat % 1 or len(here) != 1 or not isinstance(here[0], (Tap, Touch)) or beat not in following
                or _locked(layout, beat) or getattr(here[0], "brk", False)):
            continue
        # Nothing else may still be sounding when the hold starts.
        if any(isinstance(note, (Hold, Slide, TouchHold)) and note.beat < beat
               and timing.audio_seconds(note.beat) + 4 > timing.audio_seconds(beat)
               and _note_end(note, timing) > timing.audio_seconds(beat) - CONTACT for note in layout.notes):
            continue
        room = following[beat] - beat - TOUCH_HOLD_ROOM
        seconds = timing.audio_seconds(beat)
        spb = 60 / timing.chart.bpm_at(beat)
        lengths = [length for length in TOUCH_HOLD_LENGTHS
                   if length <= room and TOUCH_HOLD_SECONDS[0] <= float(length) * spb <= TOUCH_HOLD_SECONDS[1]]
        if not lengths:
            continue
        sound = max(support(beat, seconds, length) for length in lengths) if support else 0.0
        structure = 0.3 * (beat % 4 == 0) + 0.2 * (beat % 16 == 0)
        candidates.append((sound + structure, beat, here[0], lengths))
    placed = []
    for _, beat, note, lengths in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if len(placed) >= count:
            break
        if any(abs(beat - other) < TOUCH_HOLD_SPACING for other in placed):
            continue
        others = [other for other in layout.notes if other is not note]
        for length in lengths:
            hold = TouchHold(beat, "C", length, fw=not placed)
            ordered = ChartData(timing.chart.tempo, [*others, hold]).canonical().notes
            actions = _actions(ordered, timing, layout.techniques)
            if (has_pad_conflict(actions, _authored_actions(actions, timing, layout.locked))
                    or not (schedules := _schedule(actions, EMPTY_HANDS))):
                continue
            if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
                continue
            _, hands, schedule = schedules[0]
            layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                             adjustments=layout.adjustments + ((int(beat // 4), "touch_hold"),))
            placed.append(beat)
            break
    return layout


def _note_end(note, timing):
    """Seconds at which a hold, slide or touch hold lets go."""
    return max(action.end for action in _moment_actions(note, timing))


CHORD_HOLD_SPACING = 2             # beats from any other hold


def _finish_chord_holds(layout, timing, quiet, support, share, repeat_accents):
    """Sustain chords where the sound carries until about `share` of hits hold.

    Most holds in authored Master charts start inside a chord and last half a
    beat to a beat. A tap chord becomes a hold pair, or a hold and a tap.
    """
    moments = [(timing.audio_seconds(beat), tuple(notes))
               for beat, notes in groupby(layout.notes, key=lambda note: note.beat)]
    active = [notes for _, notes in moments if notes[0].beat not in quiet]
    have = sum(any(isinstance(note, Hold) for note in notes) for notes in active)
    wanted = round(share * len(active)) - have
    if wanted <= 0:
        return layout
    candidates = []
    for seconds, notes in moments:
        if notes[0].beat in quiet or len(notes) != 2:
            continue
        if not all(isinstance(note, Tap) and not (note.brk or note.ex or note.star) for note in notes):
            continue
        beat = notes[0].beat
        spb = 60 / timing.chart.bpm_at(beat)
        lengths = [length for length in CHORD_HOLD_LENGTHS
                   if CHORD_HOLD_SECONDS[0] <= float(length) * spb <= CHORD_HOLD_SECONDS[1]]
        scored = [(support(beat, seconds, length), length) for length in lengths]
        scored = [(score, length) for score, length in scored if score > 0]
        if scored:
            best = max(score for score, _ in scored)
            candidates.append((best, seconds, notes, [length for score, length in scored if score >= best - 0.15]))
    for _, seconds, taps, lengths in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if wanted <= 0:
            break
        # Back-to-back chord holds read as one pattern stamped twice ({16}8/1h,,6,,8/1h).
        if any(isinstance(note, Hold) and abs(note.beat - taps[0].beat) < CHORD_HOLD_SPACING
               for note in layout.notes):
            continue
        others = [note for note in layout.notes if note not in taps]
        context = [note for note in others if abs(timing.audio_seconds(note.beat) - seconds) < 5]
        options = [[Hold(tap.beat, tap.button, length) for tap in taps] for length in lengths]
        options += [[Hold(taps[index].beat, taps[index].button, length), taps[1 - index]]
                    for length in lengths for index in (0, 1)]
        for notes in options:
            if not _notes_fit_two_hands([*context, *notes], timing, layout.authored):
                continue
            ordered = ChartData(timing.chart.tempo, [*others, *notes]).canonical().notes
            if _fit_repeats(tap_history(()), ordered, repeat_accents) is None:
                continue
            actions = _actions(ordered, timing, layout.techniques)
            if has_pad_conflict(actions) or not (schedules := _schedule(actions, EMPTY_HANDS)):
                continue
            _, hands, schedule = schedules[0]
            reason = "chord_hold_pair" if all(isinstance(note, Hold) for note in notes) else "chord_hold"
            layout = replace(layout, notes=tuple(ordered), hands=hands, schedule=schedule,
                             adjustments=layout.adjustments + ((int(taps[0].beat // 4), reason),))
            wanted -= 1
            break
    return layout


def _fit_paired_slides(layout, timing, starts, quiet, cutoff, repeat_accents):
    technique_beats = {beat for technique in layout.techniques for beat in technique.beats}
    steps = starts if isinstance(starts, Mapping) else dict.fromkeys(starts, 1)
    three_cells = ((beat, step, 3) for beat, step in steps.items() if steps.get(beat + 2 * step) == step)
    opportunities = chain(three_cells, ((beat, step, 2) for beat, step in steps.items()))
    for start, step, cell_count in opportunities:
        width = 2 * step
        cells = tuple(start + width * i for i in range(cell_count))
        stop = start + width * cell_count
        if any(start < beat < stop for beat, _ in timing.chart.tempo):
            continue
        if any(start <= beat < stop for beat in quiet | technique_beats):
            continue
        left, right = timing.audio_seconds(start), timing.audio_seconds(stop)
        if left < 0 or right > cutoff:
            continue
        old = tuple(note for note in layout.notes if start <= note.beat < stop)
        old_beats = {note.beat for note in old}
        if any(sum(cell <= beat < cell + width for beat in old_beats) < 4 for cell in cells):
            continue
        if any(action.kind in {"slide", "hold"} and action.end > right
               for note in old for action in _moment_actions(note, timing)):
            continue
        kept = tuple(note for note in layout.notes if note.beat < start or note.beat >= stop)
        surrounding = _actions(kept, timing, layout.techniques)
        context = [action for action in surrounding if action.end >= left - 0.35 and action.start <= right + 0.35]

        def fits(actions):
            local = sorted(context + actions, key=lambda action: (action.start, action.end, action.button))
            return not has_pad_conflict(local) and bool(_schedule(local, EMPTY_HANDS))

        duration = slide_duration(QUICK_SLIDE, timing.chart.bpm_at(start))
        variants = [
            [(notes, actions) for notes in paired_slide_cells(cell, step, duration)
             if fits(actions := _actions(notes, timing))]
            for cell in cells
        ]
        for combination in islice(product(*variants), 2048):
            if any(all(a.start == b.start and a.paths == b.paths for a, b in zip(first, second, strict=True))
                   for (first, _), (second, _) in pairwise(combination)):
                continue
            if not fits([action for _, actions in combination for action in actions]):
                continue
            slides = [note for notes, _ in combination for note in notes]
            notes = tuple(ChartData(timing.chart.tempo, [*kept, *slides]).canonical().notes)
            if _fit_repeats(tap_history(()), notes, repeat_accents) is None:
                continue
            actions = _actions(notes, timing, layout.techniques)
            if has_pad_conflict(actions) or not (schedules := _schedule(actions, EMPTY_HANDS)):
                continue
            _, hands, schedule = schedules[0]
            added = {note.beat for note in slides}
            return replace(layout, notes=notes, hands=hands, schedule=schedule), {
                "name": "paired_slides", "seconds": round(left, 3), "end_seconds": round(right, 3),
                "stars": len(slides),
                "released_anchors": [str(beat) for beat in sorted(old_beats - added)],
                "added_anchors": [str(beat) for beat in sorted(added - old_beats)],
            }
    return layout, None


def arrange(plan, tempo, first, duration, *, song_end=None, slide_patterns=False,
            repeat_accents=frozenset(), slide_support=None, chord_accents=frozenset(), landing_support=None,
            paired_slide_starts=(), repeat_pair_support=None, slow_chords=False,
            spaced_chord_strength=None, spaced_chord_rate=0.0, spaced_slide_share=0.0, paced=False,
            hold_support=None, chord_hold_share=0.0, reuse=(), touch_holds=0):
    if plan.get("schema_version") != 1:
        raise ValueError("expected a version 1 WHAT plan")
    scale, motif_scale = plan["when_ticks_per_beat"], plan["motif_ticks_per_beat"]
    if not all(isinstance(value, int) and value > 0 for value in (scale, motif_scale)):
        raise ValueError("expected positive integer tick resolutions")
    if not (isfinite(first) and isfinite(duration) and duration > 0 and tempo and tempo[0][0] == 0
            and all(isfinite(bpm) and bpm > 0 for _, bpm in tempo)
            and all(a[0] < b[0] for a, b in zip(tempo, tempo[1:]))):
        raise ValueError("expected a valid tempo map and positive audio duration")
    cutoff = duration if song_end is None else song_end
    if not isfinite(cutoff) or not 0 < cutoff <= duration:
        raise ValueError("song end must lie inside the audio")
    timing = _LayoutTiming(ChartData(tempo, []), first, {})
    timing.linked_hands = paced
    trimmed = 0
    states = [Layout()]
    requested = 0
    recent_motifs = []
    recent_movement_reuses = 0
    varied_recent_motifs = 0
    spaced_rapid_taps = 0
    minimum_bar = 0
    last_technique = {name: -float("inf") for name in ("continuous", "umiyuri")}
    protected_beats, breaks = set(), set()
    windows = [_lighten_break_motifs(window) for window in plan["windows"]]
    following = [None] * len(windows)
    next_anchors = ()
    for index in reversed(range(len(windows))):
        following[index] = next_anchors
        times = (timing.audio_seconds(Fraction(item["beat_tick"], scale))
                 for item in windows[index]["anchors"][:2])
        next_anchors = (tuple(time for time in times if time < cutoff) + next_anchors)[:2]
    for window, next_anchors in zip(windows, following, strict=True):
        bar, span = window["start_bar"], window["span_bars"]
        if not isinstance(bar, int) or bar < minimum_bar or span not in (1, 2):
            raise ValueError("WHAT windows must be ordered, disjoint, and one or two bars")
        minimum_bar = bar + span
        anchors = []
        for item in window["anchors"]:
            beat = Fraction(item["beat_tick"], scale)
            now = timing.audio_seconds(beat)
            if not bar * 4 <= beat < (bar + span) * 4 or (anchors and beat <= anchors[-1][0]):
                raise ValueError("anchors must be ordered inside their window")
            if abs(now - item["seconds"]) > 0.001 or not -EPSILON <= now < duration:
                raise ValueError("WHAT anchors do not match the supplied audio and tempo map")
            anchors.append((beat, now))
        requested += len(anchors)
        phrases = window.get("phrase_by_anchor", ["active"] * len(anchors))
        quiet = {beat for (beat, _), phrase in zip(anchors, phrases, strict=True) if phrase in {"break", "pre-drop"}}
        protected_beats.update(quiet)
        breaks.update(beat for (beat, _), phrase in zip(anchors, phrases, strict=True) if phrase == "break")
        count = sum(now < cutoff for _, now in anchors)
        trimmed += len(anchors) - count
        anchors = anchors[:count]
        if not anchors:
            continue
        track_movement = not quiet and count >= 4
        if track_movement:
            recent_motifs = [(end, key) for end, key in recent_motifs if bar - end < PATTERN_MEMORY_BARS]
            recent_uses = Counter(key for _, key in recent_motifs)
        option = window["selected"]
        boundary = min(cutoff, timing.audio_seconds(Fraction((bar + span) * 4)))
        if slide_patterns and not quiet and anchors[0][1] >= max(last_technique.values()) + 9:
            technical = []
            for name in sorted(last_technique, key=last_technique.get):
                if anchors[0][1] < last_technique[name] + 19:
                    continue
                viable = []
                for technique, variation in technique_options(name, anchors, timing, boundary, motif_scale):
                    if slide_support is not None:
                        strengths = [
                            slide_support(beat, seconds, gesture["wait_ticks"] / motif_scale,
                                          gesture["duration_ticks"] / motif_scale)
                            for (beat, seconds), group in zip(anchors, variation, strict=True)
                            for gesture in group if gesture["kind"] == "slide"
                        ]
                        if strengths[0] < 0.32 or max(strengths) < 0.55:
                            continue
                    choices = _layout_candidates(states, anchors, variation, timing, motif_scale, boundary,
                                                 bar, quiet, technique=technique, repeat_accents=repeat_accents,
                                                 next_anchors=next_anchors)
                    if choices:
                        kept = []
                        if option is not None:
                            original = option["gestures_by_anchor"][:count]
                            retained = preserve_surroundings(technique, anchors, variation, original, timing, motif_scale)
                            if retained != variation:
                                kept = _layout_candidates(
                                    states, anchors, retained, timing, motif_scale, boundary, bar, quiet,
                                    "preserved_technique_surroundings", technique=technique,
                                    repeat_accents=repeat_accents, next_anchors=next_anchors,
                                    relocate_technique_taps=False,
                                )
                        viable.append((kept or choices, technique, bool(kept)))
                    if len(viable) == 3:
                        break
                if viable:
                    technical, technique, _ = min(
                        viable, key=lambda item: (item[0][0].dropped, -len(item[1].beats), not item[2], item[0][0].cost)
                    )
                    last_technique[name] = timing.audio_seconds(technique.beats[0])
                    break
            if technical:
                states = technical
                continue
        if option is None:
            states = [_single_taps(state, anchors, bar, False, quiet, repeat_accents, paced) for state in states]
            continue
        groups = option["gestures_by_anchor"][:count]
        choices = _layout_candidates(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                                     repeat_accents=repeat_accents, next_anchors=next_anchors)
        accent_groups = groups if choices else None
        accent_adjustment = None
        short = set()
        if not choices:
            choices = _layout_candidates(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                                         "varied_repeated_taps", repeat_accents=repeat_accents, vary_repeats=True,
                                         next_anchors=next_anchors)
        if not choices:
            short = {beat for beat in forced_short_anchors(anchors, groups, motif_scale)
                     if timing.chart.bpm_at(beat) >= 120}
            backups = [option["gestures_by_anchor"][:count] for option in window.get("fallbacks", ())]
            if track_movement and recent_uses:
                backups.sort(key=lambda groups: recent_uses[movement_signature(groups)])
            alternatives = ((backup, "alternate_motif") for backup in backups)
            selected_slides = _active_simple_slides(anchors, groups, quiet)
            if selected_slides:
                full_slide_backups, fewer_slide_backups, other_backups = [], [], []
                for backup, reason in alternatives:
                    slides = _active_simple_slides(anchors, backup, quiet)
                    if slides >= selected_slides:
                        full_slide_backups.append((backup, reason))
                    elif slides:
                        fewer_slide_backups.append((backup, reason))
                    else:
                        other_backups.append((backup, reason))
                repairs = _slide_route_alternatives(anchors, groups, timing, motif_scale, quiet)
                fewer_slide_backups.sort(key=lambda item: -_active_simple_slides(anchors, item[0], quiet))
                partial = ()
                if selected_slides > 1 and not short:
                    conversions = _single_slide_to_tap_alternatives(anchors, groups, quiet)
                    partial = ((item, "one_slide_to_tap") for item in islice(conversions, 6))
                alternatives = chain(full_slide_backups, ((repair, "rerouted_slide") for repair in islice(repairs, 6)),
                                     partial, fewer_slide_backups, other_backups)
            fast_active = (plan.get("level", 0) >= 13.5 and not quiet and count >= 6
                           and anchors[-1][1] - anchors[0][1] <= 0.28 * (count - 1))
            for alternate, reason in alternatives:
                mixed = _mixed_stationary_backup(groups, alternate) if fast_active else None
                if mixed is not None:
                    choices = _layout_candidates(
                        states, anchors, mixed, timing, motif_scale, boundary, bar, quiet,
                        "mixed_stationary_backup", repeat_accents=repeat_accents, next_anchors=next_anchors,
                    )
                    if choices:
                        accent_groups, accent_adjustment = mixed, "mixed_stationary_backup"
                        break
                choices = _layout_candidates(states, anchors, alternate, timing, motif_scale, boundary,
                                             bar, quiet, reason, repeat_accents=repeat_accents, next_anchors=next_anchors)
                if choices:
                    accent_groups, accent_adjustment = alternate, reason
                    break
        if accent_groups is not None and quiet:
            for alternate in _quiet_contact_variations(anchors, accent_groups, quiet):
                moved_touch = any(before != after and after[0]["kind"] == "touch"
                                  for before, after in zip(accent_groups, alternate, strict=True))
                reason = "varied_quiet_touches" if moved_touch else "varied_quiet_taps"
                varied = _layout_candidates(
                    states, anchors, alternate, timing, motif_scale, boundary, bar, quiet,
                    accent_adjustment or reason, repeat_accents=repeat_accents,
                    next_anchors=next_anchors,
                )
                if (varied and varied[0].dropped <= choices[0].dropped
                        and varied[0].cost <= choices[0].cost):
                    accent_groups, choices = alternate, varied
                    break
        if accent_groups is not None and not quiet:
            for _ in range(2):
                variations = _rapid_tap_variations(anchors, accent_groups, repeat_accents, repeat_pair_support)
                for alternate in islice(variations, RAPID_TAP_VARIATION_LIMIT):
                    spaced = _layout_candidates(
                        states, anchors, alternate, timing, motif_scale, boundary, bar, quiet,
                        accent_adjustment or "spaced_rapid_tap", repeat_accents=repeat_accents,
                        next_anchors=next_anchors,
                    )
                    if (spaced and spaced[0].dropped <= choices[0].dropped
                            and spaced[0].cost <= choices[0].cost + MOTIF_VARIATION_EXTRA_COST):
                        accent_groups, choices = alternate, spaced
                        spaced_rapid_taps += 1
                        break
                else:
                    break
        if track_movement and accent_groups is not None:
            key = movement_signature(accent_groups)
            if recent_uses[key] and not paced:      # by sections, a phrase may say the same thing twice
                variants = ((movement_signature(item), item)
                            for item in _tap_variations(anchors, accent_groups, repeat_accents))
                fresh = ((signature, item) for signature, item in variants if not recent_uses[signature])
                for signature, alternate in islice(fresh, MOTIF_VARIATION_LIMIT):
                    varied = _layout_candidates(
                        states, anchors, alternate, timing, motif_scale, boundary, bar, quiet,
                        accent_adjustment or "varied_recent_motif", repeat_accents=repeat_accents,
                        next_anchors=next_anchors,
                    )
                    if (varied and varied[0].dropped <= choices[0].dropped
                            and varied[0].cost <= choices[0].cost + MOTIF_VARIATION_EXTRA_COST):
                        key, accent_groups, choices = signature, alternate, varied
                        varied_recent_motifs += 1
                        break
            recent_movement_reuses += int(recent_uses[key] > 0)
            recent_motifs.append((bar + span, key))
        if accent_groups is not None and landing_support is not None and not quiet:
            for alternate in _aligned_triplet_slides(anchors, accent_groups, timing, motif_scale, landing_support):
                adjusted = _layout_candidates(
                    states, anchors, alternate, timing, motif_scale, boundary, bar, quiet,
                    "triplet_slide_release", repeat_accents=repeat_accents, next_anchors=next_anchors,
                )
                if (adjusted and adjusted[0].dropped <= choices[0].dropped
                        and adjusted[0].cost <= choices[0].cost + MOTIF_VARIATION_EXTRA_COST):
                    choices, accent_groups = adjusted, alternate
                    break
        if accent_groups is not None:
            accented = []
            if slide_support is not None:
                accented = _place_accent_slide(states, anchors, accent_groups, timing, motif_scale, boundary, bar,
                                               quiet, slide_support, repeat_accents, next_anchors)
            if not accented and chord_accents:
                accented = _place_accent_chord(states, choices, anchors, accent_groups, timing, motif_scale,
                                               boundary, bar, quiet, chord_accents, repeat_accents, next_anchors)
            if not accented and slide_support is not None:
                accented = _place_accent_slide(states, anchors, accent_groups, timing, motif_scale, boundary, bar,
                                               quiet, slide_support, repeat_accents, next_anchors, paired=True)
            choices = accented or choices
        if not choices and short:
            choices = _layout_candidates(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                                         "forced_16th_slide", short, repeat_accents=repeat_accents,
                                         next_anchors=next_anchors)
        if not choices and any(note["kind"] != "tap" for group in groups for note in group):
            choices = _layout_candidates(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                                         "sustains_to_taps", repeat_accents=repeat_accents,
                                         next_anchors=next_anchors)
        if not choices:
            choices = _partial_motif(states, anchors, groups, timing, motif_scale, boundary, bar, quiet,
                                     repeat_accents, next_anchors)
        states = choices or [_single_taps(state, anchors, bar, True, quiet, repeat_accents, paced) for state in states]
    best = min(states, key=lambda item: (item.dropped, item.cost))
    simplified_contacts = _simplified_contacts(windows, best.notes, best.adjustments, scale)
    paired_slides = None
    if slide_patterns and paired_slide_starts:
        best, paired_slides = _fit_paired_slides(best, timing, paired_slide_starts, protected_beats,
                                               cutoff, repeat_accents)
    reserved = protected_beats | {beat for item in best.techniques for beat in item.beats}
    if slide_support is not None and landing_support is not None:
        best = _accented_slide_releases(best, timing, reserved, cutoff, slide_support, landing_support,
                                        repeat_accents)
    if slow_chords and isinstance(chord_accents, Mapping):
        best = _finish_slow_chords(best, timing, reserved, chord_accents)
    if spaced_chord_strength is not None and spaced_chord_rate > 0:
        best = _finish_spaced_chords(best, timing, reserved, spaced_chord_strength, spaced_chord_rate,
                                     repeat_accents)
    if slide_support is not None and spaced_slide_share > 0:
        if paced:       # by sections: the light beats and calm sections get slides too, often long ones
            rests = breaks | {beat for item in best.techniques for beat in item.beats}
            best = _finish_spaced_slides(best, timing, rests, slide_support, spaced_slide_share, cutoff,
                                         gap=PACED_SLIDE_GAP, long_share=LONG_SLIDE_SHARE, failed=set(),
                                         repeat_accents=repeat_accents)
        else:
            best = _finish_spaced_slides(best, timing, reserved, slide_support, spaced_slide_share, cutoff)
    if hold_support is not None and chord_hold_share > 0:
        best = _finish_chord_holds(best, timing, reserved, hold_support, chord_hold_share, repeat_accents)
    phrase_reuse = []
    if reuse:
        best, phrase_reuse = _apply_reuse(best, timing, reuse, repeat_accents, cutoff)
    best = _finish_touch_holds(best, timing, hold_support, touch_holds, repeat_accents)
    best = _finish_trigger_taps(best, timing, repeat_accents, drop_landings=landing_support is not None, clear=paced)
    if paced and slide_support is not None and spaced_slide_share > 0:
        best = _drop_blurred_stars(best, timing, repeat_accents)
        # Some slides went back to taps, most because they ended on a hit; give others their place, now also in
        # dense parts where the other hand can play on.
        skip, failed = set(), set()
        for _ in range(SLIDE_ROUNDS):
            before = best
            best = _finish_spaced_slides(best, timing, rests, slide_support, spaced_slide_share, cutoff,
                                         gap=DENSE_SLIDE_GAP, long_share=LONG_SLIDE_SHARE, skip=skip,
                                         failed=failed, repeat_accents=repeat_accents)
            stars = {note.beat for note in best.notes if isinstance(note, Slide)}
            best = _finish_trigger_taps(best, timing, repeat_accents, drop_landings=landing_support is not None,
                                        clear=True)
            dropped = stars - {note.beat for note in best.notes if isinstance(note, Slide)}
            if not dropped or best is before:
                break
            skip |= dropped
    _verify(best, timing, cutoff, repeat_accents)
    technique_report = [{"name": item.name, "seconds": round(timing.audio_seconds(item.beats[0]), 3),
                         "stars": len(item.beats) if item.name == "continuous" else len(item.beats) // 3}
                        for item in best.techniques]
    if paired_slides is not None:
        technique_report.append(paired_slides)
    chart = ChartData(tempo, list(best.notes)).canonical()
    placed = len({note.beat for note in chart.notes})
    return TimedChart(chart, first, {}), {
        "requested_anchors": requested, "placed_anchors": placed, "note_count": len(chart.notes),
        "trimmed_tail_anchors": trimmed, "audible_cutoff_seconds": round(cutoff, 6),
        "simplified_contacts": simplified_contacts,
        "recent_movement_reuses": recent_movement_reuses, "varied_recent_motifs": varied_recent_motifs,
        "spaced_rapid_taps": spaced_rapid_taps, "phrase_reuse": phrase_reuse,
        "note_types": dict(Counter(type(note).__name__.lower() for note in chart.notes)),
        "festival_slides": sum(isinstance(note, Slide) and len(note.paths[0].segments) == 2
                                 for note in chart.notes),
        "slide_patterns": technique_report,
        "hand_actions": {"left": sum(side == 0 for _, side in best.schedule),
                         "right": sum(side == 1 for _, side in best.schedule)},
        "adjustments": [{"bar": bar, "reason": reason} for bar, reason in best.adjustments],
    }

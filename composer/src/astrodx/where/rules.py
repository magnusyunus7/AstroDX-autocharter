"""Charting rules shared by the arranger and its final checks."""

from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction

import numpy as np

EPSILON = 1e-7
CONTACT = 0.092
QUICK_SLIDE = Fraction(1, 2)       # [8:1]
SHORT_SLIDE = Fraction(1, 4)       # [16:1]
HOLD_HAND_RECOVERY = 0.075
SLIDE_HAND_RECOVERY = 0.11         # seconds after completing a slide
SPLASH_TRAIL = 0.10                # seconds a passed pad stays unsafe for a tap (early judgment)


def slide_duration(duration, bpm, force_short=False):
    if duration > QUICK_SLIDE:
        return duration
    return SHORT_SLIDE if bpm < 120 or force_short else QUICK_SLIDE


def forced_short_anchors(anchors, groups, motif_scale):
    """Find runs of three-sixteenth slide starts that can use the rare quick form."""
    eligible = set()
    run = []
    for (beat, _), group in zip(anchors, groups, strict=True):
        quick = any(gesture["kind"] == "slide" and not gesture.get("segments") and
                    Fraction(gesture["duration_ticks"], motif_scale) <= QUICK_SLIDE for gesture in group)
        if not quick or (run and beat - run[-1] != Fraction(3, 4)):
            if len(run) >= 3:
                eligible.update(run)
            run = []
        if quick:
            run.append(beat)
    if len(run) >= 3:
        eligible.update(run)
    return eligible


def slide_landing_gap(bpm):
    """Same-pad return spacing after a landing, in seconds."""
    return (0.5 if bpm <= 160 else 1.0) * 60 / bpm


def has_pad_conflict(actions, exempt=frozenset()):
    """Check presses, releases, and overlapping contacts along a slide path.

    `exempt` holds the indices of actions copied from authored charts: a clash
    between two of them is how the chart was written (a star chained onto a
    launching star, a tap close behind a moving star) and is not counted. A
    mapping from index to phrase counts only clashes inside one phrase as written."""
    if isinstance(exempt, dict):
        def clash(first, second):
            return not (first in exempt and exempt[first] == exempt.get(second))
    else:
        def clash(first, second):
            return not (first in exempt and second in exempt)

    presses = defaultdict(list)
    blocks = []
    start_contacts = {}
    waypoints = []
    taps = []
    touches = defaultdict(list)
    for index, action in enumerate(actions):
        if action.sensor is not None:
            contacts = touches[action.sensor]
            if any(action.start <= stop + EPSILON and start <= action.end + EPSILON and clash(index, owner)
                   for start, stop, owner in contacts):
                return True
            contacts.append((action.start, action.end, index))
            continue
        contact = (round(action.start, 7), action.button)
        if contact in start_contacts and clash(index, start_contacts[contact]):
            return True
        start_contacts.setdefault(contact, index)
        presses[action.button].append((action.start, index))
        if action.kind == "hold":
            blocks.append((action.button, action.start + EPSILON, action.end + EPSILON, index))
        if action.kind == "slide":
            presses[action.destination].append((action.end, index))
            blocks.append((action.destination, action.end - EPSILON,
                           action.end + action.pad_gap - EPSILON, index))
        if action.kind in {"tap", "star"}:
            taps.append((action.button, action.start, action.end, index))
        if action.waypoint:
            waypoints.append((*action.waypoint, index))
        waypoints.extend((*contact, index) for contact in (*action.handoffs, *action.sweep))
    if touches:
        for index, action in enumerate(actions):
            for sensor, start, end in action.touch_sweep:
                if any(start <= stop + EPSILON and hit <= end + EPSILON and clash(index, owner)
                       for hit, stop, owner in touches[sensor]):
                    return True
    occupied = defaultdict(list)
    if waypoints:
        for button, start, end, owner in blocks + taps:
            occupied[button].append((start, end, owner))
    for button, start, end, owner in waypoints:
        for other_start, other_end, other_owner in occupied[button]:
            if (owner != other_owner and start <= other_end + EPSILON and other_start <= end + EPSILON
                    and clash(owner, other_owner)):
                return True
        occupied[button].append((start, end, owner))
    blocks.extend(waypoints)
    for entries in presses.values():
        entries.sort()
    for button, start, end, owner in blocks:
        events = presses.get(button, ())
        cursor = bisect_left(events, (start, -1))
        while cursor < len(events) and events[cursor][0] <= end:
            if events[cursor][1] != owner and clash(owner, events[cursor][1]):
                return True
            cursor += 1
    return False


def musical_end(frames, rms, duration):
    """Trim a sustained near-silent tail after the last audible frames."""
    if len(frames) < 2 or len(frames) != len(rms):
        return duration
    threshold = max(1e-4, 0.055 * float(np.quantile(rms, 0.8)))
    audible = np.flatnonzero(rms > threshold)
    if not len(audible):
        return duration
    hop = float(frames[1] - frames[0])
    cutoff = min(duration, float(frames[audible[-1]]) + hop)
    return cutoff if duration - cutoff >= 0.45 else duration

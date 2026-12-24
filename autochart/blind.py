"""Blind spots: notes the player cannot see properly at the moment they have to read them.

Two kinds:
  arm    - a hand is pinned on a hold or tracing a slide, and its forearm lies over the place where the
           note shows up (the player stands at the bottom, so a raised arm covers what is below the hand);
  stack  - the note is drawn on top of, or right behind, another note: a head arriving in the tail of a
           hold on the same button, a touch on the lane of a hold that is still coming in, a touch on a
           sensor that is still showing the previous touch, a touch on the lane of a tap landing with it.

The geometry is a model, not a measurement: forearms are straight strips from the hand to a point below
the screen on that hand's side.  tools/blind_spots.py checks it against what official charts avoid.
"""
import math

from . import player

SHOULDER = ((-0.70, -1.85), (0.70, -1.85))   # where each forearm comes from, in screen radii
ARM_W = 0.17                                  # half the width of a forearm
HAND_R = 0.20                                 # the hand itself
READ_FROM, READ_TO = 0.35, 0.08               # a note is read from 0.35 s to 0.08 s before it is hit
MIN_COVER = 0.15                              # the arm must be there for this much of that time
TAIL = 0.15                                   # a head this soon after a hold ends on its button sits in the tail
TOUCH_SHOW = 0.25                             # a touch is still on screen this long before it is hit


def _seg_dist(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay + 1e-12)
    t = min(1.0, max(0.0, t))
    return math.hypot(p[0] - a[0] - t * ax, p[1] - a[1] - t * ay)


def under_arm(p, hand_pos, h):
    return math.dist(p, hand_pos) < HAND_R or _seg_dist(p, hand_pos, SHOULDER[h]) < ARM_W


def look_points(n):
    """Where the eye has to be to read the note: the outer part of its lane, or its sensor."""
    x, y = player.pos_of(n["p"])
    if isinstance(n["p"], int):
        return [(x * r, y * r) for r in (0.55, 0.75, 0.95)]
    return [(x, y)]


def pinned(notes, sim=None):
    """[(hand, t0, t1, pos0, pos1, note index)] for every hold and slide trace the simulator plays."""
    sim = sim or player.simulate(notes)
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    out = []
    for m in sim["moves"]:
        if m["kind"] in ("hold", "slide") and (m["i"], m["kind"]) in tk:
            x = tk[(m["i"], m["kind"])]
            if x["end_t"] - x["t"] >= MIN_COVER:
                out.append((m["hand"], x["t"], x["end_t"], x["pos"], x["end_pos"], m["i"]))
    return out


def cover_of(n, pins, skip=None, mirror=False):
    """(hand, pinning note index) if note n has to be read under a pinned arm, else None."""
    a, b = n["sec"] - READ_FROM, n["sec"] - READ_TO
    pts = look_points(n)
    if mirror:
        pts = [(-x, y) for x, y in pts]
    for h, t0, t1, p0, p1, j in pins:
        if j == skip or min(b, t1) - max(a, t0) < MIN_COVER:
            continue
        tm = (max(a, t0) + min(b, t1)) / 2.0
        f = 0.0 if t1 <= t0 else (tm - t0) / (t1 - t0)
        hp = (p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1]))
        if sum(1 for p in pts if under_arm(p, hp, h)) * 2 > len(pts):
            return (h, j)
    return None


def arm_cover(notes, sim=None, pins=None, mirror=False):
    """{note index: (hand whose arm covers it, index of the note pinning that hand)}.
    mirror=True asks the same about each note's left-right mirror position (a baseline)."""
    pins = pinned(notes, sim) if pins is None else pins
    out = {}
    for i, n in enumerate(notes):
        if not n.get("nohead"):
            c = cover_of(n, pins, skip=i, mirror=mirror)
            if c:
                out[i] = c
    return out


def exposed(notes, pins):
    """Indices of note heads that have to be read while some hand is pinned (the notes arm_cover can flag)."""
    out = set()
    for i, n in enumerate(notes):
        if n.get("nohead"):
            continue
        a, b = n["sec"] - READ_FROM, n["sec"] - READ_TO
        if any(j != i and min(b, t1) - max(a, t0) >= MIN_COVER for h, t0, t1, p0, p1, j in pins):
            out.add(i)
    return out


def _lane(p):
    """Button whose lane a sensor lies on (A and B sensors), else None."""
    return int(p[1]) if isinstance(p, str) and p[0] in "AB" else None


def stacks(notes):
    """{note index: kind} for notes drawn on top of or right behind another note."""
    out = {}
    heads = [(i, n) for i, n in enumerate(notes) if not n.get("nohead")]
    holds = [(n["p"], n["sec"], n["sec"] + float(n.get("dur", 0)) * 60.0 / n["bpm"], i) for i, n in heads if n["k"] == "hold"]
    ring = [(n["p"], n["sec"], i) for i, n in heads if isinstance(n["p"], int)]
    last_touch = {}
    for i, n in heads:
        t, p = n["sec"], n["p"]
        if isinstance(p, int):
            if any(b == p and j != i and e - 1e-4 <= t <= e + TAIL and e - s > 0.3 for b, s, e, j in holds):
                out[i] = "hold tail"
            continue
        lane = _lane(p)
        if lane is not None:
            if any(b == lane and s - 0.1 <= t <= e - 0.15 and e - s > 0.3 for b, s, e, j in holds):
                out[i] = "under a hold"
            elif any(b == lane and 1e-4 < abs(t - s) <= 0.12 for b, s, j in ring):
                out[i] = "on a tap's lane"
        if n["k"] == "touch":
            if p in last_touch and 1e-4 < t - last_touch[p] <= TOUCH_SHOW and i not in out:
                out[i] = "touch on touch"
            last_touch[p] = t
    return out


def spots(notes, sim=None):
    """{note index: 'arm' or a stack kind}."""
    out = {i: "arm" for i in arm_cover(notes, sim)}
    for i, k in stacks(notes).items():
        out.setdefault(i, k)
    return out

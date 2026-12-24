"""Two-handed player simulator.

Every note becomes one or more *tasks* (be at a place at a time, maybe stay busy
for a while and end somewhere else).  A beam search assigns tasks to the left and
right hand so that total effort is minimal, the way a player reads a chart.  The
result says, for every hand movement, how far the hand travelled and how much
time it had, which is what "jumpy" means physically.

Effort of a movement = (shortest time a hand needs for that distance) / (time it
actually has).  The time-vs-distance limit is not assumed: `calibrate()` takes it
from the fastest movements found in official charts (see data/human_limit.json).

Geometry: ring radius 1, button i at angle (i - 0.5) * 45 deg clockwise from the top.
"""
import json
import math
import os

import numpy as np

from . import corpus

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT = os.path.join(HERE, "data", "human_limit.json")
# AstroDX is played with one finger of each hand, so one hand does one thing at a time.
ONE_HAND = 0.0           # two buttons can never share a hand
TOUCH_MERGE = 0.35       # simultaneous touch notes this close together count as one press
HAND_MODEL = os.path.join(HERE, "data", "hand_model.json")
# Checked against hand-cam videos of BULK UP and INTERNET OVERDOSE (11 hold / slide moments):
# side preference at half the learned strength and no two-hand position table gets all 11 right;
# the full table gets 8, no side preference at all gets 4.
ZONE_W = 0.5
PAIR_W = 0.0
_hm = {}


def sector(p):
    """0-7 = the eighth of the ring a point is in (button i -> i-1), 8 = centre."""
    if math.hypot(p[0], p[1]) < 0.3:
        return 8
    return int((math.atan2(p[0], p[1]) % (2 * math.pi)) / (math.pi / 4)) % 8


def hand_model():
    """Learned from well-liked DX charts (tools/hand_study.py): where each hand goes and
    which two-hand positions occur. Missing file -> neutral."""
    if not _hm:
        if os.path.exists(corpus.find("hand_model.json")):
            _hm.update(json.load(open(corpus.find("hand_model.json"))))
        else:
            _hm.update({"zone": [[0.0] * 9, [0.0] * 9], "pair": [[0.0] * 9 for _ in range(9)], "right_bias": 0.0})
    return _hm
BEAM = int(os.environ.get("SIM_BEAM", 1))
# Where a hand waits when it has nothing to do, and after how many idle seconds it starts drifting there
# (0 = it stays where it last played).
REST_AFTER = float(os.environ.get("SIM_REST_AFTER", 0.0))
REST_POS = ((-0.75, float(os.environ.get("SIM_REST_Y", -0.6))), (0.75, float(os.environ.get("SIM_REST_Y", -0.6))))
# A star and its slide are one gesture: the hand that taps the star means to trace it.
#   STAR_KEEP: what it costs the other hand to take over the trace;
#   STAR_AWAY: how much of the effort of getting back to the star in time counts against using the
#              star's hand for something else in between.
# Seconds before a hold's end at which its hand may leave.  The game would allow 0.2; the players filmed keep
# the hand down (it stays on a one-beat hold while the other hand takes a slide starting on that button).
# 0.1 until 2026-12-15.  The finger dots in the player's own recording (tools/finger_dots.py): 28 holds, let go 0.00
# to 0.09 s before the end (median, with or without joining dots lost for a moment), and back-to-back holds with no
# time for one finger: moments where the player must have used the other hand fall from 12 to 6.  Hand-cam reads: 519
# of 560 right (0.1: 516).  Tested on a play not used for it (Last Samurai, 44 notes): 44 right, 0.1 has 18.
HOLD_FREE = float(os.environ.get("SIM_HOLD_FREE", 0.05))
TRACE_EARLY = float(os.environ.get("SIM_TRACE_EARLY", 0.0))  # seconds by which a slide is traced ahead of its star
# Cost gap under which the hand for a hold is chosen by what arrives during the hold (0 = never look).
# Off.  It was on (0.8) for holds in the middle of the screen from round 5, as a reasoned rule nobody had seen
# played.  Blind reads of two charts with seventeen centre holds (魔ジョ狩リ, TECHNOPOLIS 2085) have the by-gut
# choice right on all seventeen and the look-ahead wrong on the two where they differ: the players take the hold
# with the hand that is free and cross the other arm over it for what follows.  SIM_HOLD_LOOK=0.8 brings it back.
HOLD_LOOK = float(os.environ.get("SIM_HOLD_LOOK", 0.0))
HOLD_LOOK_S = float(os.environ.get("SIM_HOLD_LOOK_S", 2.0))
HOLD_LOOK_ALL = bool(int(os.environ.get("SIM_HOLD_LOOK_ALL", 0)))
STAR_KEEP = float(os.environ.get("SIM_STAR_KEEP", 0.0))
STAR_AWAY = float(os.environ.get("SIM_STAR_AWAY", 0.0))
STAR_SLACK = float(os.environ.get("SIM_STAR_SLACK", 0.0))    # return efforts up to this are free
# A hand that has tapped a star and could not be back on it when the slide starts is a little less willing to
# take another note first (a flat tiebreak, at most this much).  It was found on six blind video reads (4 of 342
# moments from wrong to right, none the other way) and kept off, as too little to rebuild every reference for.
# The ninth read, a chart nobody had looked at when the value was set (クロノイデア), settled it: 38 of 42
# moments with it against 34 without, and over all nine reads 516 of 560 against 508, on four videos of three
# charts, worse on none; any value from 0.05 to 0.5 beats none at all (512 to 517).  On since round 7, with
# every reference range rebuilt (the old ones are in data/refs_starlin0/).  SIM_STAR_LIN=0 switches it off.
STAR_LIN = float(os.environ.get("SIM_STAR_LIN", 0.15))
# Off.  On an arcade cabinet a touch note right beside a held one is taken by a spare finger of the holding hand:
# the player filmed on TECHNOPOLIS 2085 did that on all 13 such touches (B4 or B5 beside a hold on E5).  AstroDX
# is played with one finger of each hand, so charts are made and judged without it; SIM_SPARE=0.4 (the reach, in
# screen radii) switches it on for reading arcade videos.
SPARE = float(os.environ.get("SIM_SPARE", 0.0))
# The same slide written twice on one star (charters do it to draw the slide in the "each" colour) is one gesture.
DEDUP = bool(int(os.environ.get("SIM_DEDUP", 1)))
_lim = {}


def pos_of(p):
    if isinstance(p, int):
        a = (p - 0.5) * math.pi / 4
        return (math.sin(a), math.cos(a))
    if p[0] == "C":
        return (0.0, 0.0)
    i = int(p[1])
    if p[0] in "AB":
        a, r = (i - 0.5) * math.pi / 4, (0.80 if p[0] == "A" else 0.43)
    else:
        a, r = (i - 1) * math.pi / 4, (0.80 if p[0] == "D" else 0.60)
    return (r * math.sin(a), r * math.cos(a))


BTN = {i: pos_of(i) for i in range(1, 9)}


def slide_route(start, segs):
    """Buttons / centre a slide passes, as (fraction_of_path, (x, y)) checkpoints, plus path length."""
    pts = [BTN[start]]
    cur = start
    for shape, end in segs:
        if shape in ("CW", "CCW"):
            step = 1 if shape == "CW" else -1
            k = cur
            while True:
                k = (k - 1 + step) % 8 + 1
                pts.append(BTN[k])
                if k == end:
                    break
        elif shape == "v":
            pts += [(0.0, 0.0), BTN[end]]
        elif shape[0] == "V":
            pts += [BTN[int(shape[1])], BTN[end]]
        elif shape in ("p", "q", "pp", "qq"):
            d = 1 if shape[0] == "q" else -1
            r = 0.56 if len(shape) == 2 else 0.38
            a0, a1 = (cur - 0.5) * math.pi / 4, (end - 0.5) * math.pi / 4
            al = math.acos(r)
            b0, b1 = a0 + d * al, a1 - d * al
            sweep = ((b1 - b0) * d) % (2 * math.pi)
            if sweep < 1e-6:
                sweep += 2 * math.pi
            n = max(2, int(sweep / 0.5))
            pts += [(r * math.sin(b0 + d * sweep * k / n), r * math.cos(b0 + d * sweep * k / n)) for k in range(n + 1)]
            pts.append(BTN[end])
        elif shape in ("s", "z"):
            (x0, y0), (x1, y1) = BTN[cur], BTN[end]
            nx, ny = -(y1 - y0), x1 - x0
            ln = math.hypot(nx, ny) or 1.0
            k = (1 if shape == "s" else -1) * 0.36 / ln
            pts += [(nx * k, ny * k), (-nx * k, -ny * k), BTN[end]]
        else:                       # straight, fan
            pts.append(BTN[end])
        cur = end
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    total = sum(seg) or 1e-6
    acc, out = 0.0, [(0.0, pts[0])]
    for s, p in zip(seg, pts[1:]):
        acc += s
        out.append((acc / total, p))
    return out, total


def tasks_of(notes):
    """Notes -> list of tasks sorted by time.
    task = dict(t, pos, end_t, end_pos, kind, i)  kind: tap | hold | slide | touch"""
    out = []
    for i, n in enumerate(notes):
        t = n["sec"]
        spb = 60.0 / n.get("bpm", 120.0)
        p = pos_of(n["p"])
        k = n["k"]
        if k == "tap":
            out.append({"t": t, "pos": p, "end_t": t, "end_pos": p, "kind": "tap", "i": i, "b": n["p"]})
        elif k == "touch":
            out.append({"t": t, "pos": p, "end_t": t, "end_pos": p, "kind": "touch", "i": i, "b": n["p"]})
        elif k in ("hold", "thold"):
            d = n.get("dur", 0.0) * spb
            # the game judges holds of 0.3 s or less like taps and does not check the last 0.2 s of longer ones;
            # HOLD_FREE is how much of that players actually use to leave early
            long = d > 0.3
            out.append({"t": t, "pos": p, "end_t": t + (max(d - HOLD_FREE, 0.1) if long else 0.0), "end_pos": p,
                        "kind": "hold" if long else "tap", "i": i, "b": n["p"]})
        elif k == "slide":
            if not n.get("nohead"):
                first = min((s["delay"] * spb + min(0.08, 0.25 * s["dur"] * spb)) for s in n["slides"]) - TRACE_EARLY
                out.append({"t": t, "pos": p, "end_t": t, "end_pos": p, "kind": "tap", "i": i, "b": n["p"],
                            "star": t + first})
            seen_s = set()
            for si, s in enumerate(n["slides"]):
                sig = (tuple(map(tuple, s["segs"])), round(float(s["delay"]), 4), round(float(s["dur"]), 4))
                if DEDUP and sig in seen_s:
                    continue
                seen_s.add(sig)
                st = t + s["delay"] * spb
                du = s["dur"] * spb
                route, length = slide_route(n["p"], s["segs"])
                # the star may be caught a little late and finished a little early; TRACE_EARLY moves the whole
                # sweep ahead of the star (players trace before it has moved far)
                out.append({"t": st + min(0.08, 0.25 * du) - TRACE_EARLY, "pos": p, "end_t": st + du * 0.85 - TRACE_EARLY, "end_pos": route[-1][1],
                            "kind": "slide", "i": i, "b": n["p"], "len": length, "route": route, "t0": st, "t1": st + du, "si": si})
    out.sort(key=lambda x: x["t"])
    return out


def limit_time(d):
    """Shortest time (s) a hand needs to act again after travelling distance d (ring radii)."""
    if not _lim:
        if os.path.exists(corpus.find("human_limit.json")):
            _lim.update(json.load(open(corpus.find("human_limit.json"))))
        else:
            _lim.update({"a": 0.035, "b": 0.058})
    return _lim["a"] + _lim["b"] * d


def simulate(notes, beam=None, start=None, force=None, fork=None):
    """Play the chart with two hands. Returns dict(moves, conflicts, overloads, ...).
    beam = how many hand assignments are kept alive: 1 plays by gut (each note to the hand that is
    cheapest right now), larger values plan ahead.
    force = {(note index, task kind): hand} makes those tasks go to that hand if it is free ("what if the
    player takes this one with the other hand?").  Every move carries "margin": how much dearer the best
    assignment with the other hand(s) would have been (by gut only; large = no real choice).
    fork = (gap, seconds): at every choice closer than gap, also play on for that long as if the other
    hand had been used; the result's "forks" say how hard that alternative gets."""
    beam = BEAM if beam is None else beam
    tasks = tasks_of(notes)
    groups = []
    for tk in tasks:
        if groups and abs(tk["t"] - groups[-1][0]["t"]) < 0.004:
            groups[-1].append(tk)
        else:
            groups.append([tk])
    # simultaneous touches that fit under one hand are one task; never ask for more than 4 separate things
    extra = []
    for gi, grp in enumerate(groups):
        if len(grp) < 3:
            continue
        tch = [x for x in grp if x["kind"] == "touch"]
        rest = [x for x in grp if x["kind"] != "touch"]
        cl = []
        for x in tch:
            for c in cl:
                if all(math.dist(x["pos"], y["pos"]) <= TOUCH_MERGE for y in c):
                    c.append(x)
                    break
            else:
                cl.append([x])
        merged = []
        for c in cl:
            m = dict(c[0])
            m["pos"] = m["end_pos"] = (sum(y["pos"][0] for y in c) / len(c), sum(y["pos"][1] for y in c) / len(c))
            merged.append(m)
        grp = rest + merged
        if len(grp) > 2:
            extra += grp[2:]
            grp = grp[:2]
        groups[gi] = grp
    # hand = (x, y, free_at, holding)   holding: 0 free-moving, 1 parked on a hold, 2 sliding
    start = start or ((-0.9, 0.0, -9.0, 0), (0.9, 0.0, -9.0, 0))
    beams = [(0.0, start, None)]          # (cost, hands, trail)
    a, b = limit_time(0.0), limit_time(1.0) - limit_time(0.0)

    hm = hand_model()
    zone, pair, rbias = hm["zone"], hm["pair"], hm["right_bias"]

    def act(hand, tk, t, hi, other=None):
        """Cost and new hand after doing task tk at time t, or None if this hand cannot."""
        x, y, free, holding = hand[:4]
        star = hand[4] if len(hand) > 4 else None             # (note, time its slide starts, x, y)
        if star and star[1] < t - 1e-6:
            star = None                                       # that slide has started without this hand
        if t < free - 1e-6:                                   # still busy: one finger, one job
            if SPARE and holding == 1 and tk["kind"] == "touch" and math.hypot(tk["pos"][0] - x, tk["pos"][1] - y) <= SPARE:
                return 0.02, hand, (0.0, 1.0, 0.0, 0, (x, y))   # (off by default) a spare finger of the holding hand
            return None
        if REST_AFTER and t - free > REST_AFTER:              # an idle hand drifts back to where it waits
            w = min(1.0, (t - free - REST_AFTER) / REST_AFTER)
            x, y = x + w * (REST_POS[hi][0] - x), y + w * (REST_POS[hi][1] - y)
        d = math.hypot(tk["pos"][0] - x, tk["pos"][1] - y)
        avail = max(t - free, 1e-3)
        eff = (a + b * d) / avail
        extra_c = 0.0
        keep = star
        if tk["kind"] == "slide":
            if star and star[0] == tk["i"]:
                keep = None                                   # this hand's own slide: gesture complete
            else:
                o = other[4] if other is not None and len(other) > 4 else None
                if o and o[0] == tk["i"] and o[1] >= t - 1e-6:
                    extra_c += STAR_KEEP                      # taking over the other hand's slide
        if star and keep is not None and STAR_LIN:
            back = math.hypot(tk["end_pos"][0] - star[2], tk["end_pos"][1] - star[3])
            left = star[1] - tk["end_t"]
            e2 = (a + b * back) / left if left > 1e-3 else 3.0
            extra_c += STAR_LIN * min(1.0, max(0.0, e2 - STAR_SLACK))
        if star and keep is not None and STAR_AWAY:
            # doing something else first: can this hand be back on its star when the slide starts?
            back = math.hypot(tk["end_pos"][0] - star[2], tk["end_pos"][1] - star[3])
            left = star[1] - tk["end_t"]
            e2 = (a + b * back) / left if left > 1e-3 else 3.0
            extra_c += STAR_AWAY * max(0.0, min(e2, 3.0) - STAR_SLACK) ** 2
        if "star" in tk:
            keep = (tk["i"], tk["star"], tk["pos"][0], tk["pos"][1])
        newh = (tk["end_pos"][0], tk["end_pos"][1], tk["end_t"], 1 if tk["kind"] == "hold" else 2 if tk["kind"] == "slide" else 0, keep)
        return eff * eff + extra_c + ZONE_W * zone[hi][sector(tk["pos"])] - (rbias if hi else 0.0), newh, (d, avail, eff, 0, (x, y))

    def options(hands, grp, t):
        """Every way the two hands can take the notes of one moment: [(cost, hands after, record)]."""
        n = len(grp)
        opts = []
        if n == 1:
            for h in (0, 1):
                r = act(hands[h], grp[0], t, h, hands[1 - h])
                if r:
                    nh = (r[1], hands[1]) if h == 0 else (hands[0], r[1])
                    opts.append((r[0], nh, [(grp[0], h, r[2])]))
        else:
            # split the group into a left set and a right set; a set must fit under one hand
            best_sets = []
            for mask in range(1 << n):
                sets = ([grp[i] for i in range(n) if not mask >> i & 1], [grp[i] for i in range(n) if mask >> i & 1])
                ok = True
                for st in sets:
                    if len(st) > 1 and (any(x["kind"] == "slide" for x in st) or
                                        max(math.dist(p["pos"], q["pos"]) for p in st for q in st) > ONE_HAND):
                        ok = False
                if ok:
                    best_sets.append(sets)
            for sets in best_sets:
                c, nh, rec, good = 0.0, list(hands), [], True
                for h in (0, 1):
                    for j, tk in enumerate(sets[h]):
                        r = act(nh[h], tk, t, h, hands[1 - h]) if j == 0 else None
                        if not r:
                            good = False
                            break
                        c += r[0]
                        if j == 0:
                            nh[h] = r[1]
                        else:                                  # second note under the same hand keeps the longer duty
                            hx = nh[h]
                            nh[h] = (hx[0], hx[1], max(hx[2], tk["end_t"]), max(hx[3], 1 if tk["kind"] == "hold" else 0)) + tuple(hx[4:])
                        rec.append((tk, h, r[2]))
                    if not good:
                        break
                if good:
                    opts.append((c, tuple(nh), rec))
        if not opts:
            # nothing works: a third hand would be needed. Take the least-bad hand and record it.
            h = 0 if hands[0][2] <= hands[1][2] else 1
            tk = grp[0]
            newh = (tk["end_pos"][0], tk["end_pos"][1], max(tk["end_t"], hands[h][2]), hands[h][3]) + tuple(hands[h][4:])
            nh = (newh, hands[1]) if h == 0 else (hands[0], newh)
            opts.append((60.0, nh, [(x, h, (0.0, 0.0, 9.0, 2)) for x in grp]))
        return opts

    def settled(c, nh):
        crossed = nh[0][0] > nh[1][0] + 0.35                               # left hand on the right of the right hand
        cfg = PAIR_W * pair[sector(nh[0])][sector(nh[1])] if PAIR_W else 0.0
        return crossed, cfg

    forks = []
    for gi, grp in enumerate(groups):
        t = grp[0]["t"]
        nxt = []
        for cost, hands, trail in beams:
            opts = options(hands, grp, t)
            if force:
                want = [o for o in opts if all(force.get((tk["i"], tk["kind"]), h) == h for tk, h, _ in o[2])]
                opts = want or opts
            for c, nh, rec in opts:
                crossed, cfg = settled(c, nh)
                nxt.append((cost + c + cfg + (0.25 if crossed else 0.0), nh, [trail, rec, crossed, 9.0]))
        nxt.sort(key=lambda z: z[0])
        if beam == 1 and len(nxt) > 1:
            nxt[0][2][3] = nxt[1][0] - nxt[0][0]
            if HOLD_LOOK:
                # (Off by default, see HOLD_LOOK.)  A hold in the middle of the screen belongs to neither side
                # and commits a hand for its whole length: when either hand could take it (cost gap under
                # HOLD_LOOK), give it to the hand that makes the notes during it cheaper, playing on by gut both
                # ways until the hold ends (HOLD_LOOK_S at most).  On the ring the players filmed take a hold
                # with the hand of that side whatever follows (looking ahead there drops the fit on holds from
                # 82 of 82 to 67; HOLD_LOOK_ALL=1 shows it), and in the middle the one filmed case says the same.
                h0 = {id(tk): h for tk, h, _ in nxt[0][2][1] if tk["kind"] == "hold" and tk["end_t"] - t >= 0.3
                      and (HOLD_LOOK_ALL or abs(tk["pos"][0]) < 0.05)}
                alt = None
                if h0:
                    for z in nxt[1:]:
                        if z[0] - nxt[0][0] >= HOLD_LOOK:
                            break
                        if any(id(tk) in h0 and h0[id(tk)] != h for tk, h, _ in z[2][1]):
                            alt = z
                            break
                if alt is not None:
                    until = min(max(tk["end_t"] for tk, h, _ in nxt[0][2][1] if id(tk) in h0), t + HOLD_LOOK_S)

                    def ahead(h2):
                        tot = 0.0
                        for g2 in groups[gi + 1:]:
                            t2 = g2[0]["t"]
                            if t2 > until:
                                break
                            best = None
                            for c, nh, rec in options(h2, g2, t2):
                                crossed, cfg = settled(c, nh)
                                v = c + cfg + (0.25 if crossed else 0.0)
                                if best is None or v < best[0]:
                                    best = (v, nh)
                            tot += best[0]
                            h2 = best[1]
                        return tot
                    va, vb = nxt[0][0] + ahead(nxt[0][1]), alt[0] + ahead(alt[1])
                    if vb < va - 1e-9:
                        first = nxt[0]
                        nxt = [alt, first] + [z for z in nxt[1:] if z is not alt]
                    nxt[0][2][3] = abs(va - vb)
            if fork and nxt[0][2][3] < fork[0] and not any(x[2][3] for x in nxt[1][2][1]):
                # a close call: play on for a moment as if the player had used the other hand here
                h2, worst, stuck, far = nxt[1][1], max(x[2][2] for x in nxt[1][2][1]), False, 0.0
                for g2 in groups[gi + 1:]:
                    t2 = g2[0]["t"]
                    if t2 > t + fork[1]:
                        break
                    best = None
                    for c, nh, rec in options(h2, g2, t2):
                        crossed, cfg = settled(c, nh)
                        v = c + cfg + (0.25 if crossed else 0.0)
                        if best is None or v < best[0]:
                            best = (v, nh, rec)
                    h2 = best[1]
                    for tk, h, r in best[2]:
                        stuck = stuck or bool(r[3])
                        worst = max(worst, r[2])
                forks.append({"t": t, "tasks": [(tk["i"], tk["kind"], h) for tk, h, _ in nxt[0][2][1]], "gap": nxt[0][2][3],
                              "alt_worst": worst, "alt_stuck": stuck})
        seen, beams = set(), []
        for z in nxt:
            hs = z[1]
            key = (round(hs[0][0], 1), round(hs[0][1], 1), round(hs[0][2], 2), round(hs[1][0], 1), round(hs[1][1], 1), round(hs[1][2], 2))
            if key in seen:
                continue
            seen.add(key)
            beams.append(z)
            if len(beams) >= beam:
                break
    # unwind the best trail
    moves, trail, crosses = [], beams[0][2], 0
    while trail is not None:
        trail, rec, crossed, margin = trail
        crosses += crossed
        for tk, h, (d, avail, eff, flag, *frm) in rec:
            mv = {"t": tk["t"], "hand": h, "d": d, "avail": avail, "effort": eff, "flag": flag, "kind": tk["kind"], "i": tk["i"],
                  "margin": margin}
            if frm:
                mv["frm"] = frm[0]
            if "si" in tk:
                mv["si"] = tk["si"]                           # which of the note's slides this trace is
            moves.append(mv)
    for tk in extra:
        moves.append({"t": tk["t"], "hand": 0, "d": 0.0, "avail": 0.0, "effort": 9.0, "flag": 2, "kind": tk["kind"], "i": tk["i"]})
    moves.sort(key=lambda m: -m["t"])
    moves.reverse()
    return {"moves": moves, "groups": len(groups), "crosses": crosses, "tasks": tasks,
            "cost": beams[0][0], "hands": beams[0][1], "forks": forks}


def metrics(notes, sim=None):
    """Summary numbers for one chart."""
    sim = sim or simulate(notes)
    mv = sim["moves"]
    free = [m for m in mv if m["flag"] == 0]
    eff = np.array([m["effort"] for m in free]) if free else np.zeros(1)
    dur = max(1e-6, mv[-1]["t"] - mv[0]["t"]) if mv else 1.0
    # distance travelled per second, per hand, in the busiest 2 seconds
    out = {
        "effort_p50": float(np.percentile(eff, 50)), "effort_p90": float(np.percentile(eff, 90)),
        "effort_p99": float(np.percentile(eff, 99)), "effort_max": float(eff.max()),
        "over_limit": int((eff > 1.0).sum()), "over_limit_rate": float((eff > 1.0).mean()),
        "third_hand": sum(1 for m in mv if m["flag"] == 2), "cross_rate": sim["crosses"] / max(1, sim["groups"]),
        "travel_per_s": float(sum(m["d"] for m in free) / dur),
        "big_jumps_per_min": 60.0 * sum(1 for m in free if m["d"] > 1.8 and m["avail"] < 0.25) / dur,
    }
    t = np.array([m["t"] for m in free])
    d = np.array([m["d"] for m in free])
    if len(t) > 4:
        cs = np.concatenate([[0], np.cumsum(d)])
        j = np.searchsorted(t, t + 2.0)
        out["peak_travel_per_s"] = float((cs[j] - cs[np.arange(len(t))]).max() / 2.0)
    else:
        out["peak_travel_per_s"] = 0.0
    # where the hands go
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    far = own = 0
    for m in free:
        x = tk.get((m["i"], m["kind"]))
        if x is None:
            continue
        s = sector(x["pos"])
        far += s in ((1, 2) if m["hand"] == 0 else (5, 6))        # the two far-side middle buttons
        own += s in ((4, 5, 6, 7) if m["hand"] == 0 else (0, 1, 2, 3))
    out["far_side_rate"] = far / max(1, len(free))
    out["own_side_rate"] = own / max(1, len(free))
    out["right_hand_share"] = sum(1 for m in free if m["hand"] == 1) / max(1, len(free))
    by = {}
    for n in notes:
        if not n.get("nohead"):
            by.setdefault(n["t"], []).append(n["p"])
    pairs = [g for g in by.values() if len(g) == 2 and all(isinstance(p, int) for p in g)]
    out["chords_same_side"] = sum(1 for a_, b_ in pairs if (a_ <= 4) == (b_ <= 4)) / max(1, len(pairs))
    out["chords_deep_side"] = sum(1 for g in pairs if set(g) in ({2, 3}, {6, 7})) / max(1, len(pairs))
    out["more_than_two_per_1000"] = 1000.0 * sum(1 for g in by.values() if len(g) > 2) / max(1, len(by))
    # speed at which the chart would reach the human limit (99.5th percentile move decides)
    out["max_speed_x"] = float(1.0 / max(1e-6, np.percentile(eff, 99.5)))
    return out


def calibrate(samples):
    """Fit the human limit line  t_min = a + b * d  under the fastest official movements.
    samples: array of (d, avail) from official charts, all levels 13+."""
    d, t = samples[:, 0], samples[:, 1]
    edges = np.array([0.0, 0.05, 0.5, 0.9, 1.2, 1.6, 2.01])
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() > 500:
            xs.append(float(d[m].mean()))
            ys.append(float(np.percentile(t[m], 2.0)))       # 1 in 50 official moves is this quick or quicker
    A = np.stack([np.ones(len(xs)), xs], 1)
    (a, b), *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
    b = max(float(b), 0.0)
    json.dump({"a": float(a), "b": b, "points": list(zip(xs, ys))}, open(LIMIT, "w"))
    _lim.clear()
    return float(a), b, list(zip(xs, ys))

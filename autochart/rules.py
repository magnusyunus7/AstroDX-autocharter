"""Legality checker for maimai charts ("muri" = impossible/unfair patterns).

Rules follow the fan-charting consensus (Minepig's "Maimai muri" series and the
MajdataEdit MuriCheck / SyntaxCheck), with the numbers those sources give:

  three_hands   more than two hands needed at one instant (AstroDX: one finger per hand, so
                three touches at once count too unless they are next to each other)
  stack         two notes on one button < 33 ms apart, a tap on a held button,
                two touches on one sensor at once
  tail          a tap/hold head on a button a slide star is entering
                (0..150 ms after entry = hard, -50..0 and 150..200 ms = soft)
  outer         a note on a slide's own start button < 125 ms after its star
  hold_end      a hold sitting on a slide's end button while the slide runs
                (the slide gets completed early by the holding hand)
  touch_path    a touch note lying on the path of a slow slide as the star passes
  deep_pair     a two-note chord on 2+3 or 6+7: the far hand has to reach right across
                (0.9% of chords in well-liked DX charts)
  shape         a slide shape the game does not accept
  fast_slide    a slide faster than the fastest official ones
  wait          a slide that does not wait the conventional one beat

`check(notes)` returns a list of issues; `summary(notes)` returns counts per rule.
Severity: 2 = never write, 1 = unfair, 0 = questionable.
"""
import math
from collections import defaultdict

from .player import BTN, pos_of, slide_route

F = 1.0 / 60.0
AREA = 0.30                 # radius of a button's sensor area, ring radii
FAST_SLIDE = 28.0
OUTER = 0.125               # sources say 150-200 ms, but official charts use 125 ms and up freely           # ring radii per second; set from official charts (tools/research_play.py)
SEV = {"three_hands": 2, "three_hands_touch": 2, "deep_pair": 0, "stack": 2, "tail": 1, "tail_soft": 0, "outer": 1, "hold_end": 1,
       "touch_path": 0, "shape": 2, "fast_slide": 1, "wait": 0}


def ring_dist(a, b):
    d = abs(a - b) % 8
    return min(d, 8 - d)


def shape_ok(start, segs):
    cur = start
    for shape, end in segs:
        d = ring_dist(cur, end)
        if shape == "L" and d < 2:
            return False
        if shape == "v" and d in (0, 4):
            return False
        if shape in ("s", "z", "w") and d != 4:
            return False
        if shape[0] == "V":
            mid = int(shape[1])
            if ring_dist(cur, mid) != 2 or ring_dist(mid, end) < 2:
                return False
        cur = end
    return True


def entries(start, segs, t0, t1):
    """When the star enters the sensor area of each button on its way: {button: time}.
    The start button is not included."""
    route, length = slide_route(start, segs)
    out = {}
    left = False
    steps = 60
    j = 0
    for s in range(steps + 1):
        f = s / steps
        while j + 1 < len(route) - 1 and route[j + 1][0] < f:
            j += 1
        (f0, p0), (f1, p1) = route[j], route[min(j + 1, len(route) - 1)]
        u = 0.0 if f1 <= f0 else (f - f0) / (f1 - f0)
        x, y = p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u
        for b, (bx, by) in BTN.items():
            near = math.hypot(x - bx, y - by) < AREA
            if b == start and not left:
                if not near:
                    left = True
                continue
            if near and b not in out:
                out[b] = t0 + f * (t1 - t0)
    return out, route, length


def check(notes):
    issues = []

    seen = set()

    def add(rule, t, i, j=None):
        if (rule, i, j) not in seen:
            seen.add((rule, i, j))
            issues.append({"rule": rule, "sev": SEV[rule], "t": float(t), "i": i, "j": j})

    heads = []                      # (time, button/sensor, note index, kind)
    holds = []                      # (t0, t1, pos, index)
    slides = []                     # dict per slide track
    for i, n in enumerate(notes):
        spb = 60.0 / n.get("bpm", 120.0)
        t = n["sec"]
        if n["k"] in ("hold", "thold"):
            d = n.get("dur", 0) * spb
            if d > 0.001:
                holds.append((t, t + d, n["p"], i))
        if n["k"] == "slide":
            for s in n["slides"]:
                st, du = t + s["delay"] * spb, s["dur"] * spb
                if not shape_ok(n["p"], s["segs"]):
                    add("shape", t, i)
                ent, route, length = entries(n["p"], s["segs"], st, st + du)
                wifi = any(sh == "w" for sh, _ in s["segs"])
                slides.append({"i": i, "head": t, "t0": st, "t1": st + du, "start": n["p"], "end": s["segs"][-1][1],
                               "ent": ent, "route": route, "len": length, "wifi": wifi})
                if du > 0 and length / du > FAST_SLIDE:
                    add("fast_slide", t, i)
                if abs(s["delay"] - 1) > 1e-6:
                    add("wait", t, i)
            if n.get("nohead"):
                continue
        heads.append((t, n["p"], i, n["k"]))
    heads.sort(key=lambda x: x[0])
    by_btn = defaultdict(list)
    for h in heads:
        by_btn[h[1]].append(h)

    # stacking
    for p, hs in by_btn.items():
        for a, b in zip(hs, hs[1:]):
            if b[0] - a[0] < 2 * F - 1e-6:
                add("stack", b[0], b[2], a[2])
    for t0, t1, p, i in holds:
        for h in by_btn.get(p, ()):
            if t0 + 1e-6 < h[0] < t1 - 1e-6 and h[2] != i:
                add("stack", h[0], h[2], i)

    # slide interactions
    for s in slides:
        for b, te in s["ent"].items():
            hi = max(te + 0.2, s["t1"] if b == s["end"] else 0)
            for h in by_btn.get(b, ()):
                if h[2] == s["i"] or h[0] < te - 0.05 - 1e-6 or h[0] > hi + 1e-6:
                    continue
                ex = notes[h[2]].get("ex")
                at_end = b == s["end"] and abs(h[0] - s["t1"]) < 1e-4
                hard = te - 1e-6 <= h[0] <= max(te + 0.15, s["t1"] if b == s["end"] else 0) + 1e-6
                # a star that leaves from where this slide ends, exactly as it ends, is the normal way to chain slides
                if at_end and notes[h[2]]["k"] == "slide":
                    continue
                add("tail" if (hard and not ex) or at_end else "tail_soft", h[0], h[2], s["i"])
        for h in by_btn.get(s["start"], ()):
            if h[2] != s["i"] and s["head"] + 1e-6 < h[0] < s["head"] + OUTER - 1e-6:
                add("outer" if not notes[h[2]].get("ex") else "tail_soft", h[0], h[2], s["i"])
        for t0, t1, p, i in holds:
            if p == s["end"] and i != s["i"] and t0 < s["t1"] - 0.1 and t1 > s["t0"] + 0.05 and t1 > s["t1"] - 0.05:
                add("hold_end", s["t0"], s["i"], i)
        if s["t1"] - s["t0"] > 0.3:                     # slow slides only: fast ones sweep a touch naturally
            for h in heads:
                if h[3] not in ("touch", "thold") or h[0] < s["t0"] or h[0] > s["t1"]:
                    continue
                f = (h[0] - s["t0"]) / (s["t1"] - s["t0"])
                x, y = pos_of(h[1])
                for (f0, p0), (f1, p1) in zip(s["route"], s["route"][1:]):
                    if f0 - 0.15 <= f <= f1 + 0.15:
                        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                        u = max(0.0, min(1.0, ((x - p0[0]) * dx + (y - p0[1]) * dy) / (dx * dx + dy * dy + 1e-9)))
                        if math.hypot(x - p0[0] - u * dx, y - p0[1] - u * dy) < 0.2:
                            add("touch_path", h[0], h[2], s["i"])
                            break

    # hands needed at each instant
    busy = [(t0, t1 + F, 1, i, p) for t0, t1, p, i in holds] + \
           [(s["t0"], s["t1"], 2 if s["wifi"] else 1, s["i"], s["start"]) for s in slides]
    busy.sort(key=lambda x: x[0])
    k, n = 0, len(heads)
    lo = 0
    while k < n:
        j = k
        while j < n and heads[j][0] - heads[k][0] < F - 1e-6:
            j += 1
        grp, t = heads[k:j], heads[k][0]
        btns = [h for h in grp if isinstance(h[1], int)]
        tch = [h for h in grp if h[3] == "touch"]          # touch notes close together are one press
        need = len(btns) + sum(1 for h in grp if h[3] == "thold")
        if len(grp) == 2 and len(btns) == 2 and {btns[0][1], btns[1][1]} in ({2, 3}, {6, 7}):
            add("deep_pair", t, grp[0][2])
        if tch:                                        # touches close together are one hand
            pts = [pos_of(h[1]) for h in tch]
            cl = []
            for p in pts:
                for c in cl:
                    if all(math.dist(p, q) <= 0.35 for q in c):
                        c.append(p)
                        break
                else:
                    cl.append([p])
            need += len(cl)
        mine = {h[2] for h in grp}
        while lo < len(busy) and busy[lo][1] < t - 5:
            lo += 1
        for b in busy[lo:]:
            if b[0] > t + 1e-6:
                break
            # a slide leaving its own button, or a hold ending where a slide starts, uses the hand already counted
            if b[0] < t - 1e-6 and b[1] > t + 1e-6 and b[3] not in mine:
                need += b[2]
            elif abs(b[0] - t) <= 1e-6 and b[3] not in mine and not any(h[1] == b[4] for h in grp):
                need += b[2]
        if need > 2:
            add("three_hands_touch" if tch else "three_hands", t, grp[0][2])
        k = j
    issues.sort(key=lambda x: x["t"])
    return issues


def summary(notes, issues=None):
    issues = check(notes) if issues is None else issues
    out = {r: 0 for r in SEV}
    for x in issues:
        out[x["rule"]] += 1
    out["never"] = sum(1 for x in issues if x["sev"] == 2)
    out["unfair"] = sum(1 for x in issues if x["sev"] == 1)
    out["notes"] = len(notes)
    return out

"""Make a chart fuller without making it awkward, and judge its slide chains as figures.

What the player said about a chart they liked (2026-12-15): umiyuri is fine but not "the most basic form ... just that
repeated"; a crowded part that does not cover the eyes is great at a high 13+; a tap on the star that comes before its
slide starts is a wrong cue; a wide star-tap-slide hop is annoying when it follows a tiring stretch.  Measured on
well-liked official DX charts: 13+ has more separate moments than 13 (4.2 a second against 3.7) and busier peaks (7.6
notes a second against 6.7), not more chords, and its calm stretches are as calm.

  figures()     what is played from each star to the next, seen from the star
  same()        longest run of one figure, and the share of chained stars that repeat the one before (official: 24%)
  early_cues()  double stars whose two buttons are both tapped again before the slides start (official: 1 in 20)
  hops()        both hands sent two buttons or more within an 8th, and how busy the five seconds before were
  fill()        adds notes to the bars that are thin for how full the music is, one at a time
"""
from collections import defaultdict

import numpy as np

from . import clear, ease, feel, flow, player

KEY = flow.key


def figures(notes):
    """[(beat, beats to the next star, shape, width, what is played meanwhile)] for every star moment."""
    n = sorted(notes, key=KEY)
    T = [float(x["t"]) for x in n]
    stars = [i for i, x in enumerate(n) if x["k"] == "slide" and isinstance(x["p"], int)]
    out = []
    for j, i in enumerate(stars):
        t = T[i]
        if j and abs(T[stars[j - 1]] - t) < 1e-3:
            continue
        nx = next((T[k] for k in stars[j + 1:] if T[k] > t + 1e-3), t + 9.0)
        e, z = min(nx, t + 2.0), n[i]["slides"][0]
        end = z["segs"][-1][1]
        w = ((end - n[i]["p"]) % 8) if isinstance(end, int) else 0
        side = lambda p: int((p <= 4) == (n[i]["p"] <= 4)) if isinstance(p, int) else 2
        shape = "arc" if z["segs"][0][0] in ("CW", "CCW") else z["segs"][0][0]
        fill_ = tuple(sorted((round(T[k] - t, 2), side(n[k]["p"]), n[k]["k"][:2]) for k in range(max(0, i - 4), min(len(n), i + 24)) if t - 1e-3 <= T[k] < e - 1e-3 and k != i))
        out.append((t, nx - t, shape + "x%d" % len(n[i]["slides"]), min(w, 8 - w), fill_))
    return out


def same(notes):
    """(longest run of one figure, share of chained stars repeating the one before, chained stars)."""
    F = figures(notes)
    best, run, rep, tot = 1, 1, 0, 0
    for a, b in zip(F, F[1:]):
        if a[1] <= 2.01:
            s = a[4] == b[4] and a[2] == b[2]
            tot, rep, run = tot + 1, rep + s, run + 1 if s else 1
            best = max(best, run)
        else:
            run = 1
    return best, rep / max(1, tot), tot


def early_cues(notes):
    """Seconds of double stars whose two buttons are both tapped again half a beat or more before the slides start."""
    M, D = defaultdict(list), defaultdict(list)
    for x in notes:
        M[x["p"]].append(float(x["t"]))
        if x["k"] == "slide" and isinstance(x["p"], int):
            D[round(float(x["t"]), 3)].append(x)
    return [g[0]["sec"] for t, g in sorted(D.items()) if len(g) == 2 and all(any(t + 0.2 < u < t + float(x["slides"][0]["delay"]) - 0.2 for u in M[x["p"]]) for x in g)]


def wrong_cues(notes):
    """[(index of the star, indices of taps)]: the star's button tapped again before its slide starts.  A tap there tells
    the player that the slide starts now (official: 6% of stars have an early one, 39% one exactly on the start)."""
    out = []
    at = defaultdict(list)
    for i, n in enumerate(notes):
        at[n["p"]].append(i)
    for i, x in enumerate(notes):
        if x["k"] == "slide" and isinstance(x["p"], int):
            t, d = float(x["t"]), min(float(z["delay"]) for z in x["slides"])
            g = [j for j in at[x["p"]] if j != i and t + 0.05 < float(notes[j]["t"]) < t + d - 0.05]
            if g:
                out.append((i, g))
    return out


def recue(notes, keep=(), share=0.04):
    """Moves taps that come too early on a star's button one button aside (or where they fit best)."""
    from . import handlm
    notes = sorted((dict(n) for n in notes), key=KEY)
    done, tried = 0, set()
    while True:
        bad = wrong_cues(notes)
        stars = sum(n["k"] == "slide" for n in notes)
        todo = [g[0] for i, g in bad if notes[g[0]]["k"] == "tap" and not flow._kept(notes[g[0]]["sec"], keep) and (round(notes[g[0]]["sec"], 2), notes[g[0]]["p"]) not in tried]
        if not todo or len(bad) <= share * stars:
            return notes, done
        i = todo[0]
        x = notes[i]
        tried.add((round(x["sec"], 2), x["p"]))
        lo, hi = _window(notes, x["sec"])
        was = notes[lo:hi]
        s0 = player.simulate(was)
        j0, e0 = _judge(was, s0, x["sec"])
        g0, best = len(wrong_cues(was)), None
        for p in range(1, 9):
            if p == x["p"] or any(n is not x and n["p"] == p and (abs(n["sec"] - x["sec"]) < 0.01 or (n["k"] != "tap" and n["sec"] < x["sec"] < flow._end(n) + 0.12)) for n in was):
                continue
            new = sorted([dict(n, p=p) if n is x else n for n in was], key=KEY)
            if len(wrong_cues(new)) >= g0:
                continue
            j1, e1 = _judge(new, player.simulate(new), x["sec"])
            if any(a > b for a, b in zip(j1, j0)) or e1 > max(0.6, e0):
                continue
            c = float(handlm.surprise(new).sum()) + 0.8 * (min((p - x["p"]) % 8, (x["p"] - p) % 8) - 1)
            if best is None or c < best[0]:
                best = (c, new)
        if best is not None:
            notes[lo:hi] = best[1]
            notes.sort(key=KEY)
            done += 1


def hops(notes, sim=None, quick=0.26, far=0.95):
    """[(second, notes a second over the five before)] where both hands go two buttons or more within an 8th."""
    sim = sim or player.simulate(notes)
    H = defaultdict(set)
    for m in sim["moves"]:
        if m["kind"] != "slide" and m["avail"] < quick and m["d"] > far:
            H[round(m["t"], 2)].add(m["hand"])
    S = np.array([n["sec"] for n in notes])
    return [(t, float(np.sum((S >= t - 5.0) & (S < t - 0.01)) / 5.0)) for t, h in sorted(H.items()) if len(h) == 2]


def on_end(notes, gap=0.05):
    """Notes that fall exactly where a slide ends on the other half of the ring: [second]."""
    E = set()
    for n in notes:
        if n["k"] == "slide" and isinstance(n["p"], int):
            for z in n["slides"]:
                q = z["segs"][-1][1]
                if isinstance(q, int) and (q <= 4) != (n["p"] <= 4):
                    E.add(round(n["sec"] + (float(z["delay"]) + float(z["dur"])) * 60.0 / n["bpm"], 3))
    T = [n["sec"] for n in notes]
    return [e for e in sorted(E) if any(abs(t - e) < gap for t in T)]


def twice(notes, sim=None, quick=0.16, most=0):
    """Seconds where one hand has to press twice a 16th apart.  most: that many are fine; only what is over it is
    returned, the quickest first."""
    sim = sim or player.simulate(notes)
    if notes:
        quick = min(quick, 0.3 * 60.0 / notes[0]["bpm"])          # in fast songs plain 8ths come as quickly as that
    L, out = {}, []
    for m in sorted((m for m in sim["moves"] if m["kind"] != "slide"), key=lambda m: m["t"]):
        if 0.01 < m["t"] - L.get(m["hand"], -9.0) < quick:
            out.append((round(m["t"] - L[m["hand"]], 2), m["t"]))
        L[m["hand"]] = m["t"]
    return [t for _, t in (sorted(out)[:max(0, len(out) - most)] if most else out)]


def _jack(ns):
    return max([r[1] for r in feel.repeats(ns)] or [0])


def _runs(ns):
    """(longest chord-single run, longest run of chords an 8th apart)"""
    g, c, best = flow._moments(ns), 0, 0
    run = top = 1
    for a, b in zip(g, g[1:]):
        q = ns[b[0]]["sec"] - ns[a[0]]["sec"] < 0.3
        run = run + 1 if q and (len(a) > 1) != (len(b) > 1) else 1
        c = (c + 1 if q else 1) if len(b) > 1 and len(a) > 1 else 0
        top, best = max(top, run), max(best, c)
    return top, best


def _judge(ns, sim, t):
    """What may not get worse around second t; the last entry is a limit on effort close by."""
    near = [m["effort"] for m in sim["moves"] if abs(m["t"] - t) < 1.2]
    f = clear.faults(ns, sim)
    b = flow.blocks(ns, sim)[0]
    p, c = _runs([n for n in ns if abs(n["sec"] - t) < 2.6])
    return (flow._bad(ns), sum(bool(m["flag"]) for m in sim["moves"]), len(ease.rushed(ns, sim)), len(flow.hits(ns)), len(f), len(flow.far_switches(ns, sim)),
            len(early_cues(ns)), len(hops(ns, sim)), len(twice(ns, sim)), len(on_end(ns)), max(0, b), max(6, p), max(3, c), max(2, _jack([n for n in ns if abs(n["sec"] - t) < 1.6])), sum(e > 0.5 for e in near)), max(near or [0.0])


def _window(notes, t, back=4.5, on=3.5):
    lo = next((i for i, n in enumerate(notes) if n["sec"] > t - back), 0)
    hi = next((i for i, n in enumerate(notes) if n["sec"] > t + on), len(notes))
    return lo, hi


def fill(notes, want, weight, bpm, keep=(), cap=0.6, div=2, say=None):
    """`want`: {bar: (notes, moments)}; `weight(beat)`: how strongly the music plays there (1 = its usual 8th).
    Adds taps on empty 8ths first, then partners for single notes on strong beats, and takes the place that official
    charts would most likely use (handlm.py).  A note is only added where nothing in _judge gets worse."""
    from fractions import Fraction
    from . import handlm
    sp, want = 60.0 / bpm, dict(want)
    notes = sorted((dict(n) for n in notes), key=KEY)
    added = 0
    for bar in sorted(want):
        tried = set()
        while True:
            w = [n for n in notes if bar * 4 - 1e-3 <= float(n["t"]) < bar * 4 + 4 - 1e-3]
            at = defaultdict(list)
            for n in w:
                at[round((float(n["t"]) - bar * 4) * div)].append(n)
            need_m, need_n = want[bar][1] - len(at), want[bar][0] - len(w)
            if need_n <= 0:
                break
            slots = []
            for k in range(4 * div):
                b = bar * 4 + k / div
                if flow._kept(b * sp, keep) or k in tried or weight(b) < 0:          # below 0: the song is silent there
                    continue
                if not at.get(k) and need_m > 0:
                    slots.append((weight(b) + 1.0, k, None))
                elif len(at.get(k, [])) == 1 and need_m <= 0 and isinstance(at[k][0]["p"], int):
                    slots.append((weight(b) + (0.3 if k % div == 0 else 0.0), k, at[k][0]))
            if not slots:
                if need_m > 0 and any(len(v) == 1 for v in at.values()):
                    want[bar] = (want[bar][0], len(at))
                    tried = set()
                    continue
                break
            _, k, mate = max(slots, key=lambda s: s[0])
            tried.add(k)
            t = Fraction(bar * 4) + Fraction(k, div)
            sec = float(t) * sp
            if any(isinstance(n["p"], str) and abs(n["sec"] - sec) < min(0.27, 0.5001 * sp) for n in notes):
                continue                                     # no new tap within an 8th of a touch: that is a rushed switch
            lo, hi = _window(notes, sec)
            was = notes[lo:hi]
            s0 = player.simulate(was)
            j0, e0 = _judge(was, s0, sec)
            b0 = float(handlm.surprise(was).sum())
            best = None
            for p in range(1, 9):
                if mate is not None and (p == mate["p"] or abs(p - mate["p"]) % 8 in (1, 7)):
                    continue
                if any(n["p"] == p and (abs(n["sec"] - sec) < 0.01 or (n["k"] != "tap" and n["sec"] < sec < flow._end(n) + 0.12)) for n in was):
                    continue
                new = sorted(was + [dict(p=p, k="tap", t=t, sec=sec, bpm=bpm)], key=KEY)
                s1 = player.simulate(new)
                j1, e1 = _judge(new, s1, sec)
                if any(a > b for a, b in zip(j1, j0)) or e1 > max(cap, e0):
                    continue
                i = next(q for q, n in enumerate(new) if n["sec"] == sec and n["p"] == p and n["k"] == "tap")
                h = next((m["hand"] for m in s1["moves"] if m["i"] == i), None)
                away = (p <= 4) != (h == 1)
                c = float(handlm.surprise(new).sum()) - b0 + 1.5 * away + 6.0 * max(0.0, e1 - 0.35) + 2.0 * max(0, same(new)[0] - max(2, same(was)[0]))
                # the same button again reads as a jack
                c += 1.2 * any(n["p"] == p and 0.01 < abs(n["sec"] - sec) < sp * 0.75 for n in was)
                if best is None or c < best[0]:
                    best = (c, new)
            if best is not None and best[0] < 9.0:
                notes[lo:hi] = best[1]
                notes.sort(key=KEY)
                added += 1
        if say:
            w = [n for n in notes if bar * 4 - 1e-3 <= float(n["t"]) < bar * 4 + 4 - 1e-3]
            say("bar %d: %d notes, %d moments (wanted %d, %d)" % (bar, len(w), len({round(n["sec"], 3) for n in w}), *want[bar]))
    return notes, added


TOP = 7.2          # notes a second a filled bar may reach (busiest five seconds of official 13+: 7.6)


def fuller(notes, pulse, bpm, more=2, keep=()):
    """Up to `more` extra notes in every bar where the music plays at least as strongly as usual."""
    per = defaultdict(list)
    for n in notes:
        per[int(float(n["t"]) // 4)].append(n)
    if not per:
        return notes, 0
    bars = range(max(per) + 1)
    p = {b: [float(pulse(b * 4 + k / 2.0)) for k in range(8)] for b in bars}
    mean = float(np.mean([x for v in p.values() for x in v])) + 1e-9
    usual = float(np.median([np.mean(v) for v in p.values()]))
    want = {}
    for b, g in per.items():
        if len(g) >= 4 and np.mean(p[b]) >= 0.95 * usual:
            m = len({round(float(n["t"]), 3) for n in g})
            most = int(TOP * 240.0 / bpm)
            if len(g) < most:
                want[b] = (min(most, len(g) + more), min(8, m + 1))
    return fill(notes, want, lambda t: float(pulse(t)) / mean, bpm, keep)


def flicks(notes, spots, bpm, keep=(), cap=0.75):
    """Single 16ths where the music plays one (`spots`: beats, the likeliest first): one tap beside an 8th or between
    two, by the hand that rests.  A chord next to it may give up one tap so that a hand is free.
    Official 13+ charts near 150 BPM: two or three notes at a time, rarely more."""
    from fractions import Fraction
    from . import handlm
    sp = 60.0 / bpm
    notes = sorted((dict(n) for n in notes), key=KEY)
    done = []
    for b in spots:
        t, sec = Fraction(b).limit_denominator(16), float(b) * sp
        near = lambda d: [n for n in notes if abs(float(n["t"]) - float(b) - d) < 1e-3]
        a, c = near(-0.25), near(0.25)
        if near(0.0) or not (a or c) or len(a) > 2 or len(c) > 2 or near(-0.5) and any(abs(x - b + 0.5) < 1e-3 for x in done) or flow._kept(sec, keep):
            continue
        lo, hi = _window(notes, sec)
        was = notes[lo:hi]
        s0 = player.simulate(was)
        j0, e0 = _judge(was, s0, sec)
        b0, best = float(handlm.surprise(was).sum()), None
        off = lambda g: [None] + ([n for n in g if n["k"] == "tap"] if len(g) == 2 else [])
        for x in off(a):
            for y in off(c):
                base = [n for n in was if n is not x and n is not y]
                for p in range(1, 9):
                    if any(n["p"] == p and abs(n["sec"] - sec) < sp * 0.6 for n in base):
                        continue
                    new = sorted(base + [dict(p=p, k="tap", t=t, sec=sec, bpm=bpm)], key=KEY)
                    s1 = player.simulate(new)
                    j1, e1 = _judge(new, s1, sec)
                    i = next(q for q, n in enumerate(new) if n["sec"] == sec and n["p"] == p)
                    h = next((m["hand"] for m in s1["moves"] if m["i"] == i), None)
                    if any(u > v for u, v in zip(j1[:10], j0[:10])) or e1 > max(cap, e0) or (p <= 4) != (h == 1):
                        continue
                    v = float(handlm.surprise(new).sum()) - b0 + 5.0 * max(0.0, e1 - 0.4) + 2.5 * ((x is not None) + (y is not None))
                    if best is None or v < best[0]:
                        best = (v, new)
        if best is not None:
            notes[lo:hi] = best[1]
            notes.sort(key=KEY)
            done.append(float(b))
    return notes, [round(b * sp, 2) for b in done]


ON = __import__("os").environ.get("COMPACT", "1") != "0"
LOAD = {"13": 5.5, "13+": 6.0, "14": 8.0, "14+": 99.0, "15": 99.0}     # per level; above 14 such jumps are the point
BUSY_LOAD = 6.0            # notes a second over five seconds: from here on both hands should not jump together


# One hand twice a 16th apart, times a minute: the median of 60 well-liked official charts a level.  Taking them all out
# cost the test songs 0.2 of a level.
TWICE = {"13": 9.6, "13+": 19.8, "14": 32.6, "14+": 999.0, "15": 999.0}


def settle(notes, keep=(), load=BUSY_LOAD, level=None):
    """After a tiring stretch both hands do not jump two buttons at once, no hand presses twice a 16th apart, and no
    hand is sent quickly and far to the other side: the notes there (or the moment before) move, or one goes."""
    from itertools import product
    from . import handlm
    notes = sorted((dict(n) for n in notes), key=KEY)
    did, tried = defaultdict(int), set()
    most = int(TWICE.get(level, 0.0) * (notes[-1]["sec"] - notes[0]["sec"]) / 60.0) if notes else 0
    while True:
        sim = player.simulate(notes)
        todo = [(t, "jumps after a busy stretch") for t, q in hops(notes, sim) if q >= load] + [(t, "same hand on a 16th") for t in twice(notes, sim, most=most)] + [(notes[i]["sec"], "far hand switches") for i, _ in flow.far_switches(notes, sim)]
        todo = [x for x in todo if not flow._kept(x[0], keep) and (round(x[0], 2), x[1]) not in tried]
        if not todo:
            return notes, dict(did)
        t, what = todo[0]
        tried.add((round(t, 2), what))
        lo, hi = _window(notes, t)
        was = notes[lo:hi]
        s0 = player.simulate(was)
        j0, e0 = _judge(was, s0, t)
        worst = lambda ns, s: sum(q >= load for _, q in hops(ns, s)) + len(twice(ns, s)) + len(flow.far_switches(ns, s))
        g0, b0 = worst(was, s0), float(handlm.surprise(was).sum())
        M = flow._moments(was)
        k = next((i for i, g in enumerate(M) if abs(was[g[0]]["sec"] - t) < 0.02), None)
        if k is None:
            continue
        best = None
        for g in [M[k]] + ([M[k - 1]] if k else []) + ([M[k + 1]] if k + 1 < len(M) else []):
            free = [i for i in g if was[i]["k"] == "tap" and isinstance(was[i]["p"], int) and not flow._kept(was[i]["sec"], keep)]
            if not free:
                continue
            opts = [dict(zip(free, p)) for p in product(range(1, 9), repeat=len(free))] + [{i: None} for i in free]
            for o in opts:
                new = [n if i not in o else dict(n, p=o[i]) for i, n in enumerate(was) if o.get(i, 0) is not None]
                ps = [(n["p"], n["sec"]) for n in new if abs(n["sec"] - was[g[0]]["sec"]) < 0.01]
                if len(set(ps)) < len(ps) or any(a["p"] == b["p"] and a["k"] != "tap" and a["sec"] < b["sec"] < flow._end(a) + 0.12 for a in new for b in new if abs(b["sec"] - was[g[0]]["sec"]) < 0.01):
                    continue
                new.sort(key=KEY)
                s1 = player.simulate(new)
                if worst(new, s1) >= g0:
                    continue
                j1, e1 = _judge(new, s1, t)
                if any(a > b for a, b in zip(j1, j0)) or e1 > max(0.6, e0):
                    continue
                c = float(handlm.surprise(new).sum()) - b0 + 0.8 * sum(q is not None and q != was[i]["p"] for i, q in o.items()) + 7.0 * sum(q is None for q in o.values())
                if best is None or c < best[0]:
                    best = (c, new)
        if best is not None:
            notes[lo:hi] = best[1]
            notes.sort(key=KEY)
            did[what] += 1


def _dense(path, k=32):
    P = np.array([(a[0], a[1]) for a in path], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    u = np.linspace(0, d[-1], k)
    return np.c_[np.interp(u, d, P[:, 0]), np.interp(u, d, P[:, 1])], float(d[-1])


def one_line(notes, gap=0.3, r=0.17, share=0.5):
    """[(second slide's note, share of the line the two have in common)]: a slide drawn on the line of one that is still on
    the screen or just left it, going the other way ("2 sliders on top of each other, one going up, one going down",
    2026-12-15).  Official 13 and 13+ charts do it on 1.2% of their slides (median); this player does not want it."""
    S = clear.slides(notes)
    D = [_dense(s["path"])[0] for s in S]
    out = []
    for a, u in enumerate(S):
        for b in range(a + 1, len(S)):
            v = S[b]
            if v["t"] - gap > u["e"]:
                break
            if v["i"] == u["i"] or v["t"] < u["t"] + 0.02:
                continue
            M = np.hypot(D[a][:, None, 0] - D[b][None, :, 0], D[a][:, None, 1] - D[b][None, :, 1])
            c = min(np.mean(M.min(1) < r), np.mean(M.min(0) < r))
            if c >= share:
                near = [(i, int(M[i].argmin())) for i in range(len(M)) if M[i].min() < r]
                if np.polyfit(*zip(*near), 1)[0] < 0:
                    out.append((v["i"], float(c)))
    return out


def apart(notes, keep=()):
    """The second slide of such a pair takes another line: the same star and timing, a shape that shares least."""
    notes = sorted((dict(n) for n in notes), key=KEY)
    done, tried = 0, set()
    while True:
        todo = [i for i, _ in one_line(notes) if round(notes[i]["sec"], 3) not in tried and not flow._kept(notes[i]["sec"], keep) and len(notes[i]["slides"]) == 1]
        if not todo:
            return notes, done
        t = notes[todo[0]]["sec"]
        tried.add(round(t, 3))
        lo, hi = _window(notes, t)
        was, i = notes[lo:hi], todo[0] - lo
        n, z = was[i], was[i]["slides"][0]
        s0 = player.simulate(was)
        j0, e0 = _judge(was, s0, t)
        n0 = len(one_line(was))
        size = lambda seg: _dense([p for _, p in player.slide_route(n["p"], seg)[0]])[1]
        long, best = size(z["segs"]), None
        for sh in ("L", "CW", "CCW"):
            for q in range(1, 9):
                d = (q - n["p"]) % 8
                if sh == "L" and d not in (2, 3, 4, 5, 6) or sh == "CW" and d not in (2, 3, 4) or sh == "CCW" and d not in (4, 5, 6):
                    continue
                new = list(was)
                new[i] = dict(n, slides=[dict(z, segs=[(sh, q)])])
                if len(one_line(new)) >= n0 or size([(sh, q)]) > max(long, 2.0):
                    continue
                s1 = player.simulate(new)
                j1, e1 = _judge(new, s1, t)
                if any(a > b for a, b in zip(j1, j0)) or e1 > max(0.6, e0):
                    continue
                e = z["segs"][-1][1]
                c = 0.5 * min((q - e) % 8, (e - q) % 8) + sum(x for _, x in one_line(new, share=0.2)) + 0.3 * (sh != "L") + 3.0 * max(0.0, e1 - e0)
                if best is None or c < best[0]:
                    best = (c, new)
        if best is not None:
            notes[lo:hi] = best[1]
            done += 1


def touch_side(notes, keep=()):
    """A touch that falls to the hand of the other side (mostly because the near hand is holding) goes over to the side of
    the hand that is free.  In ten hand-cam plays 57 of 65 touches off the centre line were taken by the hand of their side."""
    notes = sorted((dict(n) for n in notes), key=KEY)
    done, tried = 0, set()
    while True:
        sim = player.simulate(notes)
        todo = None
        for m in sim["moves"]:
            n = notes[m["i"]]
            if m["kind"] == "slide" or n["k"] != "touch" or flow._kept(n["sec"], keep) or (round(n["sec"], 3), n["p"]) in tried:
                continue
            x = player.pos_of(n["p"])[0]
            if abs(x) > 0.12 and (x > 0) != (m["hand"] == 1) and sum(abs(q["sec"] - n["sec"]) < 0.01 for q in notes) == 1:
                todo = (m["i"], m["hand"])
                break
        if todo is None:
            return notes, done
        t, p = notes[todo[0]]["sec"], notes[todo[0]]["p"]
        tried.add((round(t, 3), p))
        lo, hi = _window(notes, t)
        was, i = notes[lo:hi], todo[0] - lo
        j0, e0 = _judge(was, player.simulate(was), t)
        near = {q["p"] for q in was if abs(q["sec"] - t) < 0.5}
        best = None
        for k in range(1, 9):
            q = p[0] + str(k)
            x = player.pos_of(q)[0]
            if q in near or (x > 0.12) != (todo[1] == 1) and abs(x) > 0.12:
                continue
            new = list(was)
            new[i] = dict(was[i], p=q)
            j1, e1 = _judge(new, player.simulate(new), t)
            if any(a > b for a, b in zip(j1, j0)) or e1 > e0 + 1e-6:
                continue
            c = float(np.hypot(*np.subtract(player.pos_of(q), player.pos_of(p)))) + 2.0 * e1
            if best is None or c < best[0]:
                best = (c, new)
        if best is not None:
            notes[lo:hi] = best[1]
            done += 1


def rushed_back(notes, sim=None, rest=0.35):
    """[(seconds until the hand is needed, slide's note)]: slides that carry a hand to the other side of the screen and want
    it back for the next note within `rest` ("for any movement that places the hand in an unorthodox position they give a
    break before the next major note").  The slide's own end counts as arrived, notes of the other hand do not matter."""
    right = lambda q: q in (1, 2, 3, 4)
    mv = (sim or player.simulate(notes))["moves"]
    hand = {m["i"]: m["hand"] for m in mv if m["kind"] == "slide"}
    out = []
    for i, n in enumerate(notes):
        if not n.get("slides") or len(n["slides"]) != 1 or i not in hand or right(n["slides"][0]["segs"][-1][1]) == right(n["p"]):
            continue
        end = flow._trace(n)[1]
        # a note on the side where the slide ended is no way back
        nx = min(((m["t"], m["i"]) for m in mv if m["hand"] == hand[i] and m["i"] != i and m["t"] > end - 0.03), default=None)
        if nx and nx[0] - end < rest and (player.pos_of(notes[nx[1]]["p"])[0] > 0) == right(n["p"]):
            out.append((nx[0] - end, i))
    return out


RUSHED = 0.15              # share of slides that may do it: Hava Nagila, "perfect charting", 15%; official 13 and 13+ 19 to 44%, median 32%


def stay_home(notes, keep=(), share=RUSHED):
    """Such a slide ends on its own side instead: same star, same timing, the shape that changes least.  The hand with the
    least time comes first, and it stops at `share`, because without slides that change side a chart gets plain."""
    notes = sorted((dict(n) for n in notes), key=KEY)
    right = lambda q: q in (1, 2, 3, 4)
    done, tried = 0, set()
    while True:
        now = sorted(rushed_back(notes))
        todo = [i for _, i in now if (round(notes[i]["sec"], 3), notes[i]["p"]) not in tried and not flow._kept(notes[i]["sec"], keep)]
        if not todo or len(now) <= share * sum(1 for n in notes if n.get("slides")):
            return notes, done
        t = notes[todo[0]]["sec"]
        tried.add((round(t, 3), notes[todo[0]]["p"]))
        lo, hi = _window(notes, t)
        was, i = notes[lo:hi], todo[0] - lo
        n, z = was[i], was[i]["slides"][0]
        s0 = player.simulate(was)
        j0, e0 = _judge(was, s0, t)
        r0, l0, h0 = len(rushed_back(was, s0)), len(one_line(was)), len(flow.hits(was))
        e, best = z["segs"][-1][1], None
        for sh in ("L", "CW", "CCW", "v"):
            for q in range(1, 9):
                d = (q - n["p"]) % 8
                if right(q) != right(n["p"]) or (d not in {"L": (2, 3, 4, 5, 6), "CW": (2, 3), "CCW": (5, 6), "v": (2, 3, 5, 6)}[sh]):
                    continue
                new = list(was)
                new[i] = dict(n, slides=[dict(z, segs=[(sh, q)])])
                s1 = player.simulate(new)
                j1, e1 = _judge(new, s1, t)
                if any(a > b for a, b in zip(j1, j0)) or e1 > max(0.6, e0) or len(rushed_back(new, s1)) >= r0 or len(one_line(new)) > l0 or len(flow.hits(new)) > h0:
                    continue
                c = 0.5 * min((q - e) % 8, (e - q) % 8) + 0.3 * (sh != "L") + 3.0 * max(0.0, e1 - e0)
                if best is None or c < best[0]:
                    best = (c, new)
        if best is not None:
            notes[lo:hi] = best[1]
            done += 1


# From the tenth review (2026-12-16): "the timing of the blue star is too close to the end of the 2 break slide endings",
# "sudden fast tempo switch for 2 beats", "start from left, which is unorthodox and unintuitive".
LONE_HIT = 0.60


def _twins(notes):
    """[(start, end, beat length)] of two slides struck together that travel about a beat or more"""
    by = defaultdict(list)
    for n in notes:
        if n.get("slides"):
            by[round(n["sec"], 2)].append(n)
    out = []
    for g in by.values():
        if len(g) >= 2:
            a, b, sp = min(flow._trace(n)[0] for n in g), max(flow._trace(n)[1] for n in g), 60.0 / g[0].get("bpm", 120)
            if b - a >= 0.95 * sp:
                out.append((a, b, sp))
    return out


def soon_after(notes):
    """Stars struck less than a beat after a pair of long slides ends (official good 13 and 13+: after 5% of such pairs)."""
    tw = _twins(notes)
    return [i for i, n in enumerate(notes) if n.get("slides") and not n.get("nohead") and any(-0.02 <= n["sec"] - b < 0.9 * sp for _, b, sp in tw)]


def _try(notes, i, edit, cap=0.6):
    """edit(window, index in it) -> new window; kept only if nothing in _judge gets worse"""
    t = notes[i]["sec"]
    lo, hi = _window(notes, t)
    was = notes[lo:hi]
    j0, e0 = _judge(was, player.simulate(was), t)
    new = edit(list(was), i - lo)
    if new is None:
        return None
    new = sorted(new, key=KEY)
    j1, e1 = _judge(new, player.simulate(new), t)
    if any(a > b for a, b in zip(j1, j0)) or e1 > max(cap, e0):
        return None
    return notes[:lo] + new + notes[hi:]


def eyes_free(notes, keep=()):
    """Such a star becomes a plain tap: same beat, nothing new to follow while the eyes are still on the two ends."""
    notes, done, tried = sorted((dict(n) for n in notes), key=KEY), 0, set()
    while True:
        todo = [i for i in soon_after(notes) if (round(notes[i]["sec"], 3), str(notes[i]["p"])) not in tried and not flow._kept(notes[i]["sec"], keep)]
        if not todo:
            return notes, done
        i = todo[0]
        tried.add((round(notes[i]["sec"], 3), str(notes[i]["p"])))

        def edit(w, k):
            w[k] = dict({a: b for a, b in w[k].items() if a != "slides"}, k="tap")
            return w
        new = _try(notes, i, edit)
        if new is not None:
            notes, done = new, done + 1


def lone(notes, hit, keep=(), least=LONE_HIT):
    """Beats of 16ths with no other 16th within two bars, where the song hits softly: one sudden double-speed step in a
    stretch that has none (official good 13 and 13+: 3% of their 16ths are alone, PEREK round 22 had 19%)."""
    odd = sorted({float(n["t"]) for n in notes if abs(float(n["t"]) * 2 - round(float(n["t"]) * 2)) > 0.01 and abs(float(n["t"]) * 4 - round(float(n["t"]) * 4)) < 0.01})
    return [t for t in odd if hit(t) < least and not any(0 < abs(u - t) < 8 for u in odd) and
            all(n["k"] in ("tap", "touch") and not flow._kept(n["sec"], keep) for n in notes if abs(float(n["t"]) - t) < 0.01)]


def level_pace(notes, hit, keep=()):
    """Those notes go."""
    notes, done = sorted((dict(n) for n in notes), key=KEY), 0
    for t in lone(notes, hit, keep):
        i = next(k for k, n in enumerate(notes) if abs(float(n["t"]) - t) < 0.01)
        new = _try(notes, i, lambda w, k: [n for n in w if abs(float(n["t"]) - t) > 0.01])
        if new is not None:
            notes, done = new, done + 1
    return notes, done


def left_runs(notes, sim=None):
    """Runs of three or more single 16ths on two mirrored buttons (4-5, 3-6, 2-7, 1-8) that start on the left one."""
    T = defaultdict(list)
    for i, n in enumerate(notes):
        T[round(float(n["t"]), 3)].append(i)
    out, cur = [], []
    for t in sorted(T) + [1e9]:
        one = len(T.get(t, [])) == 1 and notes[T[t][0]]["k"] == "tap"
        if one and cur and abs(t - cur[-1][0] - 0.25) < 0.01:
            cur.append((t, T[t][0]))
            continue
        ps = [notes[i]["p"] for _, i in cur]
        if len(cur) >= 3 and len(set(ps)) == 2 and sum(set(ps)) == 9 and ps[0] >= 5 and all(a != b for a, b in zip(ps, ps[1:])):
            out.append([i for _, i in cur])
        cur = [(t, T[t][0])] if one else []
    return out


def right_first(notes, keep=()):
    """The run is mirrored, so the right hand starts it, where nothing gets worse."""
    notes, done, tried = sorted((dict(n) for n in notes), key=KEY), 0, set()
    while True:
        todo = [r for r in left_runs(notes) if round(notes[r[0]]["sec"], 3) not in tried and not flow._kept(notes[r[0]]["sec"], keep)]
        if not todo:
            return notes, done
        r = todo[0]
        tried.add(round(notes[r[0]]["sec"], 3))
        at = {(round(notes[i]["sec"], 4), notes[i]["p"]) for i in r}
        new = _try(notes, r[0], lambda w, k: [dict(n, p=9 - n["p"]) if n["k"] == "tap" and (round(n["sec"], 4), n["p"]) in at else n for n in w])
        if new is not None:
            notes, done = new, done + 1

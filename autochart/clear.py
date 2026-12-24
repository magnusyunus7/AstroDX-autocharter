"""Can the player read it?  What the third recording (2026-12-15, 14 comments) asks of a chart, as one checker.

  stacked     the same slide again (same star button, same end) while the first is still on the screen
  in the way  a slide is traced and the other hand has a note on the tracing hand's half: it must cross, or its note
              sits under the arm ("a weird tap on the right while the slider is going", "blind spot below the slider")
  umiyuri     stars following each other faster than CHAIN seconds, from the third on ("too fast and easy to splash")
  sensor      the same touch sensor again before the first one was clear ("cannot tell when one was behind")
  pile        three slides or more waiting at once, or a second one starting below the first ("blind spot")
  zigzag      slides that go back and forth over the same line
  swapped     two slides together whose paths lie on each other's half (the diamond: right hand up, left hand down)
  crowded end a chord, or a note for the tracing hand, in the quarter second after a quick slide arrives
  held under  a hold of an 8th or less while a slide is waiting or being traced

faults(notes) -> [(second, name, weight)].  The part of PEREK the player called perfect has none or next to none.
"""
import math

from . import player

CHAIN = 0.60               # seconds between stars
QUICK = 0.30               # seconds of travel
SENSOR = 0.80              # seconds
NAMES = ("stacked", "in the way", "umiyuri", "sensor", "pile", "zigzag", "swapped", "crowded end", "held under")


def _spb(n):
    return 60.0 / n.get("bpm", 120.0)


def slides(notes):
    """Every slide of a chart: star, set-off, arrival, start and end button, checkpoints of the path."""
    out = []
    for i, n in enumerate(notes):
        if n["k"] != "slide":
            continue
        for z in n["slides"]:
            a = n["sec"] + float(z["delay"]) * _spb(n)
            try:
                path = [p for _, p in player.slide_route(n["p"], z["segs"])[0]]
            except Exception:
                path = [player.pos_of(n["p"])[:2], player.pos_of(z["segs"][-1][-1])[:2]]
            out.append(dict(i=i, p=n["p"], q=z["segs"][-1][-1], t=n["sec"], s=a, e=a + float(z["dur"]) * _spb(n), path=path, segs=z["segs"], br=bool(n.get("br"))))
    return out


def _x(p):
    return player.pos_of(p)[0]


def faults(notes, sim=None):
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    if not notes:
        return []
    sim = sim or player.simulate(notes)
    out, S = [], slides(notes)
    hand, tracer = {}, {}
    for m in sim["moves"]:
        (tracer if m["kind"] == "slide" else hand).setdefault(m["i"], m["hand"])
    heads = {}
    for i, n in enumerate(notes):
        heads.setdefault(round(n["sec"], 3), []).append(i)
    for a, u in enumerate(S):
        near = [v for v in S[a + 1:a + 10] if v["i"] != u["i"] and v["t"] < u["e"] - 0.02]
        for v in near:
            if v["p"] == u["p"] and v["q"] == u["q"] and v["t"] > u["t"] + 0.02:
                out.append((v["t"], "stacked", 1.0))
        hold = [v for v in near if v["t"] > u["t"] + 0.02]
        # waiting together
        alive = {round(v["t"], 3) for v in S[:a] if v["e"] > u["t"] + 0.02 and v["t"] < u["t"] - 0.02}
        if len(alive) >= 2:
            out.append((u["t"], "pile", 1.0))
        del hold
        # a pair started together
        for v in near:
            if abs(v["t"] - u["t"]) < 0.02 and v["p"] != u["p"]:
                mu, mv = (sum(x for x, _ in w["path"][1:-1] or w["path"]) / len(w["path"][1:-1] or w["path"]) for w in (u, v))
                hu, hv = hand.get(u["i"]), hand.get(v["i"])
                if hu is not None and hv is not None and hu != hv and (mu - mv) * (1 if hu == 1 else -1) < -0.25:
                    out.append((u["t"], "swapped", 1.0))
        h = tracer.get(u["i"], hand.get(u["i"]))
        if h is None:
            continue
        side = 1 if h == 1 else -1
        quick = u["e"] - u["s"] < QUICK
        ended = player.pos_of(u["q"])[0] * side
        for t, ids in heads.items():
            if not u["s"] - 0.02 < t < u["e"] + 0.26:
                continue
            for i in ids:
                n = notes[i]
                if i == u["i"] or (t > u["e"] + 0.02 and hand.get(i) == h):
                    continue
                if t < u["e"] + 0.02 and hand.get(i) != h and _x(n["p"]) * side > 0.3:
                    # only when the tracing hand is on that half then
                    f = min(1.0, max(0.0, (t - u["s"]) / max(1e-6, u["e"] - u["s"])))
                    x, y = _at(u["path"], f)
                    if x * side > -0.1:
                        out.append((t, "in the way", 1.0 if player.pos_of(n["p"])[1] < y - 0.2 else 0.6))
            if quick and t > u["e"] - 0.02 and (u["br"] or ended < 0):
                if len(ids) > 1 or any(hand.get(i) == h for i in ids):
                    out.append((t, "crowded end", 1.0 if len(ids) > 1 else 0.6))
        for i in range(u["i"] + 1, min(len(notes), u["i"] + 14)):
            n = notes[i]
            if n["k"] == "hold" and float(n["dur"]) * _spb(n) < 0.26 and u["t"] - 0.01 <= n["sec"] < u["e"]:
                out.append((n["sec"], "held under", 0.5))
    stars = sorted({round(u["t"], 3) for u in S})
    run = 1
    for x, y in zip(stars, stars[1:]):
        run = run + 1 if y - x < CHAIN else 1
        if run >= 3:
            out.append((y, "umiyuri", 1.0))
    for a, b, c in zip(S, S[1:], S[2:]):
        if c["t"] - a["t"] < 2.2 and a["p"] == b["q"] == c["p"] and b["p"] == a["q"]:
            out.append((c["t"], "zigzag", 1.0))
    last = {}
    for n in notes:
        if n["k"] == "touch":
            if n["p"] in last and 0.02 < n["sec"] - last[n["p"]] < SENSOR:
                out.append((n["sec"], "sensor", 1.0))
            last[n["p"]] = n["sec"]
    seen, keep = set(), []
    for t, k, w in sorted(out):
        if (round(t, 2), k) not in seen:
            seen.add((round(t, 2), k))
            keep.append((t, k, w))
    return keep


def _at(path, f):
    d = [math.dist(a, b) for a, b in zip(path, path[1:])]
    g = f * sum(d)
    for a, b, s in zip(path, path[1:], d):
        if g <= s or (a, b) == (path[-2], path[-1]):
            k = min(1.0, g / s) if s else 0.0
            return a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])
        g -= s
    return path[-1]


# ------------------------------------------------------------------------------------------------ fixing

def _tap(n):
    return dict({k: v for k, v in n.items() if k not in ("dur", "slides")}, k="tap")


def _options(ns, i, kind, t):
    """Small changes to note i that could clear a fault at t: (cost, what, the note or None)."""
    n, s = ns[i], _spb(ns[i])
    mates = sum(abs(m["sec"] - n["sec"]) < 0.004 for m in ns)
    off = abs(float(n["t"]) - round(float(n["t"]))) > 0.01
    if n["k"] == "slide":
        if len(n["slides"]) == 1:
            z = n["slides"][0]
            if float(z["dur"]) < 0.99:
                from fractions import Fraction
                yield 0.2, "slide given a full beat", dict(n, slides=[dict(z, dur=Fraction(1))])
            sh, q = z["segs"][0]
            if kind == "swapped" and len(z["segs"]) == 1 and sh in ("p", "q", "CW", "CCW"):
                yield 0.1, "slide turned the other way", dict(n, slides=[dict(z, segs=[({"p": "q", "q": "p", "CW": "CCW", "CCW": "CW"}[sh], q)])])
            if kind == "stacked" and len(z["segs"]) == 1 and sh == "L" and isinstance(q, int):
                for d in (1, -1):
                    r = (q + d - 1) % 8 + 1
                    if (r - n["p"]) % 8 in (2, 3, 4, 5, 6):
                        yield 0.3, "slide sent elsewhere", dict(n, slides=[dict(z, segs=[("L", r)])])
        yield 0.8, "star made a tap", _tap(n)
    if n["k"] == "hold" and float(n["dur"]) * s < 0.5:
        yield 0.1, "short hold made a tap", _tap(n)
    if n["k"] == "tap" and abs(n["sec"] - t) < 0.03:
        for r in (9 - n["p"], (9 - n["p"]) % 8 + 1, (7 - n["p"]) % 8 + 1, n["p"] % 8 + 1, (n["p"] - 2) % 8 + 1):
            yield 0.35, "tap moved", dict(n, p=r)
        if not n.get("br") and (mates > 1 or off):
            yield 0.6, "tap taken out", None
    if n["k"] == "touch" and abs(n["sec"] - t) < 0.03 and n["p"][0] != "C":
        for d in (1, -1, 2, -2, 3, -3):
            yield 0.3 + 0.05 * abs(d), "touch moved", dict(n, p=n["p"][0] + str((int(n["p"][1]) - 1 + d) % 8 + 1))


def fix(notes, keep=(), most=None, kinds=NAMES):
    """Clear faults with the smallest change that does it without making a hand work harder or breaking a rule.
    most: stop at this many faults left.  Returns (notes, {what: how often})."""
    from . import rules
    notes = sorted((dict(n) for n in notes), key=lambda n: (n["sec"], str(n["p"])))
    did, tried = {}, set()

    def state(ns, a, b):
        sim = player.simulate(ns)
        f = [x for x in faults(ns, sim) if a <= x[0] <= b]
        mv = [m for m in sim["moves"] if a <= m["t"] <= b]
        bad = sum(x["sev"] >= 1 for x in rules.check(ns))
        return sum(w for _, _, w in f), max([m["effort"] for m in mv] or [0.0]), sum(m["flag"] for m in mv), bad
    F = None
    while True:
        F = faults(notes) if F is None else F
        if most is not None and len(F) <= most:
            break
        todo = [x for x in F if x[1] in kinds and (round(x[0], 2), x[1]) not in tried and not any(a <= x[0] <= b for a, b in keep)]
        if not todo:
            break
        t, kind, _ = todo[0]
        tried.add((round(t, 2), kind))
        lo = next(i for i, n in enumerate(notes) if n["sec"] >= t - 4.0)
        hi = sum(n["sec"] <= t + 3.0 for n in notes)
        sl = notes[lo:hi]
        base = state(sl, t - 1.8, t + 1.5)
        best = (base[0] - 0.05, None, None)
        for i, n in enumerate(sl):
            if not t - 1.6 < n["sec"] < t + 0.03 or any(a <= n["sec"] <= b for a, b in keep):
                continue
            if n["k"] != "slide" and n["sec"] < t - 0.03:
                continue
            for cost, what, m in _options(sl, i, kind, t):
                if m is not None and any(j != i and x["p"] == m["p"] and abs(x["sec"] - m["sec"]) < 0.15 for j, x in enumerate(sl)):
                    continue
                trial = [x for j, x in enumerate(sl) if j != i] + ([m] if m else [])
                trial.sort(key=lambda x: (x["sec"], str(x["p"])))
                v = state(trial, t - 1.8, t + 1.5)
                if v[3] > base[3] or v[2] > base[2] or v[1] > max(0.55, base[1] + 0.03):
                    continue
                c = v[0] + cost * 0.9 + max(0.0, v[1] - base[1])
                if v[0] < base[0] - 0.3 and c < best[0] + 0.45:
                    if best[1] is None or c < best[0]:
                        best = (c, trial, what)
        if best[1] is not None:
            notes[lo:hi] = best[1]
            F = None
            did[best[2]] = did.get(best[2], 0) + 1
    return notes, did


# ------------------------------------------------------------------------------------------------ in the generator

ON = bool(int(__import__("os").environ.get("CLEAR", 1)))
# flags left per 1000 notes.  Popular official charts have about 85 at every level; the player wants far fewer at 13 and
# 13+ ("not at 13+ level") and official charts are the measure above that.
LEFT = {"13": 25.0, "13+": 30.0, "14": 55.0, "14+": 80.0, "15": 90.0}
ALWAYS = ("stacked", "sensor", "pile", "zigzag", "swapped", "held under")      # unreadable at any level
TASTE = {"13": 1.0, "13+": 1.0, "14": 0.6, "14+": 0.3, "15": 0.2}


def cell_faults(cells):
    """Weight of the faults inside every half-measure of the phrase library, as its own chart plays it (cached)."""
    import os
    import numpy as np
    from . import corpus
    path = os.path.join(corpus.DATA, "cell_faults.npz")
    if os.path.exists(path):
        v = np.load(path)["v"]
        if len(v) == len(cells):
            return v
    from joblib import Parallel, delayed
    cs = corpus.load()
    by = dict(Parallel(n_jobs=-2)(delayed(_chart_cells)(c["cid"], c["notes"]) for c in cs))
    v = np.array([by.get(x["cid"], {}).get(x["h"], 0.0) for x in cells], dtype=np.float32)
    np.savez_compressed(path, v=v)
    return v


def _chart_cells(cid, notes):
    out = {}
    try:
        beat = {round(n["sec"], 2): float(n["t"]) for n in notes}
        for t, _, w in faults(notes):
            b = beat.get(round(t, 2))
            if b is not None:
                out[int(b // 2)] = out.get(int(b // 2), 0.0) + w
    except Exception:
        pass
    return cid, out


def settle(notes, level, keep=()):
    """The last readability pass: what is unreadable at any level goes, the rest down to LEFT."""
    if not ON or not notes:
        return notes, {}
    notes, did = fix(notes, keep, kinds=ALWAYS)
    notes, more = fix(notes, keep, most=int(LEFT.get(level, 55.0) * len(notes) / 1000.0))
    for k, v in more.items():
        did[k] = did.get(k, 0) + v
    return notes, did

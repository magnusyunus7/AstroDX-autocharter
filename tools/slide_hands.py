"""Slides whose tracing hand is anyone's guess, and whether the chart plays either way.

On most slides the simulator traces with the hand that tapped the star, and there it is right about the
player's hand on 66 of 68 slides in eight blind video reads.  On the rest it taps the star with one hand and
traces with the other, and there it is right on 12 of 22: a coin flip, whether or not keeping the star's
hand would have been easy (tools/hand_fit.py, the scratch analysis in RESEARCH.md round 7).  So for such a
slide nobody can say which hand a given player will trace with, and a chart should play both ways.

For every such slide this replays the moment with the trace given to the star's hand instead, and asks
whether that leads to a move no hand can make (effort over 1.0, the calibrated human limit) or a hard one
(over 0.8) that the chart does not ask for anyway.

  python tools/slide_hands.py [name=dir_or_file ...]
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import transition_study as TS
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
CACHE = os.path.join(corpus.DATA, "slide_hands_official.pkl")
REF = os.path.join(corpus.DATA, "slide_hands_ref.json")
BEFORE, WIN, HARD = 4.0, 0.8, 1.0


def _end(n):
    spb = 60.0 / n.get("bpm", 120.0)
    return n["sec"] + max((float(s["delay"]) + float(s["dur"])) * spb for s in n["slides"])


def _worst(sim, t0, t1):
    return max([9.0 if m["flag"] else m["effort"] for m in sim["moves"] if t0 - 1e-6 <= m["t"] <= t1 + 1e-6] or [0.0])


def swaps(notes, sim=None):
    """One row per slide the simulator taps with one hand and traces with the other."""
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    sim = sim or player.simulate(notes)
    head, trace = {}, {}
    for m in sim["moves"]:
        if notes[m["i"]]["k"] == "slide" and not m["flag"]:
            (trace if m["kind"] == "slide" else head).setdefault(m["i"], m["hand"])
    both = [i for i in head if i in trace]
    rows = []
    secs = np.array([n["sec"] for n in notes])
    for i in both:
        if head[i] == trace[i]:
            continue
        n = notes[i]
        t0, t1 = n["sec"], _end(n)
        a, b = int(np.searchsorted(secs, t0 - BEFORE)), int(np.searchsorted(secs, t1 + WIN + 1e-6))
        ex = notes[a:b]
        j = i - a
        base = player.simulate(ex)
        bh = {m["i"]: m["hand"] for m in base["moves"] if m["kind"] != "slide"}
        bt = {m["i"]: m["hand"] for m in base["moves"] if m["kind"] == "slide"}
        if j not in bh or j not in bt or bh[j] == bt[j]:
            continue                                   # no change of hands once the lead-in is cut short: leave it out
        alt = player.simulate(ex, force={(j, "slide"): bh[j]})
        at = {m["i"]: m["hand"] for m in alt["moves"] if m["kind"] == "slide"}
        kept = at.get(j) == bh[j]
        bw, aw = _worst(base, t0, t1 + WIN), (_worst(alt, t0, t1 + WIN) if kept else 9.0)
        rows.append({"i": i, "t": t0, "star": bh[j], "kept": kept, "base": bw, "alt": aw,
                     "trap": aw > HARD and aw > bw + 0.15, "hard": aw > 0.8 and aw > bw + 0.15})
    return rows, len(both)


def per_chart(notes):
    r, n = swaps(notes)
    return {"slides": n, "swaps": len(r), "traps": sum(1 for x in r if x["trap"]), "hard": sum(1 for x in r if x["hard"]),
            "cannot": sum(1 for x in r if not x["kept"]), "notes": len(notes)}


S = lambda r, k: sum(x[k] for x in r)
ROWS = [("slides the simulator taps with one hand and traces with the other, % of slides", lambda r: 100.0 * S(r, "swaps") / max(1, S(r, "slides"))),
        ("  per 1000 notes", lambda r: 1000.0 * S(r, "swaps") / max(1, S(r, "notes"))),
        ("of those: tracing with the star's hand leads to a move no hand can make, %", lambda r: 100.0 * S(r, "traps") / max(1, S(r, "swaps"))),
        ("of those: tracing with the star's hand makes the next moves hard (over 0.8), %", lambda r: 100.0 * S(r, "hard") / max(1, S(r, "swaps"))),
        ("slides that only play one way (the other is beyond a hand), per 1000 notes", lambda r: 1000.0 * S(r, "traps") / max(1, S(r, "notes")))]


def load(path):
    if os.path.isdir(path):
        out = []
        for f in sorted(glob.glob(os.path.join(path, "*.pkl"))):
            d = pickle.load(open(f, "rb"))
            out.append(d["notes"] if isinstance(d, dict) else d)
        return out
    if path.endswith(".pkl"):
        d = pickle.load(open(path, "rb"))
        return [d["notes"] if isinstance(d, dict) else d]
    from autochart import simai
    md = simai.read_maidata(path)
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    return [simai.parse_chart(md["inote_%d" % k])[0]]


if __name__ == "__main__":
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        off = pickle.load(open(CACHE, "rb"))
    else:
        off = [per_chart(n) for n in TS.good_dx()]
        pickle.dump(off, open(CACHE, "wb"))
        v = [100.0 * x["swaps"] / max(1, x["slides"]) for x in off if x["slides"] >= 20]
        w = [1000.0 * x["traps"] / max(1, x["notes"]) for x in off if x["slides"] >= 20]
        json.dump({"swap_share": {"p10": float(np.percentile(v, 10)), "p50": float(np.median(v)), "p90": float(np.percentile(v, 90))},
                   "one_way_per_1000": {"p10": float(np.percentile(w, 10)), "p50": float(np.median(w)), "p90": float(np.percentile(w, 90))}},
                  open(REF, "w"), indent=1)
    sets = [("well-liked DX", off)]
    for a in sys.argv[1:]:
        name, path = a.split("=", 1) if "=" in a else (os.path.basename(a), a)
        sets.append((name, [per_chart(n) for n in load(path)]))
    print("%-84s" % "" + "".join("%15s" % n[:14] for n, _ in sets))
    for label, fn in ROWS:
        print("%-84s" % label + "".join("%15.1f" % fn(r) for _, r in sets))
    print("%-84s" % "charts / slides / such slides" + "".join("%15s" % ("%d/%d/%d" % (len(r), S(r, "slides"), S(r, "swaps"))) for _, r in sets))
    for name, r in sets[1:]:
        v = [100.0 * x["swaps"] / max(1, x["slides"]) for x in r]
        print("   %s per chart: such slides %s%%; one-way slides %s" % (name, " ".join("%.0f" % x for x in v), " ".join(str(x["traps"]) for x in r)))

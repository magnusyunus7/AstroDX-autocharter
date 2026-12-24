"""Close calls: does the chart still play if the player uses the other hand?

Against blind reads of hand-cam videos the simulator is right 96% of the time when one hand is clearly
cheaper (cost gap 0.4 or more) and only about two times in three when the gap is smaller.  Those close calls
are mostly touch notes and slides.  Nobody can say which hand a given player will use there, so a chart
should work either way.  For every close call this replays the next moment as if the other hand had been
used, and asks whether that leads somewhere a hand cannot follow.

  python tools/either_hand.py [name=dir_or_file ...]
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
CACHE = os.path.join(corpus.DATA, "either_official.pkl")
GAP, WIN = 0.4, 0.8          # what counts as a close call; how long the other choice is played on (seconds)
HARD = 1.0                   # effort beyond which a hand cannot follow (the calibrated human limit)


def calls(notes, sim=None):
    """One row per close call: what the other hand leads to, next to what the chart asks anyway."""
    sim = sim or player.simulate(notes, beam=1, fork=(GAP, WIN))
    mv = [m for m in sim["moves"]]
    ts = np.array([m["t"] for m in mv])
    out = []
    for f in sim["forks"]:
        a, b = np.searchsorted(ts, f["t"] - 1e-6), np.searchsorted(ts, f["t"] + WIN + 1e-6)
        base = max([9.0 if m["flag"] else m["effort"] for m in mv[a:b]] or [0.0])
        alt = 9.0 if f["alt_stuck"] else f["alt_worst"]
        kinds = {("slide trace" if k == "slide" else "slide star" if notes[i]["k"] == "slide" else notes[i]["k"]) for i, k, h in f["tasks"]}
        out.append({"t": f["t"], "tasks": f["tasks"], "gap": f["gap"], "base": base, "alt": alt, "kinds": kinds,
                    "trap": alt > HARD and alt > base + 0.15})
    return out, sim


def per_chart(notes):
    c, sim = calls(notes)
    n = max(1, sim["groups"])
    tr = [x for x in c if x["trap"]]
    strain = lambda lim: sum(1 for x in c if x["alt"] > lim and x["alt"] > x["base"] + 0.15)
    return {"n": n, "calls": len(c), "traps": len(tr), "strain60": strain(0.6), "strain80": strain(0.8),
            "base60": sum(1 for x in c if x["base"] > 0.6), "worse": float(np.mean([min(x["alt"], 3.0) - min(x["base"], 3.0) for x in c] or [0.0])),
            "trap_touch": sum(1 for x in tr if x["kinds"] & {"touch", "thold"}),
            "trap_slide": sum(1 for x in tr if x["kinds"] & {"slide star", "slide trace"}),
            "call_touch": sum(1 for x in c if x["kinds"] & {"touch", "thold"}),
            "call_slide": sum(1 for x in c if x["kinds"] & {"slide star", "slide trace"}),
            "stuck": sum(1 for x in c if x["alt"] >= 9.0 and x["base"] < 9.0)}


S = lambda r, k: sum(x[k] for x in r)
ROWS = [("close calls (either hand could take it), per 100 moments", lambda r: 100.0 * S(r, "calls") / S(r, "n")),
        ("close calls where the other hand leads into a move no hand can make, %", lambda r: 100.0 * S(r, "traps") / max(1, S(r, "calls"))),
        ("  the same, close calls on touch notes, %", lambda r: 100.0 * S(r, "trap_touch") / max(1, S(r, "call_touch"))),
        ("  the same, close calls on slides, %", lambda r: 100.0 * S(r, "trap_slide") / max(1, S(r, "call_slide"))),
        ("such traps per 1000 moments", lambda r: 1000.0 * S(r, "traps") / S(r, "n")),
        ("close calls where the other hand makes the next moves hard (effort over 0.8), %", lambda r: 100.0 * S(r, "strain80") / max(1, S(r, "calls"))),
        ("close calls where the other hand makes the next moves brisk (effort over 0.6), %", lambda r: 100.0 * S(r, "strain60") / max(1, S(r, "calls"))),
        ("for comparison: close calls followed by brisk moves anyway, %", lambda r: 100.0 * S(r, "base60") / max(1, S(r, "calls"))),
        ("extra effort in the next 0.8 s if the other hand is used", lambda r: float(np.mean([x["worse"] for x in r]))),
        ("  of which leave a note no free hand can reach, per 1000", lambda r: 1000.0 * S(r, "stuck") / S(r, "n"))]

if __name__ == "__main__":
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        off = pickle.load(open(CACHE, "rb"))
    else:
        off = [per_chart(n) for n in TS.good_dx()]
        pickle.dump(off, open(CACHE, "wb"))
    sets = [("well-liked DX", off)]
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        files = sorted(glob.glob(os.path.join(path, "*.pkl"))) if os.path.isdir(path) else [path]
        sets.append((name, [per_chart(TS.load(f)) for f in files]))
    print("%-82s" % "" + "".join("%14s" % n[:13] for n, _ in sets) + "   official 10-90%")
    ref = {}
    for lab, f in ROWS:
        per = [f([x]) for x in off]
        ref[lab.strip()] = [f(off), float(np.percentile(per, 10)), float(np.percentile(per, 90))]
        print("%-82s" % lab + "".join(("%14.2f" if "extra effort" in lab else "%14.1f") % f(r) for _, r in sets) + "   %.2f - %.2f" % (ref[lab.strip()][1], ref[lab.strip()][2]))
    json.dump(ref, open(os.path.join(corpus.DATA, "either_ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

"""Does a chart reward the hand a player would use without thinking?

The simulator can play a chart two ways: planning ahead (it tries many hand assignments and keeps the most
comfortable one), or by gut (each note goes to whichever hand is cheapest right now, with no look-ahead).
Where the two disagree, the natural hand is the wrong one: the player has to know the chart.  This measures
how often that happens and what it costs to follow the gut, on official and generated charts.

  python tools/intuitive.py [name=dir_or_file ...]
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
CACHE = os.path.join(corpus.DATA, "intuitive_official.pkl")


def per_chart(notes):
    plan, gut = player.simulate(notes, beam=20), player.simulate(notes, beam=1)
    hp = {(m["i"], m["kind"]): m for m in plan["moves"]}
    hg = {(m["i"], m["kind"]): m for m in gut["moves"]}
    keys = [k for k in hp if k in hg and not hp[k]["flag"]]
    n = max(1, len(keys))
    return {"n": n, "differ": sum(1 for k in keys if hg[k]["hand"] != hp[k]["hand"]),
            "gut_stuck": sum(1 for k in keys if hg[k]["flag"]),
            "gut_over": sum(1 for k in keys if not hg[k]["flag"] and hg[k]["effort"] > 1.0),
            "plan_over": sum(1 for k in keys if hp[k]["effort"] > 1.0),
            "gut_hard": sum(1 for k in keys if hg[k]["flag"] or hg[k]["effort"] > 1.0) , "plan_hard": sum(1 for k in keys if hp[k]["effort"] > 1.0),
            "gut_eff": float(np.mean([min(hg[k]["effort"], 3.0) for k in keys if not hg[k]["flag"]] or [0])),
            "plan_eff": float(np.mean([min(hp[k]["effort"], 3.0) for k in keys] or [0]))}


ROWS = [("natural hand is not the comfortable one, per 100 notes", lambda r: 100 * sum(x["differ"] for x in r) / sum(x["n"] for x in r)),
        ("by gut: notes no free hand can reach, per 1000", lambda r: 1000 * sum(x["gut_stuck"] for x in r) / sum(x["n"] for x in r)),
        ("by gut: moves faster than a hand can go, per 1000", lambda r: 1000 * sum(x["gut_over"] for x in r) / sum(x["n"] for x in r)),
        ("planned: moves faster than a hand can go, per 1000", lambda r: 1000 * sum(x["plan_over"] for x in r) / sum(x["n"] for x in r)),
        ("extra effort per move when playing by gut", lambda r: float(np.mean([x["gut_eff"] - x["plan_eff"] for x in r])))]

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
    print("%-52s" % "" + "".join("%14s" % n[:13] for n, _ in sets) + "   official 10-90%")
    ref = {}
    for lab, f in ROWS:
        per = [f([x]) for x in off]
        ref[lab] = [f(off), float(np.percentile(per, 10)), float(np.percentile(per, 90))]
        print("%-52s" % lab + "".join("%14.2f" % f(r) for _, r in sets) + "   %.2f - %.2f" % (ref[lab][1], ref[lab][2]))
    json.dump(ref, open(os.path.join(corpus.DATA, "intuitive_ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

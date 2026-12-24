"""The first ten seconds of every chart of a set, one line each: is it led by the right hand?

For each chart: share of sided notes on the right, share of notes the right hand plays (by-gut simulator),
longest run of notes played by the left hand alone, the mirror test's verdict (grading model, trained on
official charts the generator's own handedness model never saw) and the first moves hand by hand.
The same numbers over well-liked official charts give the ranges.

  python tools/openings.py                       official reference -> data/openings_ref.json
  python tools/openings.py name=dir_or_file ...  grade generated charts
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import transition_study as TS
import orient_test as OT
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
REF = os.path.join(corpus.DATA, "openings_ref.json")
CACHE = os.path.join(corpus.DATA, "openings_official.pkl")
WIN = 10.0
SHORT = {"tap": "", "hold": "h", "slide": "s", "touch": "t", "thold": "th"}


def per_chart(notes, models=None):
    sim = player.simulate(notes)
    t0 = min(m["t"] for m in sim["moves"])
    mv = [m for m in sim["moves"] if m["t"] - t0 <= WIN and m["kind"] != "slide" and not m["flag"]]
    x = lambda m: player.pos_of(notes[m["i"]]["p"])[0]
    sided = [m for m in mv if abs(x(m)) > 0.05]
    run = best = 0
    for m in mv:                                   # longest stretch the left hand plays alone
        run = run + 1 if m["hand"] == 0 else 0
        best = max(best, run)
    f = {"n": len(mv),
         "right": 100.0 * sum(1 for m in sided if x(m) > 0) / max(1, len(sided)),
         "right_hand": 100.0 * sum(1 for m in mv if m["hand"] == 1) / max(1, len(mv)),
         "left_run": 100.0 * best / max(1, len(mv)),
         "first_right_hand": 100.0 * (mv[0]["hand"] == 1) if mv else 0.0,
         "seq": " ".join("%s%s%s" % ("LR"[m["hand"]], SHORT.get(notes[m["i"]]["k"], "?"), notes[m["i"]]["p"]) for m in mv[:14])}
    if models:
        sc = OT.score(models, notes)
        f["mir5"], f["mir10"] = sc[0][0] / max(1, sc[0][1]), sc[1][0] / max(1, sc[1][1])
    return f


KEYS = (("right", "notes on the right, %"), ("right_hand", "notes played by the right hand, %"),
        ("left_run", "longest run played by the left hand alone, % of the opening"))


def official():
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        return pickle.load(open(CACHE, "rb"))
    rows = [per_chart(n) for n in TS.good_dx()]
    for r in rows:
        r.pop("seq", None)
    pickle.dump(rows, open(CACHE, "wb"))
    return rows


def main():
    off = official()
    ref = {k: {"median": float(np.median([r[k] for r in off])), "p10": float(np.percentile([r[k] for r in off], 10)),
               "p90": float(np.percentile([r[k] for r in off], 90))} for k, _ in KEYS}
    ref["right_hand_under_40"] = float(np.mean([r["right_hand"] < 40 for r in off]) * 100)
    ref["right_hand_under_30"] = float(np.mean([r["right_hand"] < 30 for r in off]) * 100)
    json.dump(ref, open(REF, "w"), indent=1)
    print("opening %d s of %d well-liked official DX charts:" % (WIN, len(off)))
    for k, lab in KEYS:
        print("   %-62s median %4.0f   80%% of charts between %3.0f and %3.0f" % (lab, ref[k]["median"], ref[k]["p10"], ref[k]["p90"]))
    print("   charts whose opening the right hand plays less than 40%% of: %.0f%%;  less than 30%%: %.0f%%" % (ref["right_hand_under_40"], ref["right_hand_under_30"]))
    g = pickle.load(open(OT.GRADE, "rb")) if os.path.exists(OT.GRADE) else None
    offm = {j: np.array([r["w"][j][0] / max(1, r["w"][j][1]) for r in g["res"].values()]) for j in (0, 1)} if g else None
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        files = sorted(glob.glob(os.path.join(path, "*.pkl"))) if os.path.isdir(path) else [path]
        rows = [(os.path.basename(f), per_chart(TS.load(f), g["models"] if g else None)) for f in files]
        print("\n%s  (%d charts)" % (name, len(rows)))
        for fn, r in rows:
            mir = "  mirror test 5 s %+.2f (pct %2.0f)  10 s %+.2f (pct %2.0f)" % (
                r["mir5"], 100 * (offm[0] < r["mir5"]).mean(), r["mir10"], 100 * (offm[1] < r["mir10"]).mean()) if g else ""
            print("   %-22s right %3.0f%%  right hand %3.0f%%  left-alone run %3.0f%%%s   %s" % (fn[:22], r["right"], r["right_hand"], r["left_run"], mir, r["seq"]))
        v = lambda k: np.array([r[k] for _, r in rows])
        line = "   summary: on the right %2.0f%% (lowest %2.0f, highest %2.0f); right hand plays %2.0f%% (lowest %2.0f); under 40%%: %d of %d; outside 44-60%% on the right: %d" % (
            v("right").mean(), v("right").min(), v("right").max(), v("right_hand").mean(), v("right_hand").min(), int((v("right_hand") < 40).sum()), len(rows),
            int(((v("right") < 44) | (v("right") > 60)).sum()))
        if g:
            line += "; mirror test 10 s right way round %d of %d, lowest at percentile %.0f" % (int((v("mir10") > 0).sum()), len(rows), 100 * (offm[1] < v("mir10").min()).mean())
        print(line)


if __name__ == "__main__":
    main()

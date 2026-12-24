"""Do the four concerns stay away when the player does not use the hands the simulator expects?

Every measure in this project rests on which hand takes which note, and the simulator is right on about nineteen
moments in twenty.  This plays a chart many times; each time, notes that either hand could take (a margin under
CLOSE) go to the other hand with probability P, and so do slides that one hand taps and the other traces (the
simulator is right on 62% of those), and everything after follows from that.  Per 1000 presses:

  hold    while one hand holds, the other has to be more than 1 screen radius away within an 8th
  touch   into or out of a touch note, more than 1 radius away within an 8th
  slide   the hand that traced a slide has to press again within an 8th
  open    share of the first ten seconds that the right hand plays (range over the plays)

  python tools/loose_play.py [--plays 200] "label=chart-or-folder" ...      (official level-13 charts come first)
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, player, polish, simai
CLOSE, P = float(os.environ.get("CLOSE", 0.25)), float(os.environ.get("P", 0.3))
FAR = 1.0


def count(notes, sim):
    mv = sorted((m for m in sim["moves"]), key=lambda m: m["t"])
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    holds = [(m["t"], tk[(m["i"], "hold")]["end_t"], m["hand"]) for m in mv if m["kind"] == "hold" and (m["i"], "hold") in tk]
    touch = lambda i: notes[i]["k"] in ("touch", "thold")
    last, hold, tch = [None, None], 0, 0
    for m in mv:
        p = last[m["hand"]]
        if p is not None and m["kind"] != "slide":
            eighth = 30.0 / notes[m["i"]].get("bpm", 120.0) + 0.005
            if m["t"] - p["t"] <= eighth and m["d"] > FAR:
                hold += any(a + 1e-3 < m["t"] < b - 1e-3 and h != m["hand"] for a, b, h in holds)
                tch += touch(m["i"]) != touch(p["i"])
        last[m["hand"]] = m
    pr = [m for m in mv if m["kind"] != "slide"]
    op = [m["hand"] for m in pr if m["t"] - pr[0]["t"] <= 10.0]
    slide = sum(1 for r in polish.after_slides(notes, sim) if r["gap"] <= 0.5001)
    k = 1000.0 / max(1, len(pr))
    return hold * k, tch * k, slide * k, 100.0 * sum(op) / max(1, len(op)), sum(1 for m in mv if m["flag"]) * k


def plays(notes, n, seed=0):
    notes = sorted(notes, key=lambda x: (x["sec"], str(x["p"])))
    rng = np.random.default_rng(seed)
    base = player.simulate(notes)
    star = {m["i"]: m["hand"] for m in base["moves"] if m["kind"] != "slide"}
    close = [(m["i"], m["kind"], m["hand"]) for m in base["moves"] if not m["flag"] and (
        m.get("margin", 9) < CLOSE if m["kind"] != "slide" else star.get(m["i"], m["hand"]) != m["hand"])]
    out = [count(notes, base)]
    for _ in range(n):
        force = {(i, k): 1 - h for i, k, h in close if rng.random() < P}
        out.append(count(notes, player.simulate(notes, force=force)))
    return np.array(out), len(close) / max(1, len(base["moves"]))


def load(p):
    if os.path.isdir(p):
        return [(lambda d: d["notes"] if isinstance(d, dict) else d)(pickle.load(open(q, "rb"))) for q in sorted(glob.glob(p + "/*.pkl"))]
    md = simai.read_maidata(p)
    return [simai.parse_chart(md[k])[0] for k in md if k.startswith("inote_") and md[k].strip()]


if __name__ == "__main__":
    from joblib import Parallel, delayed
    args = sys.argv[1:]
    n = 200
    if "--plays" in args:
        k = args.index("--plays"); n = int(args[k + 1]); del args[k:k + 2]
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    off = [c["notes"] for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] == "13" and lab.get(str(c["cid"]), {}).get("label") == "good"]
    off = [off[i] for i in np.random.default_rng(1).permutation(len(off))[:60]]
    print("per 1000 presses: played as the simulator does > mean over loose plays (worst 1 in 20)")
    for name, cs, k in [("official 13, well liked", off, 20)] + [(a.split("=", 1)[0], load(a.split("=", 1)[1]), n if not os.path.isdir(a.split("=", 1)[1]) else 40) for a in args]:
        R = Parallel(n_jobs=int(os.environ.get("JOBS", 5)))(delayed(plays)(c, k, s) for s, c in enumerate(cs))
        A0 = np.array([r[0][0] for r in R]); L = np.concatenate([r[0][1:] for r in R])
        f = lambda c: "%.1f > %.1f (%.1f)" % (A0[:, c].mean(), L[:, c].mean(), np.percentile(L[:, c], 95))
        print("%-24s charts %2d  close calls %2.0f%%  hold %-17s touch %-19s slide %-19s unreachable %-16s opening, right hand %.0f%% (5-95%%: %.0f to %.0f)" % (
            name, len(cs), 100 * np.mean([r[1] for r in R]), f(0), f(1), f(2), f(4), L[:, 3].mean(), *np.percentile(L[:, 3], [5, 95])))

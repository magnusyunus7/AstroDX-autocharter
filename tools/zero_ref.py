"""python tools/zero_ref.py [CHART.txt ...]   shape of a fast 14 beside liked official 14 / 14+ of 185-215 BPM: breaks, doubles, mirrored doubles and twins, slides that cross, faults a minute (needs no grid)"""
import sys, os, json, pickle, collections, warnings
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]; warnings.filterwarnings("ignore")
import numpy as np, bankfaults
from autochart import player, corpus, flow
import kon_comfort as kc
def feats(n):
    n = sorted(n, key=flow.key); mn = n[-1]["sec"] / 60; T = collections.defaultdict(list); [T[x["t"]].append(x) for x in n if isinstance(x["p"], int) and x["k"] != "touch"]
    D = [v for v in T.values() if len(v) == 2]; mir = [v for v in D if v[0]["p"] + v[1]["p"] == 9]; tw = [v for v in D if all(q.get("slides") for q in v)]; tm = [v for v in tw if v[0]["p"] + v[1]["p"] == 9]
    S = [(x["p"], z["segs"][-1][-1]) for x in n for z in x.get("slides") or []]; side = lambda p: p in (1, 2, 3, 4); f = collections.Counter(a for _, a, _ in bankfaults.spots(n, player.simulate(n)))
    seq = [tuple(sorted(x["p"] for x in T[t])) for t in sorted(T)]; same = np.mean([a == b for a, b in zip(seq, seq[1:])])
    return dict(breaks_min=sum(bool(x.get("br")) for x in n) / mn, doubles=len(D) / len(T), mirrored_doubles=len(mir) / max(1, len(D)), twins_min=len(tw) / mn, mirrored_twins=len(tm) / max(1, len(tw)), slides_min=len(S) / mn, slides_cross=np.mean([side(a) != side(b) for a, b in S]) if S else 0, straight=np.mean([z["segs"][0][0] == "L" and len(z["segs"]) == 1 for x in n for z in x.get("slides") or []]), long_ones=np.mean([len(z["segs"]) > 1 or z["dur"] > 1.01 for x in n for z in x.get("slides") or []]), holds_min=sum(x["k"] == "hold" for x in n) / mn, touch_min=sum(x["k"] == "touch" for x in n) / mn, same_again=same, ex=np.mean([bool(x.get("ex")) for x in n]), **{"f " + k: v / mn for k, v in f.items()})
if __name__ == "__main__":
    P = "data/zero_ref.pkl"
    if not os.path.exists(P):
        from multiprocessing import Pool
        A = json.load(open("data/liked.json", encoding="utf-8")); C = [c for c in corpus.load() if c["level"] in ("14", "14+") and (A.get(str(c["cid"])) or {}).get("liked", 0) > .5 and sum(185 <= x["bpm"] <= 215 for x in c["notes"]) > .8 * len(c["notes"])]
        with Pool(8) as p: R = p.map(feats, [c["notes"] for c in C]); pickle.dump(R, open(P, "wb"))
    R = pickle.load(open(P, "rb")); X = [feats(kc.load(f)) for f in sys.argv[1:]]; print(len(R), "liked charts: low / middle / high quarter, then", *map(os.path.basename, sys.argv[1:]))
    for k in sorted({k for r in R for k in r} | {k for x in X for k in x}, key=lambda k: (k[:2] == "f ", k)):
        q = np.percentile([r.get(k, 0) for r in R], (25, 50, 75))
        if q[2] or any(x.get(k) for x in X): print("  %-22s %6.2f /%6.2f /%6.2f  " % (k, *q), "  ".join("%6.2f%s" % (x.get(k, 0), " " if q[0] <= x.get(k, 0) <= q[2] else "-" if x.get(k, 0) < q[0] else "+") for x in X))

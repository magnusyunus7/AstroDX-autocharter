"""python tools/ref14plus_shape.py [CHART.txt ...]   the shape numbers of tools/zero_ref.py for all 87 official 14+ charts, plus total notes and breaks as the game counts them, star buttons tapped again, and how much harder the last quarter is"""
import sys, os, pickle, warnings
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]; warnings.filterwarnings("ignore"); os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import numpy as np
from autochart import corpus
import kon_comfort as kc, zero_ref
def feats(n):
    f = zero_ref.feats(n); n = sorted(n, key=lambda x: x["sec"]); mn = n[-1]["sec"] / 60; S = [(x, z) for x in n for z in x.get("slides") or []]; t = np.array([x["sec"] for x in n])
    f["total_notes"] = len(n) + len(S); f["total_breaks"] = sum(bool(x.get("br")) for x in n) + sum(bool(z.get("br")) for _, z in S)
    B = {}; [B.setdefault(x["p"], []).append(x["sec"]) for x in n if isinstance(x["p"], int) and x["k"] in ("tap", "hold")]
    f["star_again_min"] = sum(any(1e-3 < u - x["sec"] < 60 / x["bpm"] + 1e-3 for u in B.get(x["p"], [])) for x, _ in S) / mn
    f["same_button_160ms_min"] = sum(b - a < .16 for v in B.values() for a, b in zip(v, v[1:])) / mn
    w = np.array([((t >= a) & (t < a + 5)).sum() / 5 for a in np.arange(t[0], t[-1] - 5, .5)]); k = 3 * len(w) // 4; f["last_quarter_vs_rest"] = float(np.percentile(w[k:], 90) / np.percentile(w[:k], 90))
    return f
if __name__ == "__main__":
    P = "data/ref14plus_shape.pkl"
    if not os.path.exists(P):
        from multiprocessing import Pool
        C = [c for c in corpus.load() if c["level"] == "14+"]
        with Pool(4) as p: R = p.map(feats, [c["notes"] for c in C], chunksize=2)
        pickle.dump(R, open(P, "wb"))
    R = pickle.load(open(P, "rb")); X = [feats(kc.load(f)) for f in sys.argv[1:]]; print(len(R), "official 14+: low / middle / high quarter, then", *map(os.path.basename, sys.argv[1:]))
    for k in sorted({k for r in R for k in r if k[:2] != "f "}):
        q = np.percentile([r.get(k, 0) for r in R], (25, 50, 75)); print("  %-22s %7.2f /%7.2f /%7.2f  " % (k, *q), "  ".join("%7.2f%s" % (x.get(k, 0), " " if q[0] <= x.get(k, 0) <= q[2] else "-" if x.get(k, 0) < q[0] else "+") for x in X))

"""Readability (autochart/clear.py) of charts against well-liked official DX charts.

  python tools/clear_ref.py [LABEL=chart_maidata.txt | LABEL=folder_of_pkl ...] [--at 12.3-15.6,...]

Prints faults per 1000 notes by kind: official level 13 and 13+ (10th, 50th, 90th percentile), then each chart given
(the median for a folder).  --at lists the faults of single charts inside those seconds.
"""
import glob, json, os, pickle, sys
from collections import Counter
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import clear, corpus, simai


def rate(n):
    c = Counter(k for _, k, _ in clear.faults(n))
    return {k: 1000.0 * c[k] / len(n) for k in clear.NAMES} | {"all": 1000.0 * sum(c.values()) / len(n)}


def load(path):
    if path.endswith(".pkl"):
        return pickle.load(open(path, "rb"))["notes"]
    md = simai.read_maidata(path)
    return simai.parse_chart(next(md["inote_%d" % k] for k in (5, 6, 4, 3) if md.get("inote_%d" % k)))[0]


def main():
    args = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
    at = [tuple(map(float, w.split("-"))) for w in (sys.argv[sys.argv.index("--at") + 1].split(",") if "--at" in sys.argv else [])]
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    cols = []
    for lv in ("13", "13+"):
        cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] == lv and lab.get(str(c["cid"]), {}).get("label") == "good"]
        R = Parallel(n_jobs=4)(delayed(rate)(c["notes"]) for c in cs)
        cols.append(("official %s (%d)" % (lv, len(cs)), {k: "%.1f / %.1f / %.1f" % tuple(np.percentile([r[k] for r in R], [10, 50, 90])) for k in R[0]}))
    for name, path in args:
        R = [rate(load(p)) for p in (sorted(glob.glob(path + "/*.pkl")) if os.path.isdir(path) else [path])]
        cols.append((name, {k: "%.1f" % np.median([r[k] for r in R]) for k in R[0]}))
    print("%-12s" % "" + "".join("%-24s" % c[0] for c in cols))
    for k in list(clear.NAMES) + ["all"]:
        print("%-12s" % k + "".join("%-24s" % c[1][k] for c in cols))
    for name, path in args:
        if at and not os.path.isdir(path):
            f = clear.faults(load(path))
            for a, b in at:
                print(name, "%.1f-%.1f" % (a, b), [(round(t, 2), k) for t, k, _ in f if a <= t <= b])


if __name__ == "__main__":
    main()

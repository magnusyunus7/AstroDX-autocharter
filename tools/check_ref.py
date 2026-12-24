"""How many of the checker's rows do official charts themselves fall outside of?

Every row of the playability check has a range that 80% of official charts fall in, so an official chart is
outside a few of them too.  This runs the checker on well-liked official DX charts and writes
data/check_outside_ref.json, which the checker shows next to a chart's own count.

  python tools/check_ref.py [how many charts, default 60]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, check
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
OUT = os.path.join(corpus.DATA, "check_outside_ref.json")


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14") and lab.get(str(c["cid"]), {}).get("label") == "good"]
    rng = np.random.default_rng(0)
    cs = [cs[i] for i in sorted(rng.choice(len(cs), min(k, len(cs)), replace=False))]
    cnt, per_row, serious = [], {}, 0
    for c in cs:
        r = check.report(c["notes"], c["level"])
        cnt.append(sum(1 for x in r["rows"] if not x["inside"]))
        for x in r["rows"]:
            a = per_row.setdefault(x["label"], [0, 0]); a[1] += 1; a[0] += not x["inside"]
        print("%-36s %-4s outside on %d of %d rows" % (c["title"][:36], c["level"], cnt[-1], len(r["rows"])), flush=True)
    out = {"charts": len(cnt), "median": float(np.median(cnt)), "p10": float(np.percentile(cnt, 10)), "p90": float(np.percentile(cnt, 90)),
           "mean": float(np.mean(cnt)), "counts": sorted(int(x) for x in cnt), "rows": {k: [int(a), int(b)] for k, (a, b) in per_row.items()}}
    json.dump(out, open(OUT, "w"), indent=1)
    print("\nwell-liked official DX charts, 13 to 14: outside on a median of %.0f rows (10-90%%: %.0f to %.0f; mean %.1f)" % (out["median"], out["p10"], out["p90"], out["mean"]))
    print("saved", OUT)


if __name__ == "__main__":
    main()

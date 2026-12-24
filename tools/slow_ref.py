"""What official charters do with songs that have no fast runs.

A "slow-material" chart is one whose fastest fifth of note gaps is 0.17 s or longer (8th notes at up to
about 176 BPM, nothing faster).  This writes data/slow_ref.json: which levels such charts get, their share
of holds, slides and touch notes, and how dense they are.  The generator uses it for songs whose audio has
no 16th-note material (see generate.SLOW_P16), so those are charted the way charters chart them (more
slides and holds, fewer notes) and not by packing 8th notes.

  python tools/slow_ref.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, patterns, pacing, difficulty
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
SLOW_IOI = 0.17
OUT = os.path.join(corpus.DATA, "slow_ref.json")


def main():
    rows, levels = [], {}
    for c in corpus.load():
        if int(c["version"][:2]) < 14:
            continue
        f = patterns.chart_features({"notes": c["notes"]})
        if not f:
            continue
        slow = f["ioi_q20"] >= SLOW_IOI
        a = levels.setdefault(c["level"], [0, 0]); a[1] += 1; a[0] += slow
        if slow and c["level"] in ("13", "13+"):
            rows.append((c, f, pacing.metrics(c["notes"]), difficulty.from_features(f)))
    q = lambda v, p: float(np.percentile(v, p))
    out = {"slow_ioi": SLOW_IOI, "charts": len(rows), "cids": sorted(int(r[0]["cid"]) for r in rows),
           "levels": {k: {"slow": int(a), "all": int(b)} for k, (a, b) in sorted(levels.items())},
           "est_median": float(np.median([r[3] for r in rows])),
           "mix": {k: [q([r[1][k] for r in rows], 30), q([r[1][k] for r in rows], 80)] for k in ("r_hold", "r_slide", "r_touch")},
           "cap_nps": q([r[1]["nps"] for r in rows], 88), "cap_peak": q([r[1]["peak_nps"] for r in rows], 93),
           "hi": {k: 0.5 * (q([r[2][k] for r in rows], 75) + q([r[2][k] for r in rows], 95)) for k in ("onsets_per_s", "p90_onsets_per_s")},
           "lo": {k: 0.5 * (q([r[2][k] for r in rows], 5) + q([r[2][k] for r in rows], 25)) for k in ("quiet_share", "rest_time_share")}}
    json.dump(out, open(OUT, "w"), indent=1)
    n13 = sum(1 for r in rows if r[0]["level"] == "13")
    print("official DX charts with no runs faster than %.2f s between notes, by level (of all charts of the level):" % SLOW_IOI)
    for k, v in out["levels"].items():
        if v["all"] >= 20:
            print("   %-4s %3d of %3d  (%.0f%%)" % (k, v["slow"], v["all"], 100.0 * v["slow"] / v["all"]))
    print("of the %d at 13 and 13+: %d are 13, %d are 13+; the estimator reads them %.2f (median)" % (len(rows), n13, len(rows) - n13, out["est_median"]))
    for k in ("r_hold", "r_slide", "r_touch"):
        v = [r[1][k] for r in rows]
        print("   %-8s 15%% %.3f  30%% %.3f  median %.3f  80%% %.3f" % (k, q(v, 15), q(v, 30), q(v, 50), q(v, 80)))
    for k in ("nps", "peak_nps"):
        v = [r[1][k] for r in rows]
        print("   %-8s median %.2f  80%% %.2f  88%% %.2f  93%% %.2f" % (k, q(v, 50), q(v, 80), q(v, 88), q(v, 93)))
    for k in ("onsets_per_s", "p90_onsets_per_s", "quiet_share", "rest_time_share", "rests_per_min"):
        v = [r[2][k] for r in rows]
        print("   %-18s 5%% %.2f  25%% %.2f  median %.2f  75%% %.2f  95%% %.2f" % (k, q(v, 5), q(v, 25), q(v, 50), q(v, 75), q(v, 95)))
    print("limits used: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k in ("cap_nps", "cap_peak", "hi", "lo", "mix")}))
    print("saved", OUT)


if __name__ == "__main__":
    main()

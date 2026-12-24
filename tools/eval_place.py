"""Grade note placement with the model the generator never used (data/handlm_g.pkl).

  python tools/eval_place.py [files]        per chart: bits per note, share of unusual placements
  python tools/eval_place.py --show <file> [from_beat to_beat]   the notes with their surprise
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, handlm
import transition_study as TS
sys.stdout.reconfigure(encoding="utf-8")


def desc(n):
    s = n["k"][:2] + str(n["p"])
    if n["k"] == "slide":
        s += "".join("%s%s" % (a, b) for a, b in n["slides"][0]["segs"])
    if n["k"] in ("hold", "thold"):
        s += "[%.2g]" % float(n["dur"])
    return s


def grade(notes):
    s = handlm.surprise(notes, path=handlm.GRADER)
    h = np.array([not n.get("nohead") for n in notes])
    return s, s[h]


if __name__ == "__main__":
    ref = json.load(open(handlm.REF))["grade"]
    p99, p95 = ref["good_p99"], ref["good_p95"]
    if len(sys.argv) > 1 and sys.argv[1] == "--show":
        notes = TS.load(sys.argv[2])
        a, b = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0, 64)
        s, v = grade(notes)
        print("whole chart: %.2f bits per note, %.1f%% of notes above %.1f bits" % (v.mean(), 100 * (v > p99).mean(), p99))
        print("  ".join("%g:%s=%.1f%s" % (round(float(n["t"]), 2), desc(n), x, "!" if x > p99 else "") for n, x in zip(notes, s)
                        if a <= float(n["t"]) <= b and not n.get("nohead")))
        sys.exit()
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_hands"), "*.pkl")))
    print("well-liked official charts the grader had not seen: bits per note %s (5-25-50-75-95%%)" % np.round(ref["chart_mean"], 2))
    print("   share of notes above %.1f bits: %s      above %.1f bits: %s" % (p99, np.round(np.array(ref["chart_over_p99"]) * 100, 2), p95, np.round(np.array(ref["chart_over_p95"]) * 100, 1)))
    rows = []
    for f in files:
        s, v = grade(TS.load(f))
        rows.append((v.mean(), (v > p99).mean(), (v > p95).mean()))
        if os.environ.get("EACH"):
            print("  %-40s %.2f bits  %.1f%% / %.1f%%" % (os.path.basename(os.path.dirname(f)) if f.endswith("maidata.txt") else os.path.basename(f), v.mean(), 100 * rows[-1][1], 100 * rows[-1][2]))
    r = np.array(rows)
    print("generated (%d charts): bits per note median %.2f (range %.2f - %.2f)   above %.1f bits: median %.2f%% (max %.2f%%)   above %.1f bits: median %.1f%%" % (
        len(r), np.median(r[:, 0]), r[:, 0].min(), r[:, 0].max(), p99, 100 * np.median(r[:, 1]), 100 * r[:, 1].max(), p95, 100 * np.median(r[:, 2])))

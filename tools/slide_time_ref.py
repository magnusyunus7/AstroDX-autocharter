"""How long slides travel, how many notes start while one is travelling, and how many touch holds sit on the
centre line, per official chart.

  python tools/slide_time_ref.py                      official DX 13-14+ -> data/slide_time_ref.json
  python tools/slide_time_ref.py name=folder-or-chart ...   the same two figures for generated charts
"""
import glob, json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from autochart import corpus, patterns, polish
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def per_chart(notes):
    """{"long": share of slides travelling a beat or more (None under 12 slides), "during": share of onsets that
    start while a slide is travelling, "slides": n}"""
    sl = [max(float(z["dur"]) for z in n["slides"]) for n in notes if n["k"] == "slide" and n.get("slides")]
    f = patterns.chart_features({"notes": notes})
    return {"long": (float(np.mean([d >= 1.0 for d in sl])) if len(sl) >= 12 else None),
            "during": float(f["during_slide"]) if f else None, "slides": len(sl),
            "centre": 1000.0 * sum(1 for n in notes if polish.centre_hold(n)) / max(1, len(notes))}


def load(path):
    """[(name, notes)] from a folder of .pkl charts, one .pkl, or a maidata.txt."""
    import hold_cross
    return [(str(n), notes) for n, notes in hold_cross.load(path)]


def main():
    args = [a for a in sys.argv[1:] if "=" in a]
    C = [c for c in corpus.load() if c.get("version") and int(str(c["version"])[:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+")]
    rows = [per_chart(c["notes"]) for c in C]
    lg = np.array([r["long"] for r in rows if r["long"] is not None])
    du = np.array([r["during"] for r in rows if r["during"] is not None])
    ce = np.array([r["centre"] for r in rows])
    ref = {"charts": len(rows),
           "centre": {"p10": float(np.percentile(ce, 10)), "p50": float(np.median(ce)), "p80": float(np.percentile(ce, 80)), "p90": float(np.percentile(ce, 90)), "mean": float(ce.mean())},
           "long": {"p10": float(np.percentile(lg, 10)), "p50": float(np.median(lg)), "p90": float(np.percentile(lg, 90))},
           "during": {"p10": float(np.percentile(du, 10)), "p50": float(np.median(du)), "p90": float(np.percentile(du, 90))}}
    if not args:
        json.dump(ref, open(os.path.join(corpus.DATA, "slide_time_ref.json"), "w"), indent=1)
    print("official DX 13-14+ (%d charts): slides travelling a beat or more, median %.0f%% (80%% of charts %.0f to %.0f%%); "
          "onsets that start while a slide travels, median %.1f%% (%.1f to %.1f%%)" % (
              len(rows), 100 * ref["long"]["p50"], 100 * ref["long"]["p10"], 100 * ref["long"]["p90"],
              100 * ref["during"]["p50"], 100 * ref["during"]["p10"], 100 * ref["during"]["p90"]))
    print("   touch holds on the centre line per 1000 notes: mean %.1f, median %.1f, 80%% of charts under %.1f, 90%% under %.1f" % (
        ref["centre"]["mean"], ref["centre"]["p50"], ref["centre"]["p80"], ref["centre"]["p90"]))
    for a in args:
        name, path = a.split("=", 1)
        rs = [(n, per_chart(notes)) for n, notes in load(path)]
        lg = [r["long"] for _, r in rs if r["long"] is not None]
        du = [r["during"] for _, r in rs if r["during"] is not None]
        print("%-12s %2d charts: long slides median %.0f%% (lowest %.0f, highest %.0f); during slides median %.1f%% (highest %.1f); centre holds per 1000 notes mean %.1f (highest %.1f)" % (
            name, len(rs), 100 * np.median(lg), 100 * min(lg), 100 * max(lg), 100 * np.median(du), 100 * max(du),
            np.mean([r["centre"] for _, r in rs]), max(r["centre"] for _, r in rs)))
        if len(rs) <= 16:
            print("   " + "  ".join("%s %.0f/%.1f" % (n.replace(".pkl", ""), 100 * (r["long"] or 0), 100 * (r["during"] or 0)) for n, r in rs))


if __name__ == "__main__":
    main()

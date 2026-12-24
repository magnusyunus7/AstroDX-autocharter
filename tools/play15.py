"""play15.py CHART.txt : is a chart as playable as the sixteen official 14.9 and 15.0 charts?
   Every number is put beside the lowest, middle and highest of the sixteen; then every moment that is worse than anything (or all but the worst 1 in 1000) in them is listed."""
import sys, os, json; path = sys.argv[1]; sys.argv = ["x"]; sys.path.insert(0, "."); sys.path.insert(0, "tools"); import numpy as np
from crazy import C, IDS
from autochart import simai, player, rules
def measure(n):
    n = sorted(n, key=lambda x: (x["sec"], str(x["p"]))); s = player.simulate(n); m = s["moves"]; d = (n[-1]["sec"] - n[0]["sec"]) / 60; k = len(n); r = rules.summary(n)
    e = np.array([q["effort"] for q in m if q["flag"] == 0]); t = np.array([x["sec"] for x in n]); o = np.unique(np.round(t, 3))
    f = {"notes per second": k / d / 60, "needs a third hand, per 1000 notes": 1000 * sum(q["flag"] == 2 for q in m) / k, "moves past the hand limit, % of moves": 100 * float((e > 1).mean()),
         "moves past 1.5x the limit, %": 100 * float((e > 1.5).mean()), "moves past 2x the limit, per 1000": 1000 * float((e > 2).mean()), "typical move effort": float(np.median(e)), "crossed hands, % of moments": 100 * s["crosses"] / s["groups"],
         "taps where a star lands, per 1000": 1000 * r["tail"] / k, "stacked on one button, per 1000": 1000 * r["stack"] / k, "chord on 2+3 or 6+7, per 1000": 1000 * r["deep_pair"] / k, "slides faster than official, count": r["fast_slide"], "shape the game rejects, count": r["shape"]}
    for w in (1, 2, 5, 10, 20): f["busiest %d s, notes per second" % w] = max(int(((t >= a) & (t < a + w)).sum()) for a in t) / w
    f["closest two onsets, ms"] = 1000 * float(np.diff(o)[np.diff(o) > .004].min()); one = {}; g = []
    for q in m:
        if q["kind"] == "slide": one.pop(q["hand"], None); continue
        if q["hand"] in one and q["t"] - one[q["hand"]][0] < .2 and n[q["i"]]["p"] == one[q["hand"]][1]: g.append(1000 * (q["t"] - one[q["hand"]][0]))
        one[q["hand"]] = (q["t"], n[q["i"]]["p"])
    f["fastest same-button repeat by one hand, ms"] = min(g) if g else 999
    return f, n, s
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = [measure(C[i]["notes"])[0] for i in IDS]; t = open(path, encoding="utf-8").read(); t = t.split("&inote_5=")[1] if "&inote_5=" in t else t
    f, n, s = measure(simai.parse_chart(t)[0])
    for k, v in f.items():
        q = sorted(x[k] for x in R); low = "ms" in k; bad = v < q[0] - 1e-6 if low else v > q[-1] + 1e-6; print("%-4s %-46s %8.2f   official %7.2f / %7.2f / %7.2f" % ("OVER" if bad else "ok", k, v, q[0], q[len(q) // 2], q[-1]))
    spb = 60 / n[0]["bpm"]; print("\nthird-hand or over-2x moments:"); last = None
    for q in s["moves"]:
        if q["flag"] == 2 or q["effort"] > 2:
            x = n[q["i"]]; print("  bar %d slot %.2f  %s %s by %s, effort %.1f, %d ms for %.1f radii%s" % (float(x["t"]) // 4, float(x["t"]) % 4 * 4, q["kind"], simai.note_to_simai(x), "LR"[q["hand"]], q["effort"], 1000 * q["avail"], q["d"], "  THIRD HAND" if q["flag"] == 2 else ""))
    print("\nserious rule flags:")
    for x in rules.check(n):
        if x["sev"] >= 1: y = n[x["i"]]; print("  %-18s bar %d slot %.2f %s%s" % (x["rule"], float(y["t"]) // 4, float(y["t"]) % 4 * 4, simai.note_to_simai(y), "  after " + simai.note_to_simai(n[x["j"]]) if x["j"] is not None else ""))

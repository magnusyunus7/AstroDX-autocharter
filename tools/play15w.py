"""play15w.py CHART.txt : the same question over a whole song's length: this chart against the hardest 75 s of each of the sixteen,
   played by someone who reads ahead (beam 40)"""
import sys; path = sys.argv[1]; sys.argv = ["x"]; sys.path.insert(0, "."); sys.path.insert(0, "tools"); import numpy as np, os, pickle
from crazy import C, IDS
from autochart import simai, player
def rows(n, W=75):
    n = sorted(n, key=lambda x: (x["sec"], str(x["p"]))); m = player.simulate(n, beam=40)["moves"]; t = np.array([x["sec"] for x in n]); mt = np.array([q["t"] for q in m]); e = np.array([min(q["effort"], 9) for q in m]); fl = np.array([q["flag"] for q in m])
    out = []
    for a in np.arange(t[0], max(t[0] + .1, t[-1] - W + 1), 4):
        i = (t >= a) & (t < a + W); j = (mt >= a) & (mt < a + W) & (fl == 0); k = (mt >= a) & (mt < a + W) & (fl == 2); L = min(W, t[-1] - a); g = t[i]
        q2 = np.array([((g >= b) & (g < b + 2)).sum() / 2 for b in np.arange(a, a + L - 2, .5)])
        out.append((i.sum() / L, 100 * (e[j] > 1).mean(), 100 * (e[j] > 1.5).mean(), 1000 * (e[j] > 2).mean(), e[j].mean(), 1000 * k.sum() / i.sum(), -100 * (q2 < 6).mean(), np.percentile(q2, 90)))
    return np.array(out), n, m
NAME = ["notes per second", "moves past the hand limit %", "past 1.5x %", "past 2x per 1000", "mean move effort", "third hand per 1000", "share of easy 2 s (under 6 notes/s) %", "busy pace, 90th percentile of 2 s"]
P = "data/play15w_ref.pkl"
if os.path.exists(P): R = pickle.load(open(P, "rb"))
else: R = [rows(C[i]["notes"])[0].max(0) for i in IDS]; pickle.dump(R, open(P, "wb"))
t = open(path, encoding="utf-8").read(); t = t.split("&inote_5=")[1] if "&inote_5=" in t else t; o, n, m = rows(simai.parse_chart(t)[0]); o = o.max(0); R = np.array(R)
for k, s in enumerate(NAME):
    q = np.sort(R[:, k]); print("%-5s %-40s %7.2f   official hardest 75 s: %7.2f / %7.2f / %7.2f" % ("OVER" if o[k] > q[-1] + 1e-6 else "ok", s, abs(o[k]), abs(q[0]), abs(q[len(q) // 2]), abs(q[-1])))
for q in m:
    x = n[q["i"]]
    if q["flag"] == 2 or q["effort"] > 1.7: print("  bar %d slot %.2f %s %s by %s effort %.1f, %d ms for %.1f radii%s" % (float(x["t"]) // 4, float(x["t"]) % 4 * 4, q["kind"], simai.note_to_simai(x), "LR"[q["hand"]], q["effort"], 1000 * q["avail"], q["d"], " THIRD HAND" if q["flag"] == 2 else ""))
bars = {}
for q in m: x = n[q["i"]]; bars.setdefault(int(float(x["t"]) // 4), []).append(min(q["effort"], 9) > 1)
print("share of moves past the limit, per bar:", " ".join("%d:%d%%" % (b, 100 * np.mean(v)) for b, v in sorted(bars.items())))

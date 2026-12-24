"""python tools/finalcheck.py KEY   what is left to fix by hand: impossible spots, hard moves at seams, tiring stretches, slams, tempo"""
import os, sys, warnings; warnings.filterwarnings("ignore"); os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bankfaults, grid, judge
from autochart import feel, player, rules, simai
k = sys.argv[1]; p = sys.argv[2] if len(sys.argv) > 2 else "data/new/%s.txt" % k; n = judge.load(p); g = grid.load(k); lv = judge.LV[k]
seams = [int(l.split("|")[0]) * 4 for l in open("data/new/%s.src.txt" % k, encoding="utf-8")]
W = lambda t: "%d:%04.1f b%d+%.2f" % ((g.first + g.sec(t)) // 60, (g.first + g.sec(t)) % 60, int(t + 1e-6) // 4, float(t) % 4)
print("==", k, len(n), "notes; last note", W(float(n[-1]["t"])), "last hit bar %.1f of song" % (max(np.nonzero(g.hit > .5)[0]) / 16), "sec error %.4f" % max(abs(x["sec"] - g.sec(x["t"])) for x in n))
for x in rules.check(n):
    if x["sev"] >= (1 if lv < 14.9 else 2): print("  rule", x["rule"], W(n[x["i"]]["t"]), n[x["i"]]["p"])
sim = player.simulate(n)
for m in sorted(sim["moves"], key=lambda m: m["t"]):
    t = float(n[m["i"]]["t"]); s = min((abs(t - q), q) for q in seams)
    if m["effort"] >= (.95 if lv < 14.9 else 1.6) and (s[0] <= 1 or m["effort"] > (1.6 if lv < 14.9 else 9)): print("  hard %.2f %s %s %s%s" % (m["effort"], W(t), n[m["i"]]["p"], "LR"[m["hand"]], " seam" if s[0] <= 1 else ""))
if lv < 14.9: print("\n".join("  " + l.strip() for l in feel.report(n, lv).split("\n") if "TIRING" in l or "plays like" in l or "no light" in l and int(l.split("for ")[1].split()[0]) >= 20))
T = {}
for x in n: T.setdefault(float(x["t"]), []).append(x)
print("  more than two at once:", [W(t) + " " + "/".join(str(x["p"]) for x in v) for t, v in T.items() if len(v) > 2][:12])
r = (sum(1 for v in T.values() for x in v if x.get("br")) + sum(1 for x in n for z in x.get("slides") or [] if z.get("br"))) / (n[-1]["sec"] / 60); print("  breaks a minute %.0f, EX %.0f%%, touch %.0f%%, slides a minute %.0f" % (r, 100 * np.mean([bool(x.get("ex")) for x in n]), 100 * np.mean([x["k"] in ("touch", "thold") for x in n]), sum(len(x.get("slides") or []) for x in n) / (n[-1]["sec"] / 60)))

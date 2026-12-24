"""python tools/barview.py KEY CHART [a-b]   every bar: time, what the song hits (16ths), the notes, and awkward spots in it"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path[:0] = ["tools", "."]
import grid, judge, bankfaults
from collections import defaultdict
from autochart import player
k, p = sys.argv[1:3]; g = grid.load(k); L = open(p, encoding="utf-8").read(); L = (L.split("&inote_5=")[1] if "&inote_5=" in L else L).split("\n"); n = judge.load(p); sim = player.simulate(n); f = defaultdict(list); h = defaultdict(str)
for i, a, w in bankfaults.spots(n, sim):
    if a not in ("crowded end", "tail_soft", "umiyuri"): f[int(float(n[i]["t"]) + 1e-6) // 4].append("%s@%.2f" % (a, float(n[i]["t"]) % 4))
for m in sorted(sim["moves"], key=lambda m: m["t"]): h[int(float(n[m["i"]]["t"]) + 1e-6) // 4] += ("lr" if m["kind"] == "slide" else "LR")[m["hand"]]
a, b = map(int, (sys.argv[3] if len(sys.argv) > 3 else "0-%d" % (len(L) - 1)).split("-"))
for i in range(a, min(b + 1, len(L))):
    v = g.hit[16 * i:16 * i + 16]; print("%3d %5.1f %s  %-88s %s %s" % (i, g.first + g.sec(4 * i), "".join("#" if q > .72 else "+" if q > .42 else "." for q in v), L[i], h[i], " ".join(f[i])))

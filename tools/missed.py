"""python tools/missed.py KEY CHART   bars that skip the song's strong hits, and quick notes the song does not play"""
import sys; sys.path[:0] = ["tools", "."]
import grid, judge
k, p = sys.argv[1:3]; g = grid.load(k); n = judge.load(p); T = {round(float(x["t"]) * 4) for x in n}; S = set()
for x in n:
    for z in x.get("slides") or []: S.add(round((float(x["t"]) + float(z["delay"])) * 4))
for b in range(g.bars):
    h = g.hit[16 * b:16 * b + 16]; m = [s for s in range(16) if h[s] > .72 and 16 * b + s not in T]; q = [s for s in range(1, 16, 2) if 16 * b + s in T and h[s] < .3]; main = [s for s in m if s % 8 == 0]
    if len(m) >= 3 or main or q: print("b%d %s missed %s%s%s" % (b, "".join("#" if v > .72 else "+" if v > .42 else "." for v in h), m, " (a slide starts on %s)" % [s for s in m if 16 * b + s in S] if any(16 * b + s in S for s in m) else "", "  silent quick notes %s" % q if q else ""))

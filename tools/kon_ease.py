"""Make the slides of a chart comfortable without changing a drawing or a beat:  python tools/kon_ease.py IN OUT [--part i/n]

For every spot tools/kon_comfort.py names, try (1) walking the same drawing from another start or the other way round and
(2) other buttons for the plain taps close to it; dropping a tap is allowed at a price.  Stars, touches, holds and rhythm stay."""
import re, sys, os, functools
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import kon_ways as W, kon_comfort as C, bankfaults
from autochart import simai, flow, player
TAP = re.compile(r"^\d[bx]*$")
def cells(l): m = re.match(r"(\{\d+\})(.*)", l); return m[1], [c.split("/") for c in m[2].split(",")[:-1]]
def join(h, q): return h + ",".join("/".join(c) for c in q) + ","


@functools.lru_cache(None)
def cost(win, lo, hi):
    n = sorted(simai.parse_chart("(140)" + "\n".join(win) + "\n{1},\nE")[0], key=flow.key); s = 0.; T = []
    inn = lambda t: lo * 4 - .01 <= t < hi * 4 - .01
    for beam, w in ((1, 1.), (6, .5)):
        sim = player.simulate(n, beam=beam); f = [x for x in C.flags(n, C.follow(n, beam, sim)) if inn(x[0])]; s += w * sum(x[3] for x in f)
        if beam == 1: T = f; s += .5 * sum(w for i, a, w in bankfaults.spots(n, sim) if inn(float(n[i]["t"])) and a not in ("one line", "touch by tap"))
    # taste: no button twice in a row, no a-b-a-b, no three doubles alike
    ev = {}
    for x in n: ev.setdefault(round(float(x["t"]), 3), []).append(str(x["p"]))
    E = [(t, "/".join(sorted(p))) for t, p in sorted(ev.items())]
    for i in range(1, len(E)):
        if not inn(E[i][0]): continue
        a = [e[1] for e in E[max(0, i - 4):i + 1]]; g = E[i][0] - E[i - 1][0]
        if a[-1] == a[-2] and g < 1.1: s += .5
        if len(a) == 5 and a[4] == a[2] == a[0] and a[3] == a[1] and E[i][0] - E[i - 4][0] <= 2.1: s += .4
    return s, tuple((x[0], x[2], x[3]) for x in T)


def ev(B, b, r=2): a = max(0, b - r - 1); return cost(tuple(B[a:b + r + 2]), max(0, b - r) - a, b + r + 1 - a)


def moves(B, b):
    """(price, changed bars) around the named spots of bar b"""
    s, T = ev(B, b); a = max(0, b - 3); hot = [a * 4 + t for t, m, w in T if a * 4 + t < b * 4 + 4 and a * 4 + t >= b * 4]
    if not hot: return
    for l in W.combos(B[b]):
        if l[0]: yield .1 * l[0], {b: l[1]}
    lo, hi = min(hot) - 1.6, max(hot) + 5.1
    for k in (b - 1, b, b + 1):
        if not 0 <= k < 146: continue
        h, q = cells(B[k]); st = 4 / int(h[1:-1])
        for i, c in enumerate(q):
            t = k * 4 + i * st
            if not lo <= t <= hi or not any(-1.6 <= t - x <= 5.1 for x in hot): continue
            for j, z in enumerate(c):
                if not TAP.match(z): continue
                for p in "12345678":
                    if p == z[0] or any(y[:1] == p for y in c): continue
                    d = [list(x) for x in q]; d[i][j] = p + z[1:]; yield .15, {k: join(h, d)}
                d = [list(x) for x in q]; d[i] = [y for y in c if y is not z] or [""]; yield (1.1 if len(c) == 1 else .8), {k: join(h, d)}
            if len(c) == 2 and all(TAP.match(z) for z in c):
                for x, y in ((1, 8), (2, 7), (3, 6), (4, 5), (1, 7), (2, 8), (1, 6), (3, 8), (2, 6), (3, 7), (4, 6), (3, 5)):
                    d = [list(v) for v in q]; m = [c[0][1:], c[1][1:]]; d[i] = ["%d%s" % (x, m[0]), "%d%s" % (y, m[1])]
                    if set(z[0] for z in d[i]) != set(z[0] for z in c): yield .2, {k: join(h, d)}


def ease(B, bars, log):
    paid = 0
    for b in bars:
        for step in range(5):
            now = ev(B, b)[0]; best = None
            for pr, ch in moves(B, b):
                X = B[:]; [X.__setitem__(k, v) for k, v in ch.items()]; v = ev(X, b)[0] + pr
                if v < now - .3 and (best is None or v < best[0]): best = (v, ch)
            if not best: break
            for k, v in best[1].items(): log.append("%3d  %.1f -> %.1f\n      %s\n      %s" % (k, now, best[0], B[k], v)); B[k] = v
    return B


def _job(a): B, r = a; L = []; return r, ease(list(B), r, L), L


if __name__ == "__main__":
    from multiprocessing import Pool
    B = W.bars(sys.argv[1]); N = 146
    for ps in range(2):
        e = list(range(0 if ps == 0 else 6, N, 12)); parts = [list(range(x, min(N, x + 12))) for x in ([0] + e if ps else e)]
        if ps: parts[0] = list(range(0, 6))
        with Pool(10) as p: R = p.map(_job, [(B, r) for r in parts], chunksize=1)
        new = B[:]
        for r, X, L in R:
            for k in range(N):
                if X[k] != B[k] and (new[k] == B[k] or k in r): new[k] = X[k]
            if L: print("\n".join(L))
        B = new; print("== pass", ps + 1, "total %.1f" % sum(x[2] for b in range(0, N, 1) for x in ev(B, b, 0)[1]))
    open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("(140)" + "\n".join(B) + "\n")

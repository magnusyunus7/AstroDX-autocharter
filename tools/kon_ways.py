"""Other ways to walk the same drawing: every start and direction of a slide that leaves exactly the same track on screen.

  python tools/kon_ways.py CHART.txt [a-b]     for each bar: today's comfort score and the best way to walk its shapes
"""
import re, sys, os, math, itertools, functools
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import kon_comfort as C, kon_shape
from autochart import simai, flow
SL = re.compile(r"^(\d)([bx$@]*)((?:(?:pp|qq|[-<>^vpqszw]|V\d)\d)+)(\[[^\]]+\])$"); SEG = re.compile(r"(pp|qq|[-<>^vpqszw]|V\d)(\d)")
TOP = (7, 8, 1, 2)
def segs(a, s):
    o = []; c = a
    for sh, e in SEG.findall(s):
        if sh in "<>": sh = ("CW" if (sh == ">") == (c in TOP) else "CCW")
        elif sh == "-": sh = "L"
        o.append((sh, int(e))); c = int(e)
    return o
def text(a, S):
    o = ""; c = a
    for sh, e in S: o += {"L": "-", "CW": ">" if c in TOP else "<", "CCW": "<" if c in TOP else ">"}.get(sh, sh) + str(e); c = e
    return o
def draw(a, S):
    p = kon_shape.path(a, S); o = []
    for u, v in zip(p, p[1:]):
        k = max(1, int(math.dist(u, v) / .04)); o += [(u[0] + (v[0] - u[0]) * i / k, u[1] + (v[1] - u[1]) * i / k) for i in range(k)]
    return o + [p[-1]]
def same(x, y, e=.07): return all(min(math.dist(p, q) for q in y) < e for p in x) and all(min(math.dist(p, q) for q in x) < e for p in y)
R = {"CW": "CCW", "CCW": "CW", "p": "q", "q": "p", "pp": "qq", "qq": "pp"}
@functools.lru_cache(None)
def ways(tok):
    """[token] every way to walk this slide's drawing, itself first"""
    m = SL.match(tok)
    if not m or "w" in m[3]: return (tok,)
    a = int(m[1]); S = segs(a, m[3]); D = draw(a, S); cand = []
    def rev(a, S): v = [a] + [e for _, e in S]; return v[-1], [(R.get(sh, sh), v[i]) for i, (sh, _) in reversed(list(enumerate(S)))]
    base = [(a, S)]
    if S[-1][1] == a:
        c, q = a, S
        for _ in range(len(S) - 1): c, q = q[0][1], q[1:] + q[:1]; base.append((c, q))
    for c, q in base: cand += [(c, q), rev(c, q)]
    o = [tok]
    for c, q in cand:
        t = "%d%s%s%s" % (c, m[2], text(c, q), m[4])
        try:
            if t not in o and same(D, draw(c, q)): simai.parse_chart("(140){1}%s,\n{1},E" % t, strict=True); o.append(t)
        except Exception: pass
    return tuple(o)


def bars(p): return open(p, encoding="utf-8").read().replace("(140)", "").rstrip("\n").split("\n")
@functools.lru_cache(None)
def score(win, lo, hi):
    """(score, spots) of the bars in the window; only what happens in bars lo..hi of it counts"""
    n = sorted(simai.parse_chart("(140)" + "\n".join(win) + "\n{1},\nE")[0], key=flow.key)
    s = 0; T = []
    for beam, w in ((1, 1.), (6, .5)):
        f = [x for x in C.flags(n, C.follow(n, beam)) if lo * 4 - .01 <= x[0] < hi * 4 - .01]; s += w * sum(x[3] for x in f)
        if beam == 1: T = f
    return s, tuple((x[0], x[2], x[3]) for x in T)
def window(B, b, w=2): a = max(0, b - w); return tuple(B[a:b + w + 2]), b - a
def total(B, b, reach=1): win, k = window(B, b); return score(win, max(0, k - reach), k + reach + 1)
def combos(line):
    m = re.match(r"(\{\d+\})(.*)", line); cells = [c.split("/") for c in m[2].split(",")]; at = [(i, j) for i, c in enumerate(cells) for j, t in enumerate(c) if SL.match(t)]
    for ch in itertools.product(*[ways(cells[i][j]) for i, j in at]):
        q = [list(c) for c in cells]; z = 0
        for (i, j), t in zip(at, ch): z += q[i][j] != t; q[i][j] = t
        if any(len({t[0] if t[0].isdigit() else t for t in c}) < len(c) for c in q if len(c) > 1 and c[0]): continue
        yield z, m[1] + ",".join("/".join(c) for c in q)


if __name__ == "__main__":
    B = bars(sys.argv[1]); a, b = map(int, sys.argv[2].split("-")) if len(sys.argv) > 2 else (0, 145)
    def job(k):
        if "[" not in B[k] or not any(len(ways(t)) > 1 for t in re.split(r"[,/}]", B[k]) if SL.match(t)): return None
        now = total(B, k)[0]; o = []
        for z, l in combos(B[k]):
            if z: X = B[:]; X[k] = l; o.append((total(X, k)[0], z, l))
        return k, now, sorted(o)[:3]
    from multiprocessing.dummy import Pool
    import concurrent.futures as cf
    for k in range(a, b + 1):
        r = job(k)
        if r: print("%3d %.2f  %s" % (k, r[1], B[k])); [print("      %.2f  %s%s" % (s, l, "   <- better" if s < r[1] - .25 else "")) for s, z, l in r[2]]

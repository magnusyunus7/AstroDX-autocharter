"""How comfortable is every slide: getting to the star, the way round, where it ends, and what is too near or too far.

  python tools/kon_comfort.py --ref            the same numbers from popular official charts -> data/kon_comfort_ref.pkl
  python tools/kon_comfort.py CHART.txt [a-b]  every spot of a chart that is past what 97% of theirs do

Slides are followed on their true shape.  Everything is mirrored to a right hand: x > 0 is the hand's own side.
"""
import sys, os, math, json, pickle, warnings
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]; warnings.filterwarnings("ignore")
import numpy as np
import kon_shape
from autochart import player, flow, corpus
REF = "data/kon_comfort_ref.pkl"


def route(a, segs):
    try: p = kon_shape.path(a, segs)
    except Exception: return _old(a, segs)
    d = [0.]
    for u, v in zip(p, p[1:]): d.append(d[-1] + math.dist(u, v))
    return [(x / (d[-1] or 1), q) for x, q in zip(d, p)], d[-1]


_old = player.slide_route
player.slide_route = route


def follow(n, beam=1, sim=None):
    """[(kind, note, hand, t, pos, end t, end pos, at(t) or None, si)] in time order, one row per press and per trace"""
    sim = sim or player.simulate(n, beam=beam); T = {(k["i"], k["kind"], k.get("si", 0)): k for k in sim["tasks"]}; o = []
    for m in sim["moves"]:
        if m["flag"] == 2: continue
        k = T.get((m["i"], m["kind"], m.get("si", 0)))
        if not k: continue
        if k["kind"] == "slide":
            f = [q for q, _ in k["route"]]; x = [p[0] for _, p in k["route"]]; y = [p[1] for _, p in k["route"]]; a, b = k["t0"], k["t1"]
            at = lambda t, f=f, x=x, y=y, a=a, b=b: (float(np.interp((t - a) / (b - a), f, x)), float(np.interp((t - a) / (b - a), f, y)))
            o.append(("slide", m["i"], m["hand"], a, k["pos"], b, k["end_pos"], at, m.get("si", 0), k["len"]))
        else: o.append((k["kind"], m["i"], m["hand"], k["t"], k["pos"], k["end_t"], k["end_pos"], None, 0, 0.))
    return sorted(o, key=lambda r: (r[3], r[0] == "slide"))


def slides(n, F=None):
    """one dict per traced slide"""
    F = F or follow(n); out = []; by = [[r for r in F if r[2] == h] for h in (0, 1)]; press = [r for r in F if r[0] != "slide"]
    for r in F:
        if r[0] != "slide": continue
        _, i, h, a, p, b, e, at, si, L = r; s = 1 if h else -1; sec = n[i]["sec"]; spb = 60 / n[i]["bpm"]
        mine = by[h]; g = dict(i=i, si=si, hand=h, t=float(n[i]["t"]), sec=sec, len=L, speed=L / max(b - a, .02), same=False)
        star = [q for q in mine if q[1] == i and q[0] != "slide"]; g["same"] = bool(star)
        if star:                                              # getting to the star
            pre = [q for q in mine if q[5] < sec - 1e-3 and q[3] < sec - 1e-3]
            if pre: q = max(pre, key=lambda q: q[5]); g["in_d"] = math.dist(q[6], p); g["in_t"] = sec - q[5]
        mid = [q for q in mine if sec + 1e-3 < q[3] < a - 1e-3 and q[1] != i]      # another press between star and slide
        if mid: g["back_d"] = math.dist(mid[-1][6], p); g["back_t"] = a - mid[-1][5]
        P = [at(a + (b - a) * u) for u in np.linspace(0, 1, 33)]; X = np.array([q[0] * s for q in P]); Y = np.array([q[1] for q in P])
        g["far"] = float(-X.min()); g["away"] = float((X < -.25).mean() * (b - a)); g["end_x"] = float(X[-1]); g["end_y"] = float(Y[-1])
        g["first_x"] = float(X[6] - X[0]); g["first_y"] = float(Y[6] - Y[0]); g["start"] = n[i]["p"] if h else 9 - n[i]["p"]
        nx = [q for q in mine if q[3] > b - .03 and not (q[0] == "slide" and q[1] == i)]
        if nx: q = min(nx, key=lambda q: q[3]); g["out_d"] = math.dist(e, q[4]); g["out_t"] = q[3] - b; g["out_i"] = q[1]
        # presses of the other hand while this one is tracing (and as it arrives)
        cr, nr = 0., 9.
        for q in press:
            if q[2] == h or not a - .01 <= q[3] <= b + .02: continue
            z = at(q[3]); w = (q[4][0] - z[0]) * s             # how far the other hand is on this hand's outer side
            cr = max(cr, w); nr = min(nr, math.dist(z, q[4]))
            if w == cr: g["cross_i"] = q[1]
        g["cross"], g["near"] = cr, nr
        out.append(g)
    # two slides at once: hands swapped or bumping
    S = [r for r in F if r[0] == "slide"]
    for x, r in enumerate(S):
        for q in S[x + 1:]:
            lo, hi = max(r[3], q[3]), min(r[5], q[5])
            if r[2] == q[2] or hi - lo < .08: continue
            L, R = (r, q) if r[2] == 0 else (q, r); tt = np.linspace(lo, hi, 24); D = [(L[7](t), R[7](t)) for t in tt]
            sw = max(u[0] - v[0] for u, v in D); nr = min(math.dist(u, v) for u, v in D)
            for g in out:
                if (g["i"], g["si"]) in ((r[1], r[8]), (q[1], q[8])): g["swap"] = max(sw, g.get("swap", -9)); g["bump"] = min(nr, g.get("bump", 9)); g["pair"] = (r[1], q[1])
    return out


def splash(n, F=None):
    """[(kind, seconds, slide note, other note, size)]: things a tracing finger or a neighbour sets off by accident"""
    F = F or follow(n); S = [r for r in F if r[0] == "slide"]; press = [r for r in F if r[0] != "slide"]; o = []
    for r in S:
        _, i, h, a, p, b, e, at, si, L = r; tt = np.linspace(a, b, 49); P = np.array([at(t) for t in tt])
        for q in press:
            j, t = q[1], q[3]
            if j == i or t < a - .25 or t > b + .25: continue
            d = np.hypot(P[:, 0] - q[4][0], P[:, 1] - q[4][1]); ring = q[0] != "touch" and isinstance(n[j]["p"], int); rad = .30 if ring else .27
            hit = np.where(d < rad)[0]
            if len(hit):
                gap = float(np.min(np.abs(tt[hit] - t)))       # the finger runs over that note this close to its moment
                own = q[2] == h and (t >= b - .03 or t <= a + .01)                     # the same hand arriving there on purpose
                if gap < .17 and not own: o.append(("brush tap" if ring else "brush touch", t, i, j, gap))
                now = np.interp(t, tt, np.arange(49)); ah = hit[(hit > now) & (hit < now + 20)]
                if a - .02 < t < b - .05 and q[2] != h and len(ah) and gap >= .17: o.append(("press ahead on the track", t, i, j, float(ah[0] - now) / 48))
    # presses: neighbours pressed by different hands almost together, and one hand sent far in no time
    pr = sorted(press, key=lambda r: r[3])
    for x, r in enumerate(pr):
        for q in pr[x + 1:]:
            dt = q[3] - r[3]
            if dt > .24: break
            tr, tq = not isinstance(n[r[1]]["p"], int), not isinstance(n[q[1]]["p"], int); d = math.dist(r[4], q[4])
            if tr != tq and d < .50 and .004 < dt: o.append(("touch beside tap", q[3], r[1], q[1], dt))
    for h in (0, 1):
        m = [r for r in F if r[2] == h]
        for r, q in zip(m, m[1:]):
            dt = q[3] - r[5]; d = math.dist(r[6], q[4])
            if q[0] != "slide" and r[0] != "slide" and d > .35 and dt > 0: o.append(("jump", q[3], r[1], q[1], d / max(dt, .03)))
    return o


def _load(c): return sorted(c["notes"], key=flow.key)


def _one(c):
    try:
        n = _load(c); F = follow(n); return dict(cid=str(c["cid"]), title=c.get("title"), level=c["level"], min=n[-1]["sec"] / 60, slides=slides(n, F), splash=[(k, round(t, 2), z) for k, t, _, _, z in splash(n, F)],
            shape=[(n[g["i"]]["p"], n[g["i"]]["slides"][g["si"]]["segs"], g["hand"], g["i"]) for g in slides(n, F)])
    except Exception as e: return repr(e)


def ref():
    from multiprocessing import Pool
    A = json.load(open("data/liked.json", encoding="utf-8")); C = [c for c in corpus.load() if (A.get(str(c["cid"])) or {}).get("lev") in ("13", "13+") and A[str(c["cid"])]["liked"] > .5]
    with Pool(10) as p: R = p.map(_one, C, chunksize=2)
    bad = [r for r in R if isinstance(r, str)]; R = [r for r in R if not isinstance(r, str)]; print(len(R), "charts", len(bad), "failed", bad[:2]); pickle.dump(R, open(REF, "wb"))


if __name__ == "__main__":
    if sys.argv[1] == "--ref": ref()


NAME = {"CW": ">", "CCW": "<", "L": "-"}
def shape(x, z): return "%s%s" % (x["p"], "".join("%s%d" % (sh, e) for sh, e in z["segs"]))


# how often popular charts turn this way from this button (as a right hand): the share of the clockwise ring arcs, and of qq loops
CW = {1: .78, 2: .68, 3: .39, 4: .21, 5: .35, 6: .53, 7: .43, 8: .74}; QQ = {1: .13, 2: .49, 3: .69, 4: .76, 5: .62, 6: .45, 7: .32, 8: .19}


def flags(n, F=None, tight=5.0):
    """[(beat, note index, text, weight)] past what is comfortable.  tight = hand speed (radii a second) allowed into a star and out of a
    slide's end: 5 is the middle of the popular charts (one button in an 8th at 140 BPM is 3.6, two buttons 6.6, straight across 9)"""
    F = F or follow(n); o = []; bt = lambda i: float(n[i]["t"]); f = lambda d, t: d / max(t, .03)
    for g in slides(n, F):
        s = "%s(%s)" % (shape(n[g["i"]], n[g["i"]]["slides"][g["si"]]), "LR"[g["hand"]]); add = lambda w, m, i=g["i"]: o.append((bt(i), i, s + " " + m, w))
        if not g["same"]: add(1.0, "is tapped by one hand and traced by the other")
        if "in_d" in g and f(g["in_d"], g["in_t"]) > tight: add(.4 + (f(g["in_d"], g["in_t"]) - tight) / 5, "rushed to the star: %.1f radii in %.2f s" % (g["in_d"], g["in_t"]))
        if "back_d" in g and (f(g["back_d"], g["back_t"]) > 3.6): add(.4 + f(g["back_d"], g["back_t"]) / 9, "hand leaves the star and must come back %.1f in %.2f s" % (g["back_d"], g["back_t"]))
        if g["speed"] > 8 and g["len"] / g["speed"] > .3 or g["speed"] > 12.2: add(.4, "fast trace %.1f/s" % g["speed"])
        if "out_d" in g and f(g["out_d"], g["out_t"]) > tight and g["out_d"] > .5: add(min(2, .4 + (f(g["out_d"], g["out_t"]) - tight) / 5), "rushed away from the end: %.1f in %.2f s to %s" % (g["out_d"], g["out_t"], n[g["out_i"]]["p"]))
        if g["cross"] > .6: add(.3 + .4 * g["cross"], "arms cross by %.1f while the other hand presses %s" % (g["cross"], n[g["cross_i"]]["p"]))
        if g["near"] < .42: add(.5, "other hand presses %.2f from the tracing hand" % g["near"])
        if g.get("swap", 0) > .3: add(.3 + .5 * g["swap"], "twin: hands swap sides by %.1f" % g["swap"])
        if g.get("bump", 9) < .30 and g.get("swap", 0) > -.05: add(.4, "twin: hands meet, %.2f apart" % g["bump"])
        if g["away"] > .3: add(.5 * g["away"], "%.1f s on the other hand's side" % g["away"])
        if g["end_x"] < -.3: add(.15, "ends on the other hand's side")
        sh = n[g["i"]]["slides"][g["si"]]["segs"][0][0]
        if g["hand"] == 0: sh = {"CW": "CCW", "CCW": "CW", "p": "q", "q": "p", "pp": "qq", "qq": "pp"}.get(sh, sh)
        k = {"CW": CW[g["start"]], "CCW": 1 - CW[g["start"]], "qq": QQ[g["start"]], "pp": 1 - QQ[g["start"]]}.get(sh, .5)
        if k < .4: add(1.2 * (.5 - k), "turns the rarer way (%d%%)" % (100 * k))
    for k, t, i, j, z in splash(n, F):
        w = {"brush tap": .8, "brush touch": .8, "press ahead on the track": .4, "touch beside tap": .35}.get(k)
        if k == "jump":
            if z > 7.2: o.append((bt(j), j, "jump %s to %s, %.1f/s" % (n[i]["p"], n[j]["p"], z), min(2, .3 + (z - 7.2) / 6)))
        else: o.append((bt(j), j, "%s: %s over/next to %s (%.2f)" % (k, n[i]["p"], n[j]["p"], z), w))
    return sorted(o)


def load(p):
    from autochart import simai
    t = open(p, encoding="utf-8").read(); t = t.split("&inote_5=")[1].split("\n&")[0] if "&inote_5=" in t else t
    return sorted(simai.parse_chart(t)[0], key=flow.key)


if __name__ == "__main__" and sys.argv[1] != "--ref":
    n = load(sys.argv[1]); a, b = map(int, sys.argv[2].split("-")) if len(sys.argv) > 2 else (0, 999); L = open(sys.argv[1], encoding="utf-8").read().replace("(140)", "").split("\n"); B = {}
    for t, i, m, w in flags(n):
        if a <= t // 4 <= b: B.setdefault(int(t // 4 + 1e-6), []).append((t % 4, m, w))
    for k in sorted(B): print("%3d %s" % (k, L[k])); [print("      %.2f  %s" % q[:2]) for q in B[k]]
    print("total %.1f, %d spots" % (sum(w for v in B.values() for *_, w in v), sum(map(len, B.values()))))

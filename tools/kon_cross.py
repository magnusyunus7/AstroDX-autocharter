"""Where do the two arms cross or bump while a slide is traced?

  python tools/kon_cross.py CHART.txt            lists every slide moment that crosses or bumps
  python tools/kon_cross.py --ref                how often official charts do it

Both hands are followed along the slides (constant speed, 24 samples per trace).  An arm is a
line from the shoulder, below the screen, to the hand.  Every pair is tried with both hand choices and the easier one counts,
so a row means: no way to share these slides avoids it.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from autochart import player
SH = (np.array([-0.75, -1.9]), np.array([0.75, -1.9]))      # shoulders, in screen radii
BUMP = 0.42                                                  # hands closer than this are in each other's way
PAST = 0.25                                                  # left hand further right than the right hand by this much: hands have swapped sides


def _ccw(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def arms_cross(l, r):
    a, b, c, d = SH[0], l, SH[1], r
    return _ccw(a, b, c) * _ccw(a, b, d) < 0 and _ccw(c, d, a) * _ccw(c, d, b) < 0


def traces(n):
    """[(star time, start, end, position(t), note index, slide index, start position)] of every slide"""
    out = []
    for k in player.tasks_of(n):
        if k["kind"] != "slide":
            continue
        f = [q for q, _ in k["route"]]
        x, y = [p[0] for _, p in k["route"]], [p[1] for _, p in k["route"]]
        def at(t, f=f, x=x, y=y, a=k["t0"], b=k["t1"]):
            u = min(1.0, max(0.0, (t - a) / (b - a)))
            return np.array([np.interp(u, f, x), np.interp(u, f, y)])
        out.append({"star": n[k["i"]]["sec"], "a": k["t0"], "b": k["t1"], "at": at, "i": k["i"], "si": k["si"], "p": n[k["i"]]["p"]})
    return out


def look(l, r):
    c = np.array([arms_cross(p, q) for p, q in zip(l, r)])
    d = np.array([np.hypot(*(p - q)) for p, q in zip(l, r)])
    depth = np.array([p[0] - q[0] for p, q in zip(l, r)])
    return float(c.mean()), float(d.min()), float(depth.max())


def rows(n):
    """one row per pair of slides traced together, and per slide with presses of the other hand under it"""
    T = traces(n)
    out = []
    for i, x in enumerate(T):
        for y in T[i + 1:]:
            lo, hi = max(x["a"], y["a"]), min(x["b"], y["b"])
            if hi - lo < 0.08:
                continue
            g = np.linspace(lo, hi, 24)
            p, q = [x["at"](t) for t in g], [y["at"](t) for t in g]
            s = min((look(p, q), look(q, p)), key=lambda v: (v[0], v[2]))
            # hands close only because both leave the same star do not bump: look again after the first quarter
            if x["i"] == y["i"]:
                k = len(g) // 4
                s = min((look(p[k:-k], q[k:-k]), look(q[k:-k], p[k:-k])), key=lambda v: (v[0], v[2]))
            out.append({"t": x["star"], "kind": "twin", "cross": s[0], "near": s[1], "depth": s[2], "what": (x["i"], y["i"]), "dur": hi - lo})
    for x in T:
        for j, m in enumerate(n):
            if j == x["i"]:
                continue
            e = m["sec"] + (float(m["dur"]) * 60 / m["bpm"] if m.get("dur") else 0)
            lo, hi = max(x["a"], m["sec"]), min(x["b"], e)
            if hi < lo + (0 if not m.get("dur") else 0.05) or m["sec"] >= x["b"] - 0.02 or e <= x["a"] + 0.02:
                continue
            g = np.linspace(lo, hi, 12) if m.get("dur") else [m["sec"]]
            P = [np.array(player.pos_of(m["p"])[:2])] * len(g)
            q = [x["at"](t) for t in g]
            s = min((look(P, q), look(q, P)), key=lambda v: (v[0], v[2]))
            out.append({"t": m["sec"], "kind": "under", "cross": s[0], "near": s[1], "depth": s[2], "what": (x["i"], j), "dur": hi - lo})
    # where a slide ends: the hand is still there when the other hand has to press
    H, G = {}, {}
    for m in player.simulate(n)["moves"]:
        (G if m["kind"] == "slide" else H)[(m["i"], m.get("si", 0)) if m["kind"] == "slide" else m["i"]] = m["hand"]
    for x in T:
        h = G.get((x["i"], x["si"]))
        for j, m in enumerate(n):
            if x["b"] - 0.02 <= m["sec"] <= x["b"] + 0.12 and j in H and H[j] != h:
                P, q = [np.array(player.pos_of(m["p"])[:2])], [x["at"](x["b"])]
                s = look(q, P) if h == 0 else look(P, q)
                out.append({"t": m["sec"], "kind": "end", "cross": s[0], "near": s[1], "depth": s[2], "what": (x["i"], j), "dur": 0})
    return out


def text(m):
    if m["k"] != "slide":
        return "%s%s" % (m["p"], "h" if m.get("dur") else "")
    return "%s%s" % (m["p"], "*".join("".join("%s%s" % tuple(g) for g in z["segs"]) + "[%.2g]" % float(z["dur"]) for z in m["slides"]))


if __name__ == "__main__":
    from autochart import corpus, flow, simai
    if sys.argv[1] == "--ref":
        R = {}
        for c in corpus.load():
            if c["level"] not in ("13", "13+", "14"):
                continue
            n = sorted(c["notes"], key=flow.key)
            w = rows(n)
            for k in ("twin", "under"):
                v = [r for r in w if r["kind"] == k]
                R.setdefault((c["level"], k), []).append((len(v), sum(r["cross"] > 0.2 for r in v), sum(r["cross"] > 0.6 for r in v), sum(r["near"] < BUMP for r in v), 60 * len(n) / (n[-1]["sec"] - n[0]["sec"] + 1)))
        for k, v in sorted(R.items()):
            v = np.array(v, float)
            s = v.sum(0)
            print(k, len(v), "charts; moments per chart %.1f; arms crossed over a fifth of the time %.0f%%, most of it %.0f%%, hands bump %.0f%%" % (s[0] / len(v), 100 * s[1] / s[0], 100 * s[2] / s[0], 100 * s[3] / s[0]))
    else:
        t = open(sys.argv[1], encoding="utf-8").read()
        n = sorted(simai.parse_chart(t.split("&inote_5=")[1] if "&inote_5=" in t else t)[0], key=flow.key)
        w = rows(n)
        bad = [r for r in w if r["cross"] > 0.05 or r["near"] < BUMP or r["depth"] > PAST]
        # two stars tapped together that stay side by side (one above the other) all the way: the hands sweep together and never swap
        both = [r for r in bad if r["kind"] == "twin" and r["depth"] < 0.05 and r["cross"] < 0.15 and n[r["what"][0]]["sec"] == n[r["what"][1]]["sec"]]
        bad = [r for r in bad if r not in both]
        for r in both:
            q = float(n[r["what"][0]]["t"])
            print("sweep together, not a crossing: b%d+%.2f nearest %.2f  %s / %s" % (q // 4, q % 4, r["near"], text(n[r["what"][0]]), text(n[r["what"][1]])))
        print("twin %d, notes under a slide %d, presses at a slide's end %d, crossed or bumping %d" % (sum(r["kind"] == "twin" for r in w), sum(r["kind"] == "under" for r in w), sum(r["kind"] == "end" for r in w), len(bad)))
        for r in sorted(bad, key=lambda r: r["t"]):
            x, y = n[r["what"][0]], n[r["what"][1]]
            q = float(n[r["what"][1]]["t"]) if r["kind"] != "twin" else float(x["t"])
            print("b%d+%.2f %-5s crossed %3.0f%% nearest %.2f swapped %.2f  %s / %s" % (q // 4, q % 4, r["kind"], 100 * r["cross"], r["near"], max(0, r["depth"]), text(x), text(y)))

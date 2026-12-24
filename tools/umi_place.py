"""Where do charters put the taps inside an umiyuri (star, tap, next star as the slide starts, tap, ...)?

  python tools/umi_place.py [CHART_maidata.txt] [--from S --to S]     official reference, then the chart's own chains

For every tap between two stars of such a chain, with the stars at most 0.45 s apart and only one note at a time:
  home    ring steps from the tap to the nearest button its own hand touched last (0 = the same button)
  next    ring steps from the tap to the next star
  path    the tap sits on a button the waiting slide starts from, passes or ends on
  side    the tap is on the half of the hand that takes it
From the tenth review (2026-12-16): "i like all the notes and timing, its just the placement, especially the 1 tap that
goes to a different place for the umiyuri pattern ... not intuitive for human eye to follow the movement".
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, flow, player, simai

ring = lambda a, b: min((a - b) % 8, (b - a) % 8)
num = lambda p: int(p) if str(p).isdigit() else None


def links(notes):
    """[(star, taps between, next star, hands)] where the next star is struck within a 16th of the slide's start"""
    n = sorted(notes, key=flow.key)
    T = defaultdict(list)
    for i, x in enumerate(n):
        if not x.get("nohead"):
            T[round(x["sec"], 3)].append(i)
    ts = sorted(T)
    stars = [t for t in ts if any(n[i].get("slides") for i in T[t])]
    H = {}
    for m in player.simulate(n)["moves"]:
        if m["kind"] != "slide":
            H.setdefault(m["i"], m["hand"])
    out = []
    for t in stars:
        a = [i for i in T[t] if n[i].get("slides")][0]
        go = flow._trace(n[a])[0]
        nx = [u for u in stars if u > t + 0.02]
        if not nx or abs(nx[0] - go) > 0.03 or nx[0] - t > 0.5:
            continue
        b = [i for i in T[nx[0]] if n[i].get("slides")][0]
        mid = [u for u in ts if t + 0.02 < u < nx[0] - 0.02]
        out.append((n, T, t, a, mid, nx[0], b, H))
    return out


def rows(notes):
    R = []
    for n, T, t, a, mid, u, b, H in links(notes):
        pa, pb = num(n[a]["p"]), num(n[b]["p"])
        if pa is None or pb is None or not mid:
            continue
        for k, m in enumerate(mid):
            for i in T[m]:
                x = num(n[i]["p"])
                if x is None:
                    continue
                h = H.get(i)
                was = [j for s in sorted(T) if m - 1.5 < s < m - 0.02 for j in T[s] if H.get(j) == h and num(n[j]["p"])]
                home = ring(x, num(n[was[-1]]["p"])) if was else None
                R.append(dict(sec=m, a=pa, x=x, b=pb, home=home, next=ring(x, pb), star=ring(x, pa), same=H.get(a) == h,
                              side=(x <= 4) == (h == 1), seg="".join("%s%s" % z for z in n[a]["slides"][0]["segs"]), pair=len(T[m]) > 1, last=k == len(mid) - 1))
    return R


def show(nm, R):
    if not R:
        return print(nm, "none")
    one = [r for r in R if not r["pair"]]
    c = lambda k, v: 100.0 * sum(v(r[k]) for r in one if r[k] is not None) / max(1, len(one))
    print("%-34s taps %4d | own hand moved 0-1: %3.0f%%  2: %3.0f%%  3-4: %3.0f%% | to the next star 0-1: %3.0f%%  2: %3.0f%%  3-4: %3.0f%% | on its hand's side %3.0f%%" % (
        nm, len(one), c("home", lambda v: v <= 1), c("home", lambda v: v == 2), c("home", lambda v: v >= 3), c("next", lambda v: v <= 1), c("next", lambda v: v == 2), c("next", lambda v: v >= 3), c("side", bool)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("chart", nargs="*"), ap.add_argument("--from", dest="lo", type=float, default=0), ap.add_argument("--to", type=float, default=1e9)
    ap.add_argument("--list", type=int, default=0)
    a = ap.parse_args()
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    A, B, per = [], [], []
    for c in corpus.load():
        if int(c["version"][:2]) < 14 or c["level"] not in ("13", "13+", "14"):
            continue
        r = rows(c["notes"])
        good = lab.get(str(c["cid"]), {}).get("label") == "good"
        (A if good else B).extend(r)
        if good and len(r) >= 8:
            per.append((len(r), c["cid"], c["title"], c["level"]))
    show("well-liked official DX 13-14", A)
    show("other official DX 13-14", B)
    for r in sorted(per, key=lambda r: -r[0])[:a.list]:
        print("   ", *r)
    for p in a.chart:
        d = simai.read_maidata(p)
        n = simai.parse_chart(next(v for k, v in sorted(d.items(), reverse=True) if k.startswith("inote_") and v.strip()))[0]
        R = [r for r in rows(n) if a.lo <= r["sec"] <= a.to]
        show(os.path.basename(os.path.dirname(p)) or p, R)
        if a.lo:
            for r in R:
                print("   ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})

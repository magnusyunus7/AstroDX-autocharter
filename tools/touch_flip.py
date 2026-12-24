"""What if the player takes a touch with the other hand?  In hand-cam plays the simulator's hand is right on about five
touches in six, so a chart should play well either way.  Every touch is given to the other hand, one at a time, and the
next 1.5 s are played on by gut.

  python tools/touch_flip.py CHART_maidata.txt [...]      lists the touches where that makes a move hard
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import flow, player, simai
HARD, AHEAD = 0.62, 1.5


def flips(notes):
    """(number of touches that could be flipped, [(index, hardest move before, after)] of those that get hard)"""
    n = sorted(notes, key=flow.key)
    full = [m for m in player.simulate(n)["moves"] if m["kind"] == "touch"]
    ask, bad = 0, []
    for m in full:
        t = m["t"]
        lo = next(i for i, x in enumerate(n) if x["sec"] >= t - 4.0)
        hi = sum(x["sec"] <= t + AHEAD + 1.0 for x in n)
        sl, i = n[lo:hi], m["i"] - lo
        a = player.simulate(sl)["moves"]
        h = next((q["hand"] for q in a if q["i"] == i and q["kind"] == "touch"), None)
        if h is None:
            continue
        b = player.simulate(sl, force={(i, "touch"): 1 - h})["moves"]
        if next(q["hand"] for q in b if q["i"] == i and q["kind"] == "touch") == h:
            continue                                          # the other hand is holding something: no choice here
        top = lambda mv: max(q["effort"] for q in mv if t - 0.01 <= q["t"] <= t + AHEAD)
        ask += 1
        if top(b) > max(HARD, top(a) + 0.05):
            bad.append((m["i"], top(a), top(b)))
    return ask, bad


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    for p in sys.argv[1:]:
        d = simai.read_maidata(p)
        n = sorted(simai.parse_chart(next(v for k, v in sorted(d.items(), reverse=True) if k.startswith("inote_") and v.strip()))[0], key=flow.key)
        ask, bad = flips(n)
        print("%s: %d touches with a choice, %d get hard with the other hand" % (p, ask, len(bad)))
        for i, a, b in bad:
            print("   song %.2f s  %s  hardest move %.2f, with the other hand %.2f" % (float(d.get("first") or 0) + n[i]["sec"], n[i]["p"], a, b))

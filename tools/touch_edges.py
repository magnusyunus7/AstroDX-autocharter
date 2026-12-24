"""Going into and out of touch notes: how much time do charts leave, and how far is the move?
Entry = a touch whose previous note was not a touch; exit = a tap/hold/slide right after a touch."""
import glob, math, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import transition_study as TS
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def edges(notes):
    """-> list of (kind 'in'/'out', gap beats, gap seconds, distance from the nearest of the last two notes, index)"""
    heads = [(i, n) for i, n in enumerate(notes) if not n.get("nohead")]
    by = defaultdict(list)
    for i, n in heads:
        by[float(n["t"])].append((i, n))
    out, last, prev_t, prev_touch = [], [], None, None
    for t in sorted(by):
        g = by[t]
        is_touch = all(n["k"] in ("touch", "thold") for _, n in g)
        any_touch = any(n["k"] in ("touch", "thold") for _, n in g)
        if prev_t is not None and last:
            spb = 60.0 / g[0][1]["bpm"]
            for i, n in g:
                d = min(math.dist(player.pos_of(n["p"]), xy) for xy in last[-2:])
                if n["k"] in ("touch", "thold") and not prev_touch:
                    out.append(("in", t - prev_t, (t - prev_t) * spb, d, i))
                elif n["k"] not in ("touch", "thold") and prev_touch and not any_touch:
                    out.append(("out", t - prev_t, (t - prev_t) * spb, d, i))
        for _, n in g:
            last.append(player.pos_of(TS.end_of(n)[1]))
        prev_t, prev_touch = t, is_touch
    return out


def show(name, charts):
    E = [e for n in charts for e in edges(n)]
    per = [edges(n) for n in charts]
    print("\n== %s" % name)
    for kind, label in (("in", "into a touch (from tap/hold/slide)"), ("out", "out of a touch (to tap/hold/slide)")):
        v = np.array([(e[1], e[2], e[3]) for e in E if e[0] == kind])
        if not len(v):
            continue
        g, s, d = v[:, 0], v[:, 1], v[:, 2]
        print("%-36s n %6d | gap <=16th %5.1f%%  8th %5.1f%%  up to 1 beat %5.1f%%  longer %5.1f%% | median %.2f s  10%% %.2f s | far (d>1) when <=8th: %5.1f%%   near (d<0.55) when <=8th: %5.1f%%" % (
            label, len(v), 100 * (g <= 0.2501).mean(), 100 * ((g > 0.2501) & (g <= 0.5001)).mean(), 100 * ((g > 0.5001) & (g <= 1.0001)).mean(),
            100 * (g > 1.0001).mean(), np.median(s), np.percentile(s, 10), 100 * (d[g <= 0.5001] > 1.0).mean() if (g <= 0.5001).any() else 0,
            100 * (d[g <= 0.5001] < 0.55).mean() if (g <= 0.5001).any() else 0))
        q = [np.mean([e[1] <= 0.5001 for e in p if e[0] == kind]) for p in per if sum(1 for e in p if e[0] == kind) >= 5]
        if len(q) > 3:
            print("%36s per chart, share within an 8th: 10%% %.2f  median %.2f  90%% %.2f" % ("", np.percentile(q, 10), np.median(q), np.percentile(q, 90)))


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_hands"), "*.pkl")))
    show("well-liked DX charts", TS.good_dx())
    show("generated", [TS.load(f) for f in files])
    if len(sys.argv) > 1:
        return_ = None

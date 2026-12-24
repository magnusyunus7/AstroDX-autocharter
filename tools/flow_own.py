"""After a hand ends up out of place, how long until that same hand has to play again, and how far must it go?
(the other hand may keep playing: this is the 'break' the displaced hand gets) - official vs generated."""
import glob, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import transition_study as TS
sys.stdout.reconfigure(encoding="utf-8")


def study(notes, G):
    sim = player.simulate(notes)
    tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
    pos = [(-0.9, 0.0), (0.9, 0.0)]
    state = [None, None]         # per hand: (class, kind, end time, bpm) of what it did last
    for m in sim["moves"]:
        if m["flag"]:
            continue
        x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
        if x is None:
            continue
        h = m["hand"]
        n = notes[m["i"]]
        if m["kind"] != "slide" and state[h] is not None:
            cls, kind, te, bpm = state[h]
            gap = (m["t"] - te) * bpm / 60.0
            G[(cls, kind)].append((gap, m["d"], m["effort"]))
            G[(cls, "all")].append((gap, m["d"], m["effort"]))
        pos[h] = x["end_pos"]
        ex = pos[h][0] if h else -pos[h][0]          # >0 = on its own side
        crossed = pos[0][0] > pos[1][0] + 0.35
        cls = "far" if ex < -0.6 else "crossed" if crossed else "centre" if ex < 0.25 else "home"
        state[h] = (cls, "slide" if m["kind"] == "slide" else n["k"] if n["k"] != "thold" else "touch", x["end_t"], n["bpm"])


def show(name, charts):
    G = defaultdict(list)
    for n in charts:
        study(n, G)
    print("\n== %s" % name)
    print("%-22s %7s | same hand plays again: %7s %8s %8s %8s | %8s %9s" % ("hand ended", "n", "<=1/4 bt", "<=1/2 bt", ">=1 beat", ">=2 beats", "median d", "effort p90"))
    for kind in ("all", "tap", "hold", "slide", "touch"):
        for cls in ("home", "centre", "far", "crossed"):
            v = np.array(G[(cls, kind)])
            if len(v) < 30:
                continue
            g = v[:, 0]
            print("%-22s %7d | %30.1f%% %7.1f%% %7.1f%% %8.1f%% | %8.2f %9.2f" % ("%s after %s" % (cls, kind), len(v), 100 * (g <= 0.2501).mean(), 100 * (g <= 0.5001).mean(),
                                                                         100 * (g >= 1.0).mean(), 100 * (g >= 2.0).mean(), np.median(v[:, 1]), np.percentile(v[:, 2], 90)))


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_hands"), "*.pkl")))
    show("well-liked DX charts", TS.good_dx())
    show("generated", [TS.load(f) for f in files])

"""The move that follows an unusual hand position: how far, how fast - official vs generated."""
import glob, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import transition_study as TS
from flow_study import awkward
sys.stdout.reconfigure(encoding="utf-8")


def study(notes, G):
    sim = player.simulate(notes)
    tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
    pos = [(-0.9, 0.0), (0.9, 0.0)]
    free = [-9.0, -9.0]
    was = False
    for m in sim["moves"]:
        if m["flag"]:
            continue
        x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
        if x is None:
            continue
        h = m["hand"]
        spb = 60.0 / notes[m["i"]]["bpm"]
        if m["kind"] != "slide":
            gap = (m["t"] - max(free)) / spb            # beats since either hand last finished something
            own = (m["t"] - free[h]) / spb
            # is the hand that moves the one that is out of place?
            mine = (pos[h][0] > 0.6) if h == 0 else (pos[h][0] < -0.6)
            key = ("awk" if was else "norm") + ("_quick" if gap <= 0.5001 else "_slow")
            G[key].append((m["d"], m["effort"], own))
            if was:
                G["awk_by_displaced_hand" if mine else "awk_by_other_hand"].append((m["d"], m["effort"], own))
            # where does the note go relative to the two hands
            tx = x["pos"][0]
            G[("awk" if was else "norm") + "_resolves"].append(not awkward(*(x["end_pos"] if k == h else pos[k] for k in (0, 1))))
        pos[h] = x["end_pos"]
        free[h] = x["end_t"]
        was = awkward(pos[0], pos[1])


def show(name, charts):
    G = defaultdict(list)
    for n in charts:
        study(n, G)
    print("\n== %s" % name)
    print("%-26s %8s %9s %9s %9s %10s %10s" % ("next move when hands are", "n", "far(3+)", "near(<=1)", "median d", "effort p90", "effort p99"))
    for k in ("norm_quick", "awk_quick", "norm_slow", "awk_slow", "awk_by_displaced_hand", "awk_by_other_hand"):
        v = np.array(G[k])
        if len(v) < 5:
            continue
        print("%-26s %8d %8.1f%% %8.1f%% %9.2f %10.2f %10.2f" % (k, len(v), 100 * (v[:, 0] > 1.5).mean(), 100 * (v[:, 0] < 0.9).mean(),
                                                               np.median(v[:, 0]), np.percentile(v[:, 1], 90), np.percentile(v[:, 1], 99)))
    print("next note puts the hands back to normal: after unusual %.1f%%   (stays normal after normal %.1f%%)" % (
        100 * np.mean(G["awk_resolves"]), 100 * np.mean(G["norm_resolves"])))


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_hands"), "*.pkl")))
    show("well-liked DX charts", TS.good_dx())
    show("generated", [TS.load(f) for f in files])

"""What happens after a hand ends up somewhere unusual (far side, or hands crossed)?
Uses the video-calibrated simulator.   python tools/flow_study.py [files]"""
import glob, json, math, os, pickle, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, player, simai
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transition_study as TS


def awkward(L, R):
    """far = a hand on the other side's outer buttons; crossed = left hand to the right of the right hand."""
    far = L[0] > 0.6 or R[0] < -0.6
    crossed = L[0] > R[0] + 0.35
    return far or crossed


def study(notes):
    sim = player.simulate(notes)
    tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
    mv = [m for m in sim["moves"] if m["flag"] == 0]
    S, G = Counter(), defaultdict(list)
    pos = [(-0.9, 0.0), (0.9, 0.0)]
    ev = []                                   # (start time, end time, kind, awkward after, hand)
    for m in mv:
        x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
        if x is None:
            continue
        pos[m["hand"]] = x["end_pos"]
        n = notes[m["i"]]
        ev.append((m["t"], x.get("t1", x["end_t"]) if m["kind"] == "slide" else x["end_t"] + (0.2 if m["kind"] == "hold" else 0.0),
                   m["kind"], awkward(pos[0], pos[1]), m["hand"], 60.0 / n["bpm"], m["effort"], m["d"]))
    starts = sorted(set(round(e[0], 4) for e in ev))
    import bisect
    was = False
    for k, e in enumerate(ev):
        t0, t1, kind, aw, h, spb, eff, d = e
        S["moves"] += 1
        S["awkward_moves"] += aw
        j = bisect.bisect_right(starts, round(t1, 4) + 1e-4)
        j0 = bisect.bisect_right(starts, round(t0, 4) + 1e-4)
        nxt = starts[j] if j < len(starts) else None
        if nxt is None:
            continue
        gap = max(0.0, (nxt - t1) / spb)
        key = ("into_awkward" if (aw and not was) else "stay_awkward" if aw else "normal") + "_" + kind
        G[key].append(gap)
        G["into_awkward" if (aw and not was) else "stay_awkward" if aw else "normal"].append(gap)
        if aw and not was:
            S["episodes"] += 1
            # how long until the hands are back to a normal position
            for e2 in ev[k + 1:]:
                if not e2[3]:
                    G["episode_beats"].append((e2[0] - t0) / spb)
                    break
        was = aw
    dur = (ev[-1][0] - ev[0][0]) if ev else 1.0
    S["minutes"] = dur / 60.0
    return S, G


def collect(charts):
    T, TG = Counter(), defaultdict(list)
    per = []
    for notes in charts:
        S, G = study(notes)
        T.update(S)
        for k, v in G.items():
            TG[k] += v
        per.append((S["awkward_moves"] / max(1, S["moves"]), S["episodes"] / max(1e-9, S["minutes"]),
                    np.mean([g >= 1.0 for g in G["into_awkward"]]) if G["into_awkward"] else np.nan,
                    np.mean([g >= 1.0 for g in G["normal"]]) if G["normal"] else np.nan))
    return T, TG, np.array(per)


def show(name, T, G, per):
    print("\n== %s" % name)
    print("moves in an unusual position: %.1f%%   episodes per minute: %.1f   (per chart 10-50-90%%: %s / %s)" % (
        100 * T["awkward_moves"] / T["moves"], T["episodes"] / T["minutes"],
        np.round(100 * np.nanpercentile(per[:, 0], [10, 50, 90]), 1), np.round(np.nanpercentile(per[:, 1], [10, 50, 90]), 1)))
    print("episode length in beats: median %.2f  p75 %.2f  p90 %.2f" % tuple(np.percentile(G["episode_beats"], [50, 75, 90])))
    print("%-28s %7s %9s %9s %9s %9s" % ("after a move that is...", "n", "next<=8th", "rest>=1", "rest>=2", "median"))
    for k in ("normal", "into_awkward", "stay_awkward", "normal_tap", "into_awkward_tap", "normal_hold", "into_awkward_hold",
              "normal_slide", "into_awkward_slide", "normal_touch", "into_awkward_touch"):
        v = np.array(G[k])
        if len(v) < 5:
            continue
        print("%-28s %7d %8.1f%% %8.1f%% %8.1f%% %9.2f" % (k, len(v), 100 * (v <= 0.5001).mean(), 100 * (v >= 1.0).mean(), 100 * (v >= 2.0).mean(), np.median(v)))


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_hands"), "*.pkl")))
    show("well-liked DX charts", *collect(TS.good_dx()))
    show("generated", *collect([TS.load(f) for f in files]))

"""Where every official chart has something this player (or players online) dislikes: beat, name, weight -> data/bankfaults.pkl"""
import os, pickle, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import numpy as np
from autochart import clear, compact, corpus, flow, player, rules
import kon_cross
CLEAR = {"stacked": .4, "in the way": .12, "umiyuri": .06, "sensor": .25, "pile": .3, "zigzag": .3, "swapped": .25, "crowded end": .05, "held under": .1}
RULE = {"three_hands": 1, "three_hands_touch": .6, "stack": 1, "tail": .5, "outer": .25, "hold_end": .3, "shape": 1, "fast_slide": .5, "deep_pair": .4, "tail_soft": .1, "touch_path": .1}


def spots(n, sim=None):
    """[(note index, name, weight)]"""
    sim = sim or player.simulate(n); T = np.array([x["sec"] for x in n]); at = lambda t: int(min(len(n) - 1, np.searchsorted(T, t - 1e-3))); o = []
    for x in clear.faults(n, sim): o.append((at(x[0]), x[1], CLEAR.get(x[1], .2) * x[2]))
    for x in rules.check(n): o.append((x["i"], x["rule"], RULE.get(x["rule"], .1)))
    for i, c in compact.one_line(n): o.append((i, "one line", .35))
    pr = sorted((n[m["i"]]["sec"], m["hand"], str(n[m["i"]]["p"]), m["i"]) for m in sim["moves"] if m["kind"] != "slide")
    for h in (0, 1):                                    # one hand on its own, many quick presses
        cur = []
        for q in [q for q in pr if q[1] == h] + [(1e9, h, "", 0)]:
            spb = 60 / n[q[3]]["bpm"]
            if cur and q[0] - cur[-1][0] < min(.24, spb * .56): cur.append(q); continue
            if len(cur) >= 7 and len({c[2] for c in cur}) > 1: o.append((cur[0][3], "one hand", .12 * (len(cur) - 5)))
            cur = [q]
    for m in sim["moves"]:
        if m["effort"] >= .95 and m["kind"] != "slide": o.append((m["i"], "hard move", .12 * min(3, m["effort"])))
    touch = [x for x in n if x["k"] in ("touch", "thold")]
    for i, x in enumerate(n):
        if x["k"] in ("touch", "thold"):
            for y in n[max(0, i - 6):i + 7]:
                d = abs(y["sec"] - x["sec"])
                if isinstance(y["p"], int) and d < .24:
                    r = float(np.hypot(*(np.array(player.pos_of(x["p"])[:2]) - np.array(player.pos_of(y["p"])[:2]))))
                    if r < .6: o.append((i, "touch by tap", .15))
                    elif d < .02: o.append((i, "touch with tap", .12))
    for r in kon_cross.rows(n):
        if r["kind"] != "end" and (r["cross"] > .5 or r["depth"] > .6): o.append((r["what"][1], "arms cross", .25))
    return o


def _init():
    global _C
    _C = corpus.load()


def _one(i):
    c = _C[i]; n = sorted(c["notes"], key=flow.key)
    try: return str(c["cid"]), [(float(n[k]["t"]), a, w) for k, a, w in spots(n)]
    except Exception as e: return str(c["cid"]), repr(e)


if __name__ == "__main__":
    from multiprocessing import Pool
    from collections import Counter
    B = pickle.load(open("data/bank.pkl", "rb")); C = corpus.load(); I = [i for i, c in enumerate(C) if str(c["cid"]) in B]
    with Pool(13, _init) as p: r = dict(p.imap_unordered(_one, I, chunksize=4))
    bad = [v for v in r.values() if isinstance(v, str)]; print("failed", len(bad), bad[:2]); r = {k: v for k, v in r.items() if not isinstance(v, str)}
    pickle.dump(r, open("data/bankfaults.pkl", "wb")); q = Counter()
    for v in r.values(): q.update(a for _, a, _ in v)
    print({k: round(v / len(r), 1) for k, v in q.most_common()})

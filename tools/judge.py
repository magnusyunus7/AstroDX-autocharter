"""python tools/judge.py KEY FILE...   level, tiredness, awkward spots and how the chart sits among well-liked charts of its level"""
import json, os, pickle, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import numpy as np
from collections import Counter
import grid, structure, bankfaults
from autochart import difficulty, feel, flow, player, simai
HOLES = []
LV = {"ell": 14.6, "ln": 14.6, "ent": 14.6, "perek": 13.7, "hava": 13.7, "kon": 13.8, "eeee": 13.4, "jeans": 13.7, "lev": 14.0, "girls": 14.3, "nackal": 13.7, "senggol": 15.0, "amba": 13.7, "chlor": 14.0, "jeans14": 14.0, "lev14": 14.0}
NEAR = {"14+": ("14+",), "13": ("13", "13+"), "13+": ("13+",), "14": ("14",), "15": ("14+", "15")}


def load(p):
    t = open(p, encoding="utf-8").read(); t = t.split("&inote_5=")[1].split("\n&")[0] if "&inote_5=" in t else t
    return sorted(simai.parse_chart(t)[0], key=flow.key)


def judge(key, n, full=False):
    g = grid.load(key); lev = grid.LEVEL[key]; sim = player.simulate(n); f = bankfaults.spots(n, sim); A = json.load(open("data/liked.json", encoding="utf-8")); S = pickle.load(open("data/structure.pkl", "rb"))
    ref = [k for k in S if (A.get(k) or {}).get("lev") in NEAR[lev] and A[k]["liked"] > .5]; x = structure.features(n); pc = {}
    for k in x:
        v = np.array([S[r].get(k, np.nan) for r in ref], float); v = v[~np.isnan(v)]
        if len(v) > 20 and v.std() > 1e-9: pc[k] = round(100 * ((v < x[k]).mean() + (v == x[k]).mean() / 2))
    mins = n[-1]["sec"] / 60; h = g.hit; T = sorted({float(q["t"]) for q in n if not q.get("nohead")}); on = [h[int(round(t * 4))] for t in T if abs(t * 4 - round(t * 4)) < .1 and round(t * 4) < len(h)]
    strong = [i for i in range(len(h)) if h[i] > .72]; have = {int(round(t * 4)) for t in T}
    six = [t for t in T if round(t * 4) % 2 and abs(t * 4 - round(t * 4)) < .1 and h[int(round(t * 4))] < .3]
    ends = [float(q['t']) + max([float(q.get('dur') or 0)] + [float(z['delay']) + float(z['dur']) for z in q.get('slides') or []]) for q in n]; hole = 0; e = 0
    for q, w in zip(n, ends):
        if float(q['t']) - e > 2.6 and (h[int(e * 4) + 1:int(float(q['t']) * 4)] > .6).sum() >= 5: hole += 1; HOLES.append(round(e / 4, 2))
        e = max(e, w)
    r = dict(hole=hole, notes=len(n), est=round(difficulty.estimate(n), 2), feels=round(float(feel.plays_like(n)), 2), fault=round(sum(w for *_, w in f) / mins, 2), on=round(float(np.mean(np.array(on) > .42)), 3), cover=round(np.mean([i in have for i in strong]), 3), silent16=len(six),
             odd=sum(v < 4 or v > 96 for v in pc.values()), right=round(np.mean([m["hand"] for m in sim["moves"]]), 3))
    return r, f, pc, x


if __name__ == "__main__":
    key = sys.argv[1]
    for p in sys.argv[2:]:
        n = load(p); r, f, pc, x = judge(key, n); print("%-28s" % os.path.basename(p), r); print("    faults", dict(Counter(a for _, a, _ in f).most_common(9)))
        print("    far from liked charts:", " ".join("%s %d" % (k, v) for k, v in pc.items() if v < 4 or v > 96))

"""python tools/kon_comfort_ref.py   what the popular 13/13+ charts do with slides (reads data/kon_comfort_ref.pkl)"""
import pickle, numpy as np, collections
R = pickle.load(open("data/kon_comfort_ref.pkl", "rb")); S = [dict(g, segs=z[1], p0=z[0]) for r in R for g, z in zip(r["slides"], r["shape"])]
print("slides", len(S), "same hand as star %.2f" % np.mean([g["same"] for g in S]))
def q(name, v): v = np.array(v, float); print("%-34s n %5d  p50 %.2f  p75 %.2f  p90 %.2f  p97 %.2f  p99 %.2f" % (name, len(v), *np.percentile(v, [50, 75, 90, 97, 99])))
q("speed radii/s", [g["speed"] for g in S]); q("speed, trace>.6s", [g["speed"] for g in S if g["len"] / g["speed"] > .6])
q("in speed", [g["in_d"] / max(g["in_t"], .03) for g in S if "in_d" in g]); q("back speed", [g["back_d"] / max(g["back_t"], .03) for g in S if "back_d" in g]); print("star hand used in between %.3f" % np.mean(["back_d" in g for g in S]))
q("out speed", [g["out_d"] / max(g["out_t"], .03) for g in S if "out_d" in g]); q("out speed when <.3 s", [g["out_d"] / max(g["out_t"], .03) for g in S if g.get("out_t", 9) < .3]); print("next press within .25 s %.3f, within .45 s %.3f" % (np.mean([g.get("out_t", 9) < .25 for g in S]), np.mean([g.get("out_t", 9) < .45 for g in S])))
q("out dist when <.25 s", [g["out_d"] for g in S if g.get("out_t", 9) < .25]); q("out dist .25-.45", [g["out_d"] for g in S if .25 <= g.get("out_t", 9) < .45])
q("far side reach", [g["far"] for g in S]); q("time on far side s", [g["away"] for g in S]); q("cross (press during)", [g["cross"] for g in S if g["near"] < 9]); q("near inverse", [-g["near"] for g in S if g["near"] < 9]); q("twin swap", [g["swap"] for g in S if "swap" in g]); q("twin bump inverse", [-g["bump"] for g in S if "bump" in g])
print("end on own side %.2f, middle %.2f, far %.2f" % (np.mean([g["end_x"] > .3 for g in S]), np.mean([abs(g["end_x"]) <= .3 for g in S]), np.mean([g["end_x"] < -.3 for g in S])))
M = {"CW": "CCW", "CCW": "CW", "p": "q", "q": "p", "pp": "qq", "qq": "pp", "s": "z", "z": "s"}
def mir(g): return [(M.get(sh, sh) if g["hand"] == 0 else sh, e if g["hand"] else 9 - e) for sh, e in g["segs"]]
for fam in ("ring", "p/q", "pp/qq", "s/z"):
    T = collections.defaultdict(collections.Counter); I = {"ring": ("CW", "CCW"), "p/q": ("p", "q"), "pp/qq": ("pp", "qq"), "s/z": ("s", "z")}[fam]
    for g in S:
        m = mir(g)
        if len(m) == 1 and m[0][0] in I: T[g["start"]][m[0][0]] += 1
    print(fam, "as a right hand, start button -> turns", {k: dict(T[k]) for k in sorted(T)})
print("closed: start = end, one hand"); T = collections.Counter()
for g in S:
    m = mir(g)
    if m[-1][1] == g["start"]: T["%d" % g["start"] + "".join("%s%d" % z for z in m)] += 1
print(T.most_common(60))
V = collections.Counter(); 
for g in S:
    m = mir(g)
    if len(m) == 1 and m[0][0] in ("-", "v", "w"): V[(g["start"], m[0][1])] += 1
print("straight as right hand", {k: {e: V[(k, e)] for e in range(1, 9) if V[(k, e)]} for k in range(1, 9)})
for k in range(1, 9):
    w = [g for g in S if g["start"] == k]
    if w: print("start", k, "n", len(w), "first move: down %.2f up %.2f | outward %.2f inward %.2f | ends own side %.2f" % (np.mean([g["first_y"] < -.1 for g in w]), np.mean([g["first_y"] > .1 for g in w]), np.mean([g["first_x"] > .1 for g in w]), np.mean([g["first_x"] < -.1 for g in w]), np.mean([g["end_x"] > .3 for g in w])))
P = collections.Counter(k for r in R for k, *_ in r["splash"]); m = sum(r["min"] for r in R); print("per minute", {k: round(v / m, 2) for k, v in P.items()})
for k in P:
    v = [sum(1 for a, *_ in r["splash"] if a == k) / r["min"] for r in R]; q(k + " per minute, charts", v)
q("jump speed", [z for r in R for k, t, z in r["splash"] if k == "jump"]); q("touch beside tap gap", [z for r in R for k, t, z in r["splash"] if k == "touch beside tap"])

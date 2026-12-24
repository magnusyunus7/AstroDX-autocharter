"""What a chart is BUILT like: repetition, contrast, shapes, joins, hands, opening and ending.

    python tools/structure.py            -> data/structure.pkl  {cid: features}   (all DX+STD charts, 12 processes)
    python tools/structure.py study      -> which of them go with charts players like (data/appeal.json)
    structure.features(notes)            -> dict, for one of our own charts
"""
import json, math, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import Counter, defaultdict
import numpy as np
from autochart import player

R8 = lambda x: round(float(x) * 48) / 48


def btn(p):
    if isinstance(p, int): return p
    return int(p[1]) if len(p) > 1 and p[1].isdigit() and p[0] in "ABDE" else 0


def slide_end(x, z): return float(x["t"]) + float(z["delay"]) + float(z["dur"])


def features(notes, hands=True):
    n = sorted(notes, key=lambda x: float(x["t"])); f = {}
    sec = np.array([float(x["sec"]) for x in n]); T = sec[-1] - sec[0]; mins = T / 60
    G = defaultdict(list)
    for x in n: G[R8(x["t"])].append(x)
    ts = sorted(G); tsec = np.array([float(G[t][0]["sec"]) for t in ts]); gap = np.diff(tsec)
    kinds = Counter(x["k"] for x in n); N = len(n)
    S = [(x, z) for x in n for z in x.get("slides") or []]; nS = max(1, len(S))
    f["nps"] = N / T; f["moments"] = len(ts) / T
    f["slides_min"] = len(S) / mins; f["hold_share"] = kinds["hold"] / N; f["touch_share"] = (kinds["touch"] + kinds["thold"]) / N
    f["break_share"] = sum(bool(x.get("brk") or x.get("b") or x.get("break")) for x in n) / N; f["ex_share"] = sum(bool(x.get("ex") or x.get("x")) for x in n) / N
    f["double_share"] = sum(len(v) > 1 for v in G.values()) / len(ts)
    # ---- rhythm
    f["fast_gaps"] = float((gap < .135).mean()); f["mid_gaps"] = float(((gap >= .135) & (gap < .24)).mean()); f["slow_gaps"] = float((gap >= .45).mean())
    r = gap[1:] / np.maximum(gap[:-1], 1e-6); f["rhythm_change"] = float(((r > 1.2) | (r < .83)).mean())
    run = best = 0; runs = []
    for i in range(len(gap)):
        if gap[i] < .135: run += 1
        else:
            if run >= 2: runs.append(run + 1)
            run = 0
    f["bursts_min"] = len(runs) / mins; f["burst_len"] = float(np.mean(runs)) if runs else 0; f["long_bursts_min"] = sum(x >= 9 for x in runs) / mins
    st = lambda t: abs(t - round(t)) < .02; hf = lambda t: abs(t * 2 - round(t * 2)) < .03
    f["dbl_on_beat"] = float(np.mean([st(t) for t in ts if len(G[t]) > 1] or [0])); f["star_on_beat"] = float(np.mean([st(float(x["t"])) for x, _ in S] or [0]))
    e = [slide_end(x, z) for x, z in S]; f["end_on_beat"] = float(np.mean([st(t) for t in e] or [0])); f["end_on_half"] = float(np.mean([hf(t) for t in e] or [0]))
    # ---- bars: what comes back, and how
    bars = defaultdict(list)
    for t in ts: bars[int(t // 4 + 1e-6)].append(t)
    B = sorted(bars); full = [b for b in B if len(bars[b]) >= 2]
    rh = {b: tuple(round((t - 4 * b) * 12) for t in bars[b]) for b in B}
    kd = {b: tuple((round((t - 4 * b) * 12), "".join(sorted(("s" if x.get("slides") else x["k"][0]) for x in G[t]))) for t in bars[b]) for b in B}
    ps = {b: tuple((round((t - 4 * b) * 12), tuple(sorted(btn(x["p"]) for x in G[t])), "".join(sorted(("s" if x.get("slides") else x["k"][0]) for x in G[t]))) for t in bars[b]) for b in B}
    mir = lambda q: tuple((a, tuple(sorted(9 - y if y else 0 for y in b)), c) for a, b, c in q)
    rot = lambda q, k: tuple((a, tuple(sorted((y - 1 + k) % 8 + 1 if y else 0 for y in b)), c) for a, b, c in q)
    for name, tab in (("rhythm", rh), ("figure", kd), ("exact", ps)):
        for k in (1, 2, 4): f["%s_back%d" % (name, k)] = float(np.mean([tab.get(b) == tab.get(b - k) for b in full if b - k in tab] or [0]))
        f["%s_any8" % name] = float(np.mean([any(tab.get(b) == tab.get(b - k) for k in range(1, 9)) for b in full] or [0]))
    f["mirror_any4"] = float(np.mean([any(ps.get(b) == mir(ps[b - k]) and ps.get(b) != ps[b - k] for k in (1, 2, 4) if b - k in ps) for b in full] or [0]))
    f["turned_any4"] = float(np.mean([any(ps.get(b) == rot(ps[b - k], j) or ps.get(b) == rot(mir(ps[b - k]), j) for k in (1, 2, 4) if b - k in ps for j in range(1, 8)) for b in full] or [0]))
    f["rhythm_kinds"] = len({rh[b] for b in full}) / max(1, len(full)); f["figure_kinds"] = len({kd[b] for b in full}) / max(1, len(full))
    # ---- sections of four bars: contrast and motif
    q = defaultdict(list)
    for x in n: q[int(float(x["t"]) // 16)].append(x)
    Q = [q[i] for i in range(min(q), max(q) + 1)]; d4 = np.array([len(v) for v in Q], float)
    f["contrast"] = float(d4.std() / d4.mean()); f["peak4"] = float(np.sort(d4)[-2:].mean() / np.median(d4)); f["calm4"] = float(np.quantile(d4, .15) / np.median(d4))
    f["jump4"] = float(np.abs(np.diff(d4)).mean() / d4.mean())
    sl4 = np.array([sum(len(x.get("slides") or []) for x in v) for v in Q], float); hd4 = np.array([sum(x["k"] == "hold" for x in v) for v in Q], float)
    f["slide_clump"] = float(sl4.std() / max(.3, sl4.mean())); f["hold_clump"] = float(hd4.std() / max(.3, hd4.mean()))
    mix = np.array([[sum(bool(x.get("slides")) for x in v), sum(x["k"] == "hold" for x in v), sum(x["k"] in ("touch", "thold") for x in v), sum(x["k"] == "tap" and not x.get("slides") for x in v)] for v in Q], float) + .3
    mix /= mix.sum(1, keepdims=True); m = np.array([[*mix[i]] for i in range(len(mix))]); f["motif_turn"] = float(np.abs(np.diff(m, axis=0)).sum(1).mean()); f["motif_spread"] = float(m.std(0).sum())
    a = np.arange(sec[0], sec[-1] - 2, .5); w2 = (np.searchsorted(sec, a + 2) - np.searchsorted(sec, a)) / 2.
    f["light2"] = float((w2 <= .55 * np.median(w2)).mean()); f["peak2"] = float(np.quantile(w2, .98) / max(.5, np.median(w2)))
    hi = np.where(w2 >= np.quantile(w2, .92))[0]; f["calm_before_peak"] = float(np.mean([w2[max(0, i - 8):max(1, i - 3)].min() for i in hi]) / max(.5, np.median(w2)))
    third = np.array([((sec >= sec[0] + T * i / 3) & (sec < sec[0] + T * (i + 1) / 3)).sum() for i in range(3)], float); f["last_third"] = float(third[2] / third.mean()); f["first_third"] = float(third[0] / third.mean())
    f["end10"] = float((sec > sec[-1] - 10).sum() / 10 / f["nps"]); f["open10"] = float((sec < sec[0] + 10).sum() / 10 / f["nps"])
    last = [x for x in n if x["sec"] > sec[-1] - .02]; f["end_slide"] = float(any(x.get("slides") for x in last)); f["end_double"] = float(len(last) > 1)
    # ---- shapes
    sh = Counter(); fam = Counter(); L = []; sp = []
    for x, z in S:
        g = z["segs"]; name = "+".join(str(s)[0] if str(s).startswith("V") else str(s) for s, _ in g); sh[name] += 1
        fam["line" if name in ("-", "L") else "arc" if name in ("CW", "CCW", "^", ">", "<") else "multi" if len(g) > 1 else "curve"] += 1
        L.append(float(z["dur"]) * 60 / float(x["bpm"])); sp.append(z)
    f["shape_kinds"] = len(sh); f["shape_even"] = float(-sum(v / nS * math.log(v / nS) for v in sh.values())) if S else 0
    for k in ("line", "arc", "multi", "curve"): f["sl_" + k] = fam[k] / nS
    f["trace_sec"] = float(np.median(L)) if L else 0; f["fast_trace"] = float(np.mean([v < .2 for v in L])) if L else 0; f["long_trace"] = float(np.mean([v > .7 for v in L])) if L else 0
    f["fork"] = float(np.mean([len(x["slides"]) > 1 for x in n if x.get("slides")] or [0])); tw = [t for t in ts if sum(bool(x.get("slides")) for x in G[t]) > 1]
    f["twin_star"] = 2 * len(tw) / nS
    tm = 0
    for t in tw:
        p = [x for x in G[t] if x.get("slides")][:2]
        if btn(p[0]["p"]) + btn(p[1]["p"]) == 9 and p[0]["slides"][0]["segs"][-1][1] + p[1]["slides"][0]["segs"][-1][1] == 9: tm += 1
    f["twin_mirror"] = tm / max(1, len(tw))
    # what happens around a slide: something in the wait, during the trace, right at the end
    wait = dur = conn = near = follow = 0
    for x, z in S:
        t0 = float(x["t"]); a0 = t0 + float(z["delay"]); e0 = slide_end(x, z); E = z["segs"][-1][1]
        wait += any(t0 + .02 < t < a0 - .02 for t in ts); dur += any(a0 + .02 < t < e0 - .02 for t in ts)
        k = min((t for t in ts if t >= e0 - .02), default=None)
        if k is not None and k - e0 <= 1.02:
            ds = [min((btn(y["p"]) - E) % 8, (E - btn(y["p"])) % 8) for y in G[k] if btn(y["p"])]
            if ds: follow += 1; conn += min(ds) == 0; near += min(ds) == 1
    f["tap_in_wait"] = wait / nS; f["tap_in_trace"] = dur / nS; f["end_then_same"] = conn / max(1, follow); f["end_then_next"] = near / max(1, follow); f["end_followed"] = follow / nS
    # ---- where single notes walk
    seq = [(t, btn(G[t][0]["p"])) for t in ts if len(G[t]) == 1 and btn(G[t][0]["p"])]; stp = []
    for (t, a1), (u, b1) in zip(seq, seq[1:]):
        if u - t <= 1.01: d = (b1 - a1 + 4) % 8 - 4; stp.append(d)
    A = np.abs(stp) if stp else np.array([0])
    for k in range(5): f["step%d" % k] = float((A == k).mean())
    f["keep_turning"] = float(np.mean([p * q1 > 0 for p, q1 in zip(stp, stp[1:])] or [0]))
    dd = [abs((btn(v[0]["p"]) - btn(v[1]["p"]) + 4) % 8 - 4) for v in G.values() if len(v) == 2 and btn(v[0]["p"]) and btn(v[1]["p"])]
    f["dbl_mirror"] = float(np.mean([btn(v[0]["p"]) + btn(v[1]["p"]) == 9 for v in G.values() if len(v) == 2] or [0])); f["dbl_near"] = float(np.mean([x <= 1 for x in dd] or [0])); f["dbl_far"] = float(np.mean([x == 4 for x in dd] or [0]))
    if hands:
        s = player.simulate(n); M = player.metrics(n, s)
        for k, v in M.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool): f["h_" + k] = float(v)
    return f


def one(i):
    c = _C[i]
    try: return str(c["cid"]), features(c["notes"])
    except Exception as e: return str(c["cid"]), repr(e)


def init():
    global _C
    from autochart import corpus
    _C = corpus.load()


def build():
    from multiprocessing import Pool
    from autochart import corpus
    n = len(corpus.load())
    with Pool(12, init) as p: r = dict(p.imap_unordered(one, range(n), chunksize=12))
    bad = {k: v for k, v in r.items() if isinstance(v, str)}; print(len(r), "charts,", len(bad), "failed", list(bad.items())[:3])
    pickle.dump({k: v for k, v in r.items() if not isinstance(v, str)}, open("data/structure.pkl", "wb"))


def study(levels=("13", "13+", "14", "14+"), dx=True, key="score"):
    A = json.load(open("data/liked.json", encoding="utf-8")); F = pickle.load(open("data/structure.pkl", "rb"))
    out = {}
    for lev in levels:
        I = [k for k, v in A.items() if v["lev"] == lev and (v["ver"] >= 14 or not dx) and k in F]
        K = sorted(F[I[0]]); X = np.array([[F[k].get(j, 0) for j in K] for k in I], float); y = np.array([A[k][key] for k in I], float); Z = np.array([[1, A[k]["ds"], A[k]["fit"] - A[k]["ds"], F[k]["nps"]] for k in I])
        rk = lambda v: np.argsort(np.argsort(v)).astype(float); res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        ry = res(rk(y)); ry /= ry.std(); n = len(I)
        for j, name in enumerate(K):
            v = X[:, j]
            if v.std() < 1e-9: continue
            rx = res(rk(v)); rx /= rx.std() + 1e-9; c = float((rx * ry).mean()); hi = y >= np.quantile(y, .75); lo = y <= np.quantile(y, .25)
            out.setdefault(name, {})[lev] = (c, c * math.sqrt(n), float(np.median(v[hi])), float(np.median(v[lo])), n)
    return out


if __name__ == "__main__":
    if "study" in sys.argv:
        o = study(); tot = {k: sum(x[1] * 1 for x in v.values()) / math.sqrt(len(v)) for k, v in o.items()}
        for k in sorted(tot, key=lambda k: -abs(tot[k]))[:45]: print("%-22s z %+5.1f  " % (k, tot[k]) + "  ".join("%s %+.2f (%.2f / %.2f)" % (l, x[0], x[2], x[3]) for l, x in o[k].items()))
    else: build()

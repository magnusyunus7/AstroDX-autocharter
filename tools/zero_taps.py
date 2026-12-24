"""python tools/zero_taps.py [LEVELS=14+,14] [MIN MAX bpm]   official fast charts ranked by how tap- and trill-heavy they are

One line a chart: notes, slides, taps a second, share of steps that are 16ths / 32nds (by real time at 185-215 BPM), and how many
16th trills (a b a b, 4 presses or more), walking trills, stairs (one way round, 4 or more), 8th trills, 16th pairs/doubles."""
import sys, os, pickle, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractions import Fraction as Fr


def rows(n):
    """press moments: (beat, [buttons])"""
    d = collections.defaultdict(list)
    for x in n:
        if x["k"] in ("tap", "hold", "slide") and str(x["p"]).isdigit(): d[Fr(x["t"])].append(int(x["p"]))
    return sorted(d.items())


def runs(R, step):
    """stretches of single presses exactly `step` beats apart"""
    out = []; cur = []
    for t, p in R:
        if len(p) == 1 and cur and t - cur[-1][0] == step: cur.append((t, p[0]))
        else:
            if len(cur) >= 4: out.append(cur)
            cur = [(t, p[0])] if len(p) == 1 else []
    if len(cur) >= 4: out.append(cur)
    return out


def kinds(run):
    """split a run in trills (abab), walking trills (abab with both feet moving), stairs"""
    P = [p for _, p in run]; c = collections.Counter(); i = 0
    while i + 3 < len(P):
        j = i + 2
        while j < len(P) and P[j] == P[j - 2] and P[j] != P[j - 1]: j += 1
        if j - i >= 4: c["trill"] += 1; c["trill_n"] += j - i; i = j - 1; continue
        d = [(P[k + 1] - P[k]) % 8 for k in range(i, len(P) - 1)]; j = 0
        while j < len(d) and d[j] == d[0] and d[0] in (1, 7): j += 1
        if j >= 3: c["stair"] += 1; c["stair_n"] += j + 1; i += j; continue
        i += 1
    return c


if __name__ == "__main__":
    L = (sys.argv[1] if len(sys.argv) > 1 else "14+,14").split(","); lo, hi = map(float, sys.argv[2:4]) if len(sys.argv) > 3 else (185, 215)
    C = pickle.load(open("data/corpus.pkl", "rb")); A = json.load(open("data/liked.json", encoding="utf-8")); O = []
    for c in C:
        if c["level"] not in L: continue
        n = c["notes"]; b = collections.Counter(round(x["bpm"]) for x in n); m, k = b.most_common(1)[0]; f = 1
        if m * 2 >= lo and m * 2 <= hi: f = 2
        elif not lo <= m <= hi: continue
        if k < .6 * len(n): continue
        s16 = Fr(1, 4 // f if f == 1 else 8); s16 = Fr(1, 4) if f == 1 else Fr(1, 8)
        R = rows(n); g = [R[i + 1][0] - R[i][0] for i in range(len(R) - 1)]; r16 = runs(R, s16); r32 = runs(R, s16 / 2); r8 = runs(R, s16 * 2); q = collections.Counter(); e = collections.Counter()
        for r in r16: q += kinds(r)
        for r in r8: e += kinds(r)
        sec = n[-1]["sec"] - n[0]["sec"]; sl = sum(len(x.get("slides") or []) for x in n); tp = sum(x["k"] in ("tap", "hold") for x in n); a = A.get(str(c["cid"])) or {}
        O.append(dict(cid=c["cid"], title=c["title"][:26], ds=a.get("ds") or 0, bpm=m, notes=len(n), slides=sl, taps=tp / sec, s16=sum(x == s16 for x in g) / len(g), s8=sum(x == s16 * 2 for x in g) / len(g), s32=sum(x == s16 / 2 for x in g), r16=len(r16), long16=max([len(r) for r in r16] or [0]), trill=q["trill"], trn=q["trill_n"], stair=q["stair"], tr8=e["trill"], tr8n=e["trill_n"], dbl=sum(len(p) > 1 for _, p in R) / len(R), like=a.get("score") or 0, who=c["charter"][:14]))
    O.sort(key=lambda r: -(r["taps"] + 6 * r["s16"] - r["slides"] / 60))
    print("cid title ds bpm notes slides taps/s 16ths 8ths 32nds runs16 longest trills(presses) stairs trill8(presses) doubles liked charter")
    for r in O: print(r["cid"], r["title"], r["ds"], r["bpm"], r["notes"], r["slides"], "%.2f" % r["taps"], "%.0f%%" % (100 * r["s16"]), "%.0f%%" % (100 * r["s8"]), r["s32"], r["r16"], r["long16"], "%d(%d)" % (r["trill"], r["trn"]), r["stair"], "%d(%d)" % (r["tr8"], r["tr8n"]), "%.2f" % r["dbl"], "%.2f" % r["like"], r["who"], sep=" | ")

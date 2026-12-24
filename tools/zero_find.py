"""python tools/zero_find.py RHYTHM [n] [slides=0-2] [lev=14+,14]   official bars (185-215 BPM) that press exactly on these 16ths

RHYTHM: 16 signs, x = press, X = pair, . = nothing, ? = anything (e.g. "X.x.X.x.X.x.X.X."). Lower case x also matches a pair with 'loose'.
A bar may start on beat 1 or 3 of the original. Slides count where the star is tapped. Sorted by how liked the chart is, 14+ first."""
import sys, os, pickle, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractions import Fraction as Fr
from autochart import simai
C = None


def load():
    global C
    if C is None:
        P = pickle.load(open("data/corpus.pkl", "rb")); A = json.load(open("data/liked.json", encoding="utf-8")); C = []
        for c in P:
            if c["level"] in ("14", "14+") and 183 <= collections.Counter(round(x["bpm"]) for x in c["notes"]).most_common(1)[0][0] <= 216: C.append((c, (A.get(str(c["cid"])) or {}).get("score") or -.5))
    return C


def text(n, a, bars=1):
    m = [dict(x, t=Fr(x["t"]) - a) for x in n if a <= Fr(x["t"]) < a + 4 * bars]; bpm = m[0]["bpm"]
    return " ".join(z.replace("(%g)" % bpm, "") for z in simai.write_chart(m, bpm).replace("\r", "").split("\n") if z.strip() and z.strip() != "E")


def grid():
    """every chart as one string a 16th: '.', 'x', 'X', '#' (three or more), '!' (something off the 16ths or a touch)"""
    global G
    if G is None:
        G = []
        for c, like in load():
            d = collections.defaultdict(list); bad = set()
            for x in c["notes"]:
                q = Fr(x["t"]) * 4
                if q.denominator != 1 or x["k"] == "touch": bad.add(int(q))
                else: d[int(q)].append(x)
            m = max(list(d) + [0]) + 1; g = ["!" if i in bad else ".xX#"[min(3, len(d.get(i, ())))] for i in range(m)]; G.append((c, like, d, "".join(g)))
    return G


G = None


def find(pat, loose=False, lo=0, hi=9, lev=("14+", "14")):
    import re
    r = re.compile("(?=" + "".join({"?": "[.xX]", ".": "\\.", "x": "[xX]" if loose else "x", "X": "X"}[p] for p in pat) + ")"); out = []
    for c, like, d, g in grid():
        if c["level"] not in lev: continue
        for m in r.finditer(g):
            a = m.start()
            if a % 8: continue
            s = sum(len(x.get("slides") or []) for i in range(a, a + len(pat)) for x in d.get(i, ()))
            if lo <= s <= hi: out.append((c["level"] == "14+", like, c["cid"], c["title"][:22], c["level"], a / 16, s, c["notes"], a))
    out.sort(key=lambda r: (-r[1] - .6 * r[0])); return out


if __name__ == "__main__":
    lo, hi, lev, k = 0, 9, ("14+", "14"), 12; loose = "loose" in sys.argv; P = []
    for a in sys.argv[1:]:
        if a.startswith("slides="): lo, hi = map(int, a[7:].split("-"))
        elif a.startswith("lev="): lev = a[4:].split(",")
        elif a.isdigit(): k = int(a)
        elif a != "loose": P.append(a)
    for p in P:
        r = find(p, loose, lo, hi, lev); print("\n##", p, len(r), "bars"); seen = collections.Counter()
        for x in r:
            seen[x[2]] += 1
            if seen[x[2]] <= 2 and k > 0: print("%5s %-22s %-3s b%-5g s%d  %s" % (x[2], x[3], x[4], x[5], x[6], text(x[7], Fr(x[8], 4), len(p) // 16))); k -= 1
        k = 12

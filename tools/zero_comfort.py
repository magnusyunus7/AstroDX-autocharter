"""Comfort of a ~200 BPM level 14 chart, measured the same way on official 14 / 14+ charts of 185-215 BPM.

  python tools/zero_comfort.py --ref             -> data/zero_comfort_ref.pkl (flags a minute of each kind, per chart)
  python tools/zero_comfort.py CHART.txt [a-b]   each kind a minute beside theirs, then the spots worse than their usual ones
"""
import sys, os, re, pickle, collections, warnings
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]; warnings.filterwarnings("ignore")
import kon_comfort as kc
from autochart import corpus
REF = "data/zero_comfort_ref.pkl"
KINDS = [("rushed to the star", "hand rushed to the star"), ("rushed away", "rushed off the end"), ("hand leaves the star", "leaves the star and comes back"), ("traced by the other", "star tapped by one hand, traced by the other"), ("arms cross", "arms cross"), ("other hand presses", "other hand on the tracing hand"), ("swap sides", "twin: hands swap"), ("hands meet", "twin: hands meet"), ("other hand's side", "on the other hand's side"), ("fast trace", "fast trace"), ("rarer way", "turns the rarer way"), ("brush", "finger brushes a note"), ("on the track", "press on the track ahead"), ("touch beside", "touch beside a tap"), ("jump", "one-hand jump")]
def kind(m): return next((b for a, b in KINDS if a in m), "other")
def size(m):
    x = re.search(r"([\d.]+)/s", m)
    if x: return float(x.group(1))
    x = re.search(r"([\d.]+) (?:radii )?in ([\d.]+) s", m)
    return float(x.group(1)) / max(float(x.group(2)), .03) if x else float((re.findall(r"by ([\d.]+)", m) or [0])[0])
def one(c):
    try:
        n = kc._load(c); f = kc.flags(n); return dict(cid=c["cid"], title=c["title"], min=n[-1]["sec"] / 60, k=collections.Counter(kind(m) for _, _, m, _ in f), w=sum(w for *_, w in f), s=[(kind(m), size(m)) for _, _, m, _ in f])
    except Exception as e: return repr(e)
def ref():
    from multiprocessing import Pool
    C = [c for c in corpus.load() if c["level"] in ("14", "14+") and c["diff"] >= 4 and sum(185 <= x["bpm"] <= 215 for x in c["notes"]) > .8 * len(c["notes"])]
    with Pool(8) as p: R = p.map(one, C, chunksize=2)
    bad = [r for r in R if isinstance(r, str)]; R = [r for r in R if not isinstance(r, str)]; print(len(R), "charts,", len(bad), "failed", bad[:2]); pickle.dump(R, open(REF, "wb"))
def pct(v, q): v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
if __name__ == "__main__":
    if sys.argv[1] == "--ref": ref(); sys.exit()
    R = pickle.load(open(REF, "rb")); n = kc.load(sys.argv[1]); a, b = map(int, sys.argv[2].split("-")) if len(sys.argv) > 2 else (0, 999)
    F = kc.flags(n); mn = n[-1]["sec"] / 60; c = collections.Counter(kind(m) for _, _, m, _ in F); lim = {}
    print("%d official charts of this tempo; flags a minute" % len(R))
    for _, k in KINDS:
        v = [r["k"][k] / r["min"] for r in R]; s = [z for r in R for q, z in r["s"] if q == k and z]; lim[k] = pct(s, .75) if s else 9e9
        print("  %-5s %-46s %5.1f   theirs %5.1f / %5.1f / %5.1f   usual size up to %.1f" % ("MORE" if c[k] / mn > pct(v, .75) else "ok", k, c[k] / mn, pct(v, .25), pct(v, .5), pct(v, .75), lim[k] if s else 0))
    v = [r["w"] / r["min"] for r in R]; print("  weight a minute %.1f   theirs %.1f / %.1f / %.1f" % (sum(w for *_, w in F) / mn, pct(v, .25), pct(v, .5), pct(v, .75)))
    L = open(sys.argv[1], encoding="utf-8").read().replace("(200)", "").split("\n"); B = {}
    for t, i, m, w in F:
        k = kind(m)
        if k in ("fast trace", "on the other hand's side") or k in ("rushed off the end", "one-hand jump", "hand rushed to the star") and size(m) <= lim[k] + .05: continue
        if a <= t // 4 <= b: B.setdefault(int(t // 4 + 1e-6), []).append((float(t % 4), m))
    for k in sorted(B): print("%3d %s" % (k, L[k])); [print("      %.2f  %s" % q) for q in B[k]]

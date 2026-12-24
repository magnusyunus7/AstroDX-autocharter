"""crazy_fit.py TRACK FIRST BPM BARS : which hard passage of the 14.9 / 15.0 charts sits on each bar of this song.

Every window of every chart (starting on any of its beats) is laid on every bar of the song, r source beats to one beat here
(r = 1, 1.5, 2, 0.5, 0.75) as long as the real speed stays within 0.72 to 1.2 of the original.
  fit    notes on what the song hits (beat.Song.hit), a sweep counts by its first and last note; loud hits left empty cost
  crazy  notes + 1.5 x traces + 0.8 x fast gaps + effort per second in the source, as a share of the hardest of all
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pickle
from crazy import C, IDS, rate
from autochart import beat, simai, player
def windows(L, bpm):
    for i in IDS:
        n = sorted(C[i]["notes"], key=lambda x: (x["t"], str(x["p"]))); t = np.array([float(x["t"]) for x in n]); B = np.array([x["bpm"] for x in n]); S = np.array([x["sec"] for x in n])
        mv = player.simulate(n)["moves"]; ef = np.zeros(len(n))
        for q in mv: ef[q["i"]] += min(q["effort"], 2.5)
        for r in (1, 1.5, 2, .5, .75):
            for a in range(int(t[0]), int(t[-1] - L * r * 4) + 1):
                j = np.where((t >= a - .01) & (t < a + L * 4 * r - .01))[0]
                if len(j) < 4 * L or np.ptp(B[j]) > 2: continue
                v = bpm * r / B[j[0]]
                if not .72 <= v <= 1.2: continue
                yield i, a, r, v, [((t[k] - a) / r, n[k]) for k in j], ef[j].sum()
def score(z, hits, L):
    g = {}
    for u, x in z: g.setdefault(round(u * 48), []).append(x)
    s = sorted(g); ok = w = 0
    for q, p in enumerate(s):
        near = [abs(p - o) for o in s[max(0, q - 1):q] + s[q + 1:q + 2]]
        inner = len(near) == 2 and max(near) < 11        # in the middle of a sweep: the sweep's ends count
        if inner: continue
        W = 1.6 if len(g[p]) > 1 or any(x["k"] == "slide" or x.get("br") for x in g[p]) else 1
        h = hits(p / 48); ok += W * (min(h, 1.1) - .45) * (1 if p % 12 == 0 else .4) - (.35 * W if p % 12 else 0); w += W
    miss = sum(max(0, hits(k / 4) - .75) for k in range(16 * L) if not any(abs(k * 12 - p) < 7 for p in s))
    return ok / max(w, 1) - 1.2 * miss / (4 * L)
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tr, first, bpm, bars = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); so = beat.Song(tr, first, bpm)
    H = {k: so.hit(k / 48) for k in range(-12, (bars + 2) * 192)}
    for L in (1, 2):
        W = list(windows(L, bpm)); K = []
        for i, a, r, v, z, e in W:
            sl = sum(len(x.get("slides") or []) for _, x in z); u = np.unique([round(q * 48) for q, _ in z]); fast = int((np.diff(u) < 11).sum())
            K.append((len(z) + 1.5 * sl + .8 * fast + e) / (L * 4 * 60 / bpm))
        K = np.array(K); K = np.argsort(np.argsort(K)) / len(K)
        print("== %d-bar windows: %d" % (L, len(W)))
        for b in range(0, bars, L) if L == 2 else range(bars):
            b0 = b + 1 if L == 2 else b; R = []
            for k, (i, a, r, v, z, e) in enumerate(W):
                if K[k] < .6: continue
                R.append((score(z, lambda q: H.get(b0 * 192 + round(q * 48), 0), L) + .55 * K[k], K[k], i, a, r, v, len(z), sum(len(x.get("slides") or []) for _, x in z)))
            R.sort(key=lambda q: -q[0]); pick = []
            for q in R:
                if all(not (q[2] == p[2] and abs(q[3] - p[3]) < 8) for p in pick) and sum(p[2] == q[2] for p in pick) < 2: pick.append(q)
                if len(pick) == 9: break
            print("bar %2d: " % b0 + "  ".join("%d@%d.%d r%g v%.2f n%d s%d c%.2f =%.2f" % (p[2], p[3] // 4, p[3] % 4, p[4], p[5], p[6], p[7], p[1], p[0]) for p in pick))

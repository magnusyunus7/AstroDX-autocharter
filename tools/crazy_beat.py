"""crazy_beat.py BAR LEN [MINRANK] : passages of the 14.9/15.0 charts whose accents fall exactly on the song's hits in that spot (Senggol, 130 BPM).
   match = correlation between the weight of the notes and the strength of the song per 16th; cover = loud hits that get a note; idle = onsets on quiet 16ths"""
import sys; a0 = sys.argv[1:]; sys.argv = ["x"]; sys.path.insert(0, "tools"); sys.path.insert(0, "."); import numpy as np, pickle
from crazy import C, IDS, simai
from autochart import player
S = pickle.load(open("data/beat_Senggol Bacok Rewel Cipok.pkl", "rb")); BPM = 130
b0, L = int(a0[0]), float(a0[1]); mr = float(a0[2]) if len(a0) > 2 else .55; N = int(L * 16)
h = np.array([S.hit(b0 * 4 + k / 4) for k in range(N)]); loud = h >= .58; quiet = h < .36
W = []
for i in IDS:
    n = sorted(C[i]["notes"], key=lambda x: (x["t"], str(x["p"]))); t = np.array([float(x["t"]) for x in n]); B = np.array([x["bpm"] for x in n])
    ef = np.zeros(len(n))
    for q in player.simulate(n)["moves"]: ef[q["i"]] += min(q["effort"], 2.5)
    for r in (1, 1.5, 2, .75):
        for s in np.arange(int(t[0]), t[-1] - L * 4 * r, .5 if r < 2 else 1):
            j = np.where((t >= s - .01) & (t < s + L * 4 * r - .01))[0]
            if len(j) < 7 * L or np.ptp(B[j]) > 2: continue
            v = BPM * r / B[j[0]]
            if not .8 <= v <= 1.25: continue
            w = np.zeros(N); off = 0; on = {}
            for k in j: on.setdefault(round((t[k] - s) / r * 4, 3), []).append(n[k])
            ks = sorted(on)
            for q, u in enumerate(ks):
                g = sum(1 + .6 * bool(x.get("br")) + .6 * (x["k"] == "slide") for x in on[u]); near = (ks[q] - ks[q - 1] if q else 9, ks[q + 1] - u if q + 1 < len(ks) else 9)
                if min(near) < .8 and near[0] < .8: g *= .25                     # inside a sweep: its first note carries the weight
                z = round(u)
                if abs(u - z) < .2 and z < N: w[z] = max(w[z], g)
                elif near[0] >= .8: off += 1
            sl = sum(len(x.get("slides") or []) for k in j for x in [n[k]]); fast = int((np.diff(ks) < .8).sum())
            c = (len(j) + 1.5 * sl + .8 * fast + ef[j].sum()) / (L * 4 * 60 / BPM)
            if w.std() == 0: continue
            W.append((np.corrcoef(w, h)[0, 1], (w[loud] > 0).mean(), ((w > 0) & quiet).sum() / max(1, (w > 0).sum()), off, c, i, s, r, v, len(j), sl, j))
R = np.argsort(np.argsort([x[4] for x in W])) / len(W); K = sorted(((x[0] + .8 * x[1] - .7 * x[2] - .12 * x[3] + .35 * R[q], R[q], x) for q, x in enumerate(W) if R[q] >= mr), key=lambda x: -x[0]); out = []
for sc, rk, x in K:
    if any(x[5] == y[5] and abs(x[6] - y[6]) < 6 for y in out): continue
    out.append(x); i, s, r = x[5:8]; n = sorted(C[i]["notes"], key=lambda q: (q["t"], str(q["p"]))); on = {}
    for k in x[-1]: on.setdefault(round((float(n[k]["t"]) - s) / r * 4, 2), []).append(simai.note_to_simai(n[k]))
    print("%.2f match %.2f cover %.2f idle %.2f off %d hard %.2f | %d %s d%d b%d.%g %.1fs r%g v%.2f %dn %ds" % (sc, x[0], x[1], x[2], x[3], rk, i, C[i]["title"], C[i]["diff"], s // 4, s % 4, n[x[-1][0]]["sec"], r, x[8], x[9], x[10]))
    print("     " + "  ".join("%g:%s" % (u, "/".join(on[u])) for u in sorted(on)))
    if len(out) == int(a0[3] if len(a0) > 3 else 12): break

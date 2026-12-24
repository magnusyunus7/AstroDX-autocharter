"""Every point the player lost, on the note that cost it.  For 1280x880 AstroDX recordings with the falling counter.

  python tools/loss_map.py RECORDING.mp4 PLAYED_maidata.txt LAG [NEWER_maidata.txt]

LAG: video seconds minus chart seconds.  The counter in the middle is read in every frame; the note is the one whose
button shows the magenta (GREAT) or green (GOOD) ring just before the counter falls.  With a newer chart it also says
whether the notes around that spot are still the same.  One unit = 100 / (taps + 2 holds + 3 slides + 5 breaks):
0.2 GREAT tap, 0.5 GOOD tap, 1 missed tap.  Marks under about 0.3 mean the note is a guess.  Once the counter has
passed the border it disappears: use tools/judge_marks.py from there on.
The digit shapes are data/counter_digits.npz, cut from the recording of 2026-12-16.
"""
import os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, flow, player, simai

CX, CY, R = 642, 442, 335


def digits(g):
    X = g.astype(int)
    m = ((X[..., 2] > 150) & (X[..., 1] > 70) & (X[..., 1] < 150) & (X[..., 0] < 70)).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    out = sorted(((*st[j][:4], cv2.resize((l[st[j][1]:st[j][1] + st[j][3], st[j][0]:st[j][0] + st[j][2]] == j).astype(np.float32), (16, 24)).ravel())
                  for j in range(1, n) if st[j][4] > 60), key=lambda q: q[0])
    big = [q for q in out if 27 <= q[3] <= 33 and 14 <= q[2] <= 32 and 8 <= q[0] <= 45]
    small = [q for q in out if big and 21 <= q[3] <= 26 and 8 <= q[2] <= 26 and q[0] > big[0][0] + 30][:4]
    return [q[4] for q in [big[0]] + small] if len(small) == 4 else []


def read(path):
    z = np.load(os.path.join(corpus.DATA, "counter_digits.npz"))
    A, B = z["shape"], z["digit"]
    yy, xx = np.mgrid[0:880, 0:1280]
    M = []
    for k in range(1, 9):
        a = np.radians(45 * k - 22.5)
        d = np.hypot(xx - (CX + R * np.sin(a)), yy - (CY - R * np.cos(a)))
        M.append((d > 22) & (d < 40))
    c, T, V, N = cv2.VideoCapture(path), [], [], []
    while True:
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, f = c.read()
        if not ok:
            break
        h = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        ok2 = (h[..., 1] > 110) & (h[..., 2] > 70)
        g, b = ok2 & (h[..., 0] >= 146) & (h[..., 0] <= 164), ok2 & (h[..., 0] >= 45) & (h[..., 0] <= 80)
        V.append([(g[m].mean(), b[m].mean()) for m in M])
        w, worst = "", 0.0
        for q in digits(f[410:475, 530:750]):
            d = ((A - q) ** 2).mean(1)
            w += str(int(B[d.argmin()]))
            worst = max(worst, float(d.min()))
        T.append(t), N.append(int(w) / 1e4 if len(w) == 5 and worst < 0.16 else None)
    return np.array(T), np.array(V), N


def load(p):
    d = simai.read_maidata(p)
    return sorted(simai.parse_chart(next(v for k, v in sorted(d.items(), reverse=True) if k.startswith("inote_") and v.strip()))[0], key=flow.key)


def main():
    path, played, lag = sys.argv[1], load(sys.argv[2]), float(sys.argv[3])
    newer = load(sys.argv[4]) if len(sys.argv) > 4 else None
    T, V, N = read(path)
    cur, ev = None, []
    for i, v in enumerate(N):
        if v is None or (cur is not None and (v >= cur - 1e-6 or cur - v > 0.09)) or sum(x == v for x in N[i:i + 12]) < 5:
            continue
        if cur is not None:
            ev.append((T[i], cur - v))
        cur = v
    unit = 100.0 / sum(5 if x.get("br") else 3 * len(x["slides"]) + (0 if x.get("nohead") else 1) if x.get("slides") else {"hold": 2, "thold": 2}.get(x["k"], 1) for x in played)
    hand = {}
    for m in player.simulate(played)["moves"]:
        if m["kind"] != "slide":
            hand.setdefault(m["i"], m)
    around = lambda c, t: sorted((round(x["sec"] - t, 2), str(x["p"]), x["k"]) for x in c if -0.65 <= x["sec"] - t <= 0.45)
    print("%d losses; one unit is about %.4f %%" % (len(ev), unit))
    for t, d in ev:
        c = []
        for i, x in enumerate(played):
            s = x["sec"] + lag
            if -0.40 <= s - t <= 0.12 and str(x["p"]).isdigit():
                a, b = np.searchsorted(T, [max(s - 0.12, t - 0.06), t + 0.15])
                c.append((float(V[a:b, int(x["p"]) - 1].max()) if b > a else 0.0, i))
        if not c:
            print("%d:%05.2f  %.1f units  no note near" % (t // 60, t % 60, d / unit))
            continue
        q, i = max(c)
        x = played[i]
        print("%d:%05.2f  %.1f units  %s %s  %s hand, effort %.2f, mark %.2f%s" % (t // 60, t % 60, d / unit, x["k"], x["p"], "right" if hand[i]["hand"] else "left", hand[i]["effort"], q,
              "" if newer is None else "  still the same" if around(played, x["sec"]) == around(newer, x["sec"]) else "  changed since"))


if __name__ == "__main__":
    main()

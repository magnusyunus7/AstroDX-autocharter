"""Read the player's own fingers from a screen recording that shows touches (grey dots), and check the simulator.

  python tools/finger_dots.py RECORDING.mp4 CHART_maidata.txt [--ring 190.8,426.8,175.2,382] [--out data/dots.json]

--ring: centre x, centre y, radius of the judgment ring in pixels, and the picture width those were measured at
(the default is the upright phone recording of 2026-12-15).

A dot is a finger on the glass.  Dots are joined into contacts (down until up), the clock offset between picture and
chart is the one that puts most contacts on a note, and every note takes the nearest contact.  Printed:
  - how far from the beat each kind of note was hit, also after holds, touches and slides;
  - how long before its end a hold was let go (player.HOLD_FREE);
  - two fingers down at once where the simulator has one hand, and the same hand asked to lift and land quicker than
    the player's finger ever did on a repeated button: there the player used the other hand.
A dot hidden by a hit flash is lost for a moment, so a note without a dot is not a miss.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import flow, player, simai


def dots(path, ring):
    import cv2
    cx, cy, R, w0 = ring
    top = max(0, int(cy - 1.22 * R))
    cap, T, F = cv2.VideoCapture(path), [], []
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, f = cap.read()
        if not ok:
            break
        k = w0 / f.shape[1]
        f = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if abs(k - 1) > 1e-3 else f
        T.append(t)
        F.append(f[top:int(cy + 1.22 * R)].copy())
    F = np.array(F)
    bg = np.median(F[::7], axis=0).astype(np.int16).min(2)
    ker, out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), []
    for f in F:
        g = f.astype(np.int16)
        mx, mn = g.max(2), g.min(2)
        m = cv2.morphologyEx((((mx - mn) < 28) & (mn > 95) & ((mn - bg) > 35)).astype(np.uint8), cv2.MORPH_OPEN, ker)
        n, _, st, ce = cv2.connectedComponentsWithStats(m)
        out.append([np.array([(ce[j][0] - cx) / R, (cy - top - ce[j][1]) / R]) for j in range(1, n) if 50 <= st[j, 4] <= 400])
    return T, out


def contacts(T, D, join=0.30, gap=0.045):
    live, done = [], []
    for t, ds in zip(T, D):
        used, hit = set(), set()
        for q, i, j in sorted((float(np.hypot(*(d - c["q"]))), i, j) for i, c in enumerate(live) for j, d in enumerate(ds)):
            if q < join and i not in hit and j not in used:
                live[i].update(q=ds[j], b=t)
                hit.add(i), used.add(j)
        done += [c for c in live if t - c["b"] > gap]
        live = [c for c in live if t - c["b"] <= gap] + [dict(a=t, b=t, p=ds[j], q=ds[j]) for j in range(len(ds)) if j not in used]
    return sorted(done + live, key=lambda c: c["a"])


def match(notes, C, end):
    pos = lambda n: np.array(player.pos_of(n["p"])[:2])
    ns = [n for n in notes if n["sec"] < end]
    lag = max(np.arange(-0.5, 1.0, 0.01), key=lambda L: sum(any(abs(c["a"] - n["sec"] - L) < 0.05 and np.hypot(*(c["p"] - pos(n))) < 0.45 for c in C) for n in ns))
    cand = []
    for i, n in enumerate(ns):
        for j, c in enumerate(C):
            dt = c["a"] - lag - n["sec"]
            if abs(dt) < 0.17:
                d = min(np.hypot(*(c["p"] - pos(n))), np.hypot(*(c["q"] - pos(n))) + 0.1)
                if d < 0.5:
                    cand.append((d + 2 * abs(dt), i, j, dt))
    M, used = {}, set()
    for _, i, j, dt in sorted(cand):
        if i not in M and j not in used:
            M[i] = (C[j], dt)
            used.add(j)
    return float(lag), len(ns), M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"), ap.add_argument("chart")
    ap.add_argument("--ring", default="190.8,426.8,175.2,382"), ap.add_argument("--out")
    a = ap.parse_args()
    T, D = dots(a.video, [float(x) for x in a.ring.split(",")])
    C = contacts(T, D)
    data = simai.read_maidata(a.chart)
    notes = sorted(simai.parse_chart(next(v for k, v in sorted(data.items(), reverse=True) if k.startswith("inote_") and v.strip()))[0], key=flow.key)
    lag, n, M = match(notes, C, T[-1] - 0.6)
    mv = {m["i"]: m for m in player.simulate(notes)["moves"] if m["kind"] != "slide"}
    print("%d contacts; picture is %.2f s behind the chart; %d of %d notes have a finger" % (len(C), lag, len(M), n))
    med = np.median([v[1] for v in M.values()])
    groups = {}
    for i, (c, dt) in M.items():
        t = notes[i]["sec"]
        after = ["all", notes[i]["k"]]
        if any(x["k"] in ("hold", "thold") and x["sec"] < t - 0.02 and flow._end(x) > t + 0.02 for x in notes[:n]):
            after.append("while a hold is down")
        if any(x["k"] == "touch" and 0.03 < t - x["sec"] < 0.6 for x in notes[:n]):
            after.append("within 0.6 s of a touch")
        if any(x.get("slides") and 0 <= t - flow._trace(x)[1] < 0.45 for x in notes[:n]):
            after.append("within 0.45 s after a slide")
        for k in after:
            groups.setdefault(k, []).append(dt - med)
    for k, v in groups.items():
        print("   %-30s n %3d  spread %.3f s  off by over 0.05 s %3.0f%%" % (k, len(v), np.std(v), 100 * np.mean(np.abs(v) > 0.05)))
    H = [flow._end(notes[i]) - (c["b"] - lag) for i, (c, dt) in M.items() if notes[i]["k"] in ("hold", "thold")]
    if H:
        print("holds let go before their end by (s) p25/50/75: %s, n %d; the simulator assumes %.2f" % (np.round(np.percentile(H, [25, 50, 75]), 3), len(H), player.HOLD_FREE))
    L = sorted((i for i in M if i in mv), key=lambda i: M[i][0]["a"])
    same = [M[j][0]["a"] - M[i][0]["b"] for i, j in zip(L, L[1:]) if notes[i]["p"] == notes[j]["p"] and 0.05 < notes[j]["sec"] - notes[i]["sec"] < 0.45]
    quick = min(same) if same else 0.08
    print("quickest lift and land on one button: %.3f s (%d cases)" % (quick, len(same)))
    two = [(i, j) for x, i in enumerate(L) for j in L[x + 1:x + 5] if M[j][0]["a"] < M[i][0]["b"] - 0.02]
    print("two fingers down at once: %d pairs, %d of them not struck together; simulator uses two hands in %d" % (
        len(two), sum(notes[j]["sec"] - notes[i]["sec"] > 0.03 for i, j in two), sum(mv[i]["hand"] != mv[j]["hand"] for i, j in two)))
    for i, j in zip(L, L[1:]):
        g, d = M[j][0]["a"] - M[i][0]["b"], float(np.hypot(*(M[j][0]["p"] - M[i][0]["q"])))
        if mv[i]["hand"] == mv[j]["hand"] and g < quick and d > 0.35:
            print("   simulator has one hand, the player two: %.2f %s %s -> %.2f %s %s (%.3f s between)" % (notes[i]["sec"], notes[i]["k"], notes[i]["p"], notes[j]["sec"], notes[j]["k"], notes[j]["p"], g))
    if a.out:
        json.dump({"lag": lag, "notes": [[i, round(c["a"] - lag, 3), round(c["b"] - lag, 3)] + [round(float(x), 3) for x in c["p"]] for i, (c, dt) in sorted(M.items())]}, open(a.out, "w"))


if __name__ == "__main__":
    main()

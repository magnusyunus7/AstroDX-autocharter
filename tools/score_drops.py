"""Where did the player lose points?  Reads the falling score counter in the middle of an AstroDX screen recording.

  python tools/score_drops.py RECORDING.mp4 OUT.png [--box 530,410,750,475]

--box: left, top, right, bottom of the counter in pixels (the default is the 1280x880 recording of 2026-12-15).
Prints every moment the counter changes or is covered by a note, and writes OUT.png with one clean picture of the
counter per stretch, labelled with its start in video seconds.  Read the numbers off the picture; only those that
differ from the one before are losses.  The picture is the truth: slides and holds crossing the counter also show up.

What a drop is worth (100 / (taps + 2 holds + 3 slides + 5 breaks) = one unit): GREAT on a tap 0.2 units, on a slide
0.6, a missed tap 1, a GOOD slide 1.5.  Drops of 0.25 / breaks (in %) are breaks hit "perfect" but not "critical".
"""
import argparse, sys
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"), ap.add_argument("out"), ap.add_argument("--box", default="530,410,750,475")
    a = ap.parse_args()
    x0, y0, x1, y1 = [int(v) for v in a.box.split(",")]
    c, T, M = cv2.VideoCapture(a.video), [], []
    while True:
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, g = c.read()
        if not ok:
            break
        T.append(t), M.append(g[y0:y1, x0:x1].copy())
    T, M = np.array(T), np.array(M)
    X = M.astype(np.int16)
    digits = (X[..., 2] > 150) & (X[..., 1] > 70) & (X[..., 1] < 150) & (X[..., 0] < 70)

    def vote(lo, hi):
        i, j = np.searchsorted(T, [lo, hi])
        return digits[i:j].mean(0) > 0.5
    tt = [t for t in T[::2] if 0.5 < t < T[-1] - 0.5]
    ch = [float(np.mean(vote(t - 0.45, t) ^ vote(t, t + 0.45))) for t in tt]
    ev, k = [], 0
    while k < len(ch):
        if ch[k] > 0.012:
            j = k
            while j + 1 < len(ch) and ch[j + 1] > 0.012:
                j += 1
            ev.append(float(tt[k + int(np.argmax(ch[k:j + 1]))]))
            k = j
        k += 1
    print("%d changes at (video seconds):" % len(ev), " ".join("%.2f" % t for t in ev))
    edges, im = [float(T[0])] + ev + [float(T[-1])], []
    for lo, hi in zip(edges, edges[1:]):
        i, j = np.searchsorted(T, [lo + 0.12, max(lo + 0.3, min(hi - 0.08, lo + 3))])
        if j > i:
            p = np.median(M[i:j], axis=0).astype(np.uint8)
            im.append(cv2.putText(cv2.resize(p, (264, 78)), "%.2f" % lo, (4, 12), 0, 0.42, (0, 255, 0), 1))
    while len(im) % 5:
        im.append(np.zeros((78, 264, 3), np.uint8))
    cv2.imwrite(a.out, np.vstack([np.hstack(im[i:i + 5]) for i in range(0, len(im), 5)]))


if __name__ == "__main__":
    main()

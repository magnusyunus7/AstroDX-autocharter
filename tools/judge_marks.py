"""Which notes did the player hit badly?  Reads the GREAT / GOOD marks AstroDX draws at each button in a recording.

  python tools/judge_marks.py RECORDING.mp4 CHART_maidata.txt LAG [--ring 642,442,335]

LAG: video seconds minus chart seconds (tools/finger_dots.py or a fit of button flashes gives it).
--ring: centre x, centre y and radius of the judgment ring in pixels (default: the 1280x880 recordings).
The words are drawn at 0.72 of the radius on the line to the button: magenta = GREAT, green = GOOD, grey = MISS is not
read.  Every mark is given to the note on that button nearest before it.  Slides and touches are judged elsewhere and
are not read here: use tools/score_drops.py for those.
"""
import argparse, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import flow, simai


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"), ap.add_argument("chart"), ap.add_argument("lag", type=float)
    ap.add_argument("--ring", default="642,442,335")
    a = ap.parse_args()
    cx, cy, R = [float(v) for v in a.ring.split(",")]
    at = {k: (cx + R * np.sin(np.radians(45 * k - 22.5)), cy - R * np.cos(np.radians(45 * k - 22.5))) for k in range(1, 9)}
    c, T, V = cv2.VideoCapture(a.video), [], []
    r = int(0.17 * R)
    while True:
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, f = c.read()
        if not ok:
            break
        row = []
        for k in range(1, 9):
            x, y = at[k]
            g = f[max(0, int(y) - r):int(y) + r, max(0, int(x) - r):int(x) + r].astype(np.int16)
            b, gg, rr = g[..., 0], g[..., 1], g[..., 2]
            row.append((np.mean((gg > 110) & (gg - rr > 60) & (gg - b > 60)), np.mean((rr > 100) & (b > 100) & (rr - gg > 60) & (np.abs(rr - b) < 60) & (rr < 235))))
        T.append(t), V.append(row)
    T, V = np.array(T), np.array(V)
    data = simai.read_maidata(a.chart)
    notes = sorted(simai.parse_chart(next(v for k, v in sorted(data.items(), reverse=True) if k.startswith("inote_") and v.strip()))[0], key=flow.key)
    out = []
    for i, n in enumerate(notes):
        if n["k"] not in ("tap", "hold", "star") and not str(n["p"]).isdigit():
            continue
        k, t = int(n["p"]) - 1, n["sec"] + a.lag
        j = np.searchsorted(T, [t - 0.15, t + 0.30])
        w = V[j[0]:j[1], k]
        if len(w):
            out.append((n["sec"] + a.lag, n["p"], w[:, 0].max(), w[:, 1].max(), T[j[0] + int(w[:, 0].argmax())] - t))
    return T, V, notes, out


if __name__ == "__main__":
    T, V, notes, out = main()
    np.savez(os.path.join(os.environ.get("TEMP", "."), "judge_marks.npz"), T=T, V=V)
    for t, p, g, m, d in out:
        if g > 0.06:
            print("GOOD?  %d:%05.2f  %s  %.2f  %.2f  %+.2f" % (t // 60, t % 60, p, g, m, d))

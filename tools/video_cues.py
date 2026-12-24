"""Moments of a chart worth checking against a hand-cam video: what the simulator thinks each hand does.
  python tools/video_cues.py <cid> [offset_seconds]"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, player
sys.stdout.reconfigure(encoding="utf-8")
cid, off = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
c = [x for x in corpus.load() if x["cid"] == cid][0]
notes = c["notes"]
sim = player.simulate(notes)
tk = {}
for x in sim["tasks"]:
    tk.setdefault((x["i"], x["kind"]), x)
def d(i):
    n = notes[i]; s = n["k"][:2] + str(n["p"])
    if n["k"] == "slide": s += "".join("%s%s" % (a, b) for a, b in n["slides"][0]["segs"])
    if n["k"] in ("hold", "thold"): s += "[%.2g]" % float(n["dur"])
    return s
pos = [(-0.9, 0.0), (0.9, 0.0)]
rows = []
for m in sim["moves"]:
    if m["flag"]:
        continue
    x = tk.get((m["i"], m["kind"])) or tk.get((m["i"], "tap"))
    h = m["hand"]
    far = (x["pos"][0] > 0.35) if h == 0 else (x["pos"][0] < -0.35)
    pos[h] = x["end_pos"]
    crossed = pos[0][0] > pos[1][0] + 0.35
    rows.append((m["t"], "LR"[h], d(m["i"]), m["kind"], far, crossed, x["end_t"]))
mode = sys.argv[3] if len(sys.argv) > 3 else "far"
last = -9
for t, h, s, k, far, crossed, te in rows:
    show = (far or crossed) if mode == "far" else (k == "slide") if mode == "slide" else (s.startswith("to")) if mode == "touch" else (k == "hold" and te - t > 0.5)
    if show and t - last > 1.5:
        ctx = [r for r in rows if t - 0.8 <= r[0] <= t + 0.8]
        print("chart %.2f video %.2f  %s %s%s%s   around: %s" % (t, t + off, h, s, " FAR-SIDE" if far else "", " CROSSED" if crossed else "",
              " ".join("%+.2f%s:%s" % (r[0] - t, r[1], r[2]) for r in ctx)))
        last = t

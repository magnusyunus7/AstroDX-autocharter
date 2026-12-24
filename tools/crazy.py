"""crazy.py: where the 14.9 and 15.0 charts are at their hardest.

  python tools/crazy.py rank            one line per chart, then its hardest moments (2 s windows)
  python tools/crazy.py show CID A B    the chart text of seconds A to B, one line per beat, with the hands
"""
import sys, os, json, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from autochart import corpus, simai, player, flow
sys.stdout.reconfigure(encoding="utf-8")
IDS = [448, 975, 1150, 447, 451, 454, 460, 716, 751, 757, 928, 949, 1100, 1147, 1149, 1190]
C = {c["cid"]: c for c in corpus.load()}


def spans(n):
    """(start, end, kind) of every moment a hand is bound by a slide or hold"""
    o = []
    for x in n:
        spb = 60 / x["bpm"]
        for z in x.get("slides") or []:
            o.append((x["sec"] + z["delay"] * spb, x["sec"] + (z["delay"] + z["dur"]) * spb, "slide"))
        if x["k"] in ("hold", "thold"):
            o.append((x["sec"], x["sec"] + x["dur"] * spb, "hold"))
    return o


def rate(n, w=2.0, step=.5):
    t = np.array([x["sec"] for x in n]); sp = spans(n); m = player.simulate(n)["moves"]; out = []
    mt = np.array([q["t"] for q in m]); me = np.array([q["effort"] for q in m])
    for a in np.arange(t[0], t[-1] - w, step):
        i = (t >= a) & (t < a + w); k = int(i.sum()); u = np.unique(np.round(t[i], 3))
        fast = int((np.diff(u) < .09).sum()) if len(u) > 1 else 0
        sl = sum(a <= s < a + w for s, e, kk in sp if kk == "slide")
        j = (mt >= a) & (mt < a + w); ef = float(me[j].sum()) if j.any() else 0
        out.append((k + 1.5 * sl + .8 * fast + 2.5 * ef / w, a, k, sl, fast, ef))
    return out


def text(n, a, b):
    m = player.simulate(n)["moves"]; H = {}
    for q in m:
        if q["kind"] != "slide": H[q["i"]] = "LR"[q["hand"]]
    rows = {}
    for i, x in enumerate(n):
        if a - 1e-3 <= x["sec"] < b: rows.setdefault(round(x["sec"], 3), []).append((float(x["t"]), simai.note_to_simai(x), H.get(i, "?"), x["bpm"]))
    for s in sorted(rows):
        r = rows[s]; print("  %7.3f bar %3d +%6.3f (%g)  %s" % (s, r[0][0] // 4, r[0][0] % 4, r[0][3], " / ".join("%s %s" % (q[1], q[2]) for q in r)))


if __name__ == "__main__":
    if sys.argv[1] == "rank":
        for i in IDS:
            c = C[i]; n = sorted(c["notes"], key=lambda x: (x["sec"], str(x["p"]))); d = n[-1]["sec"] - n[0]["sec"]
            bp = {}
            for x in n: bp[x["bpm"]] = bp.get(x["bpm"], 0) + 1
            r = sorted(rate(n), reverse=True); pick = []
            for q in r:
                if all(abs(q[1] - p[1]) >= 4 for p in pick): pick.append(q)
                if len(pick) == 9: break
            print("== %d %s diff %d  %s  %.0f s  %d notes  %.1f/s  bpm %s  first %.2f" % (i, c["title"], c["diff"], c["charter"], d, len(n), len(n) / d, sorted(bp.items(), key=lambda v: -v[1])[:4], c["first"]))
            print("   " + "  ".join("%.0fs[%d n %d sl %d f]=%.0f" % (q[1], q[2], q[3], q[4], q[0]) for q in pick))
    elif sys.argv[1] == "slides":                       # busiest slide moments: traces per 2 s, how many overlap, notes meanwhile
        for i in IDS:
            n = sorted(C[i]["notes"], key=lambda x: (x["sec"], str(x["p"]))); sp = [q for q in spans(n) if q[2] == "slide"]; t = np.array([x["sec"] for x in n]); r = []
            for a in np.arange(t[0], t[-1] - 2, .5):
                q = [z for z in sp if a <= z[0] < a + 2]; k = int(((t >= a) & (t < a + 2)).sum())
                during = sum(any(z[0] - .02 < u < z[1] + .02 for z in q) for u in t[(t >= a) & (t < a + 2)])
                r.append((len(q) * 2 + during, a, len(q), k, during))
            pick = []
            for q in sorted(r, reverse=True):
                if all(abs(q[1] - p[1]) >= 4 for p in pick): pick.append(q)
                if len(pick) == 8: break
            print("%d %s: " % (i, C[i]["title"][:20]) + "  ".join("%.0fs[%d sl %d n %d dur]" % q[1:] for q in pick))
    elif sys.argv[1] == "beats":                        # compact text: one line per beat
        c = C[int(sys.argv[2])]; a, b = float(sys.argv[3]), float(sys.argv[4]); R = {}
        for x in sorted(c["notes"], key=lambda x: (x["sec"], str(x["p"]))):
            if a <= x["sec"] < b: R.setdefault((int(x["t"]), x["bpm"]), {}).setdefault(float(x["t"]) % 1, []).append(simai.note_to_simai(x))
        print("==", sys.argv[2], c["title"], c["level"], "beats from", min(R)[0])
        for (k, bp), v in sorted(R.items()): print("%d.%d|" % (k // 4, k % 4) + " ".join("%s:%s" % (("%.3f" % u).lstrip("0").rstrip("0") or "0", "/".join(w)) for u, w in sorted(v.items())))
    else:
        c = C[int(sys.argv[2])]; text(sorted(c["notes"], key=lambda x: (x["sec"], str(x["p"]))), float(sys.argv[3]), float(sys.argv[4]))

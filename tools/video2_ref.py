"""The complaints from the second recording (2026-12-15), measured: PEREK and test songs against official charts.

  python tools/video2_ref.py "label=chart-or-folder" ...

slides   travel time, and where the trace ends: on a beat, on the half beat, elsewhere; what follows the end
second   a star that lands, or a trace that starts, while or just as another slide is traced
splash   a tap on the button a waiting or moving slide ends on (or next to it as it arrives)
holds    runs of single holds, each starting where the one before ends
taps     how many 8ths carry a note, and unbroken runs of 8ths
blocks   consecutive single notes, 8ths or faster, all played by one hand
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
from loose_play import load

ORDER = []


def row(d, k, v):
    if k not in ORDER:
        ORDER.append(k)
    d[k] = v


def ring(p):
    return p if isinstance(p, int) else None


def near(a, b):
    return a is not None and b is not None and (a - b) % 8 in (0, 1, 7)


def traces(notes):
    """[(note index, start, end, end button, travel beats, beats per second)], one per slide."""
    out = []
    for i, n in enumerate(notes):
        b = n.get("bpm", 120.0) / 60.0
        for z in n.get("slides", []) or []:
            s = n["sec"] + float(z["delay"]) / b
            out.append((i, s, s + float(z["dur"]) / b, ring(z["segs"][-1][-1]), float(z["dur"]), b))
    return out


def measure(notes):
    notes = sorted(notes, key=lambda x: (x["sec"], str(x["p"])))
    sim = player.simulate(notes)
    d = {}
    tr = traces(notes)
    on = np.array(sorted({round(n["sec"], 3) for n in notes}))
    ntr = max(1, len(tr))
    # ---- slides
    dur = np.array([x[2] - x[1] for x in tr] or [np.nan])
    row(d, "slides: travel, seconds (chart median)", np.nanmedian(dur))
    row(d, "slides: travel under 0.25 s, %", 100 * np.nanmean(dur < 0.25))
    row(d, "slides: travel of half a beat or less, %", 100 * np.mean([x[4] <= 0.501 for x in tr] or [np.nan]))
    beat = lambda n, s: (n["t"] if "t" in n else 0)
    ph = []
    for i, s, e, p, du, b in tr:
        n = notes[i]
        ph.append((beatpos(n) + (e - n["sec"]) * b) % 1.0)
    ph = np.array(ph or [np.nan])
    onb = (ph < 0.03) | (ph > 0.97)
    row(d, "slides: end on a beat, %", 100 * np.mean(onb))
    row(d, "slides: end on the half beat, %", 100 * np.mean(abs(ph - 0.5) < 0.03))
    nx = []
    for i, s, e, p, du, b in tr:
        later = on[on > e - 0.02]
        nx.append((later[0] - e) * b if len(later) else 99)
    nx = np.array(nx or [np.nan])
    row(d, "slides: next note exactly at the end, %", 100 * np.mean(nx < 0.05))
    row(d, "slides: under 0.25 s and next note within half a beat, %", 100 * np.mean((dur < 0.25) & (nx < 0.55)))
    # ---- two slides close together
    late = over = butt = 0
    groups = {}
    for x in tr:
        groups.setdefault(x[0], []).append(x)
    G = sorted((min(y[1] for y in g), max(y[2] for y in g), notes[i]["sec"], i) for i, g in groups.items())
    for a in G:
        for b2 in G:
            if b2[2] > a[2] + 1e-3:
                if a[0] + 0.01 < b2[2] < a[1] - 0.01:
                    late += 1
                if -0.02 < b2[0] - a[1] < 0.02 and (a[0] < b2[2] < a[1]):
                    butt += 1
    row(d, "second: star lands while another slide moves, % of slides", 100 * late / max(1, len(G)))
    row(d, "second: and has to be traced the moment that one ends, %", 100 * butt / max(1, len(G)))
    # ---- splash
    sp = sn = 0
    for i, s, e, p, du, b in tr:
        if p is None:
            continue
        for j, n in enumerate(notes):
            if n["sec"] > e + 0.02:
                break
            if j == i or n["sec"] < notes[i]["sec"] + 0.02 or n["k"] not in ("tap", "slide", "hold"):
                continue
            if n["p"] == p and n["sec"] < e + 0.02:
                sp += 1
                break
        sn += any(abs(n["sec"] - e) < 0.02 and isinstance(n["p"], int) and n["p"] != p and near(n["p"], p) for j, n in enumerate(notes) if j != i)
    row(d, "splash: tap on the end button before the slide gets there, % of slides", 100 * sp / ntr)
    row(d, "splash: tap next to the end button as it arrives, %", 100 * sn / ntr)
    # ---- holds
    by = {}
    for i, n in enumerate(notes):
        by.setdefault(round(n["sec"], 3), []).append(n)
    ts = sorted(by)
    runs, cur = [], 0
    short = 0
    prev = None
    nh = sum(n["k"] == "hold" for n in notes)
    for t in ts:
        g = by[t]
        single = len(g) == 1 and g[0]["k"] == "hold"
        if single:
            e = t + float(g[0]["dur"]) * 60.0 / g[0].get("bpm", 120.0)
            if prev is not None and -0.12 < t - prev < 0.12:
                cur += 1
            else:
                if cur: runs.append(cur)
                cur = 1
            prev = e
        else:
            if cur: runs.append(cur)
            cur, prev = 0, None
    if cur: runs.append(cur)
    row(d, "holds: longest run of back-to-back single holds", max(runs or [0]))
    row(d, "holds: in back-to-back runs of 3 or more, % of holds", 100 * sum(r for r in runs if r >= 3) / max(1, nh))
    hs = np.array([float(n["dur"]) * 60.0 / n.get("bpm", 120.0) for n in notes if n["k"] == "hold"] or [np.nan])
    row(d, "holds: under 0.25 s, % of holds", 100 * np.nanmean(hs < 0.25))
    # ---- taps
    gaps = np.diff(on)
    fast = (gaps > 0.16) & (gaps < 0.26)
    best = cur = 0
    tot = 0
    L = []
    for g in gaps:
        if g < 0.26:
            cur += 1
        else:
            if cur: L.append(cur + 1)
            cur = 0
    if cur: L.append(cur + 1)
    row(d, "taps: onsets in unbroken runs of 8 or more 8ths, %", 100 * sum(x for x in L if x >= 8) / len(on))
    row(d, "taps: longest unbroken run, onsets", max(L or [0]))
    row(d, "taps: moments per second, busiest 8 s", max(np.sum((on >= t) & (on < t + 8)) for t in on) / 8.0)
    # ---- one hand
    mv = [m for m in sorted(sim["moves"], key=lambda m: m["t"]) if m["kind"] != "slide"]
    seq = {}
    for m in mv:
        seq.setdefault(round(m["t"], 3), set()).add(m["hand"])
    t2 = sorted(seq)
    B, cur, hand, last = [], 0, None, None
    sw = [0, 0]
    for t in t2:
        h = seq[t]
        if last is not None and t - last > 0.26:
            if cur: B.append(cur)
            cur, hand = 0, None
        if len(h) == 1:
            k = next(iter(h))
            if hand is not None and last is not None:
                sw[0] += 1; sw[1] += k == hand
            if k == hand:
                cur += 1
            else:
                if cur: B.append(cur)
                cur, hand = 1, k
        else:
            pass                                   # a chord: both play, the block goes on
        last = t
    if cur: B.append(cur)
    row(d, "blocks: next single note goes to the same hand, %", 100 * sw[1] / max(1, sw[0]))
    row(d, "blocks: single notes in one-hand blocks of 4 or more, %", 100 * sum(b for b in B if b >= 4) / max(1, sum(B)))
    row(d, "blocks: in blocks of 3 or more, %", 100 * sum(b for b in B if b >= 3) / max(1, sum(B)))
    row(d, "blocks: longest", max(B or [0]))
    jr = [(a, c) for a, c in zip(ts, ts[1:]) if c - a < 0.26 and any(x["p"] == y["p"] and isinstance(x["p"], int) for x in by[a] for y in by[c])]
    row(d, "blocks: same button twice in a row within an 8th, % of onsets", 100 * len(jr) / len(on))
    return d


def beatpos(n):
    """Beat position of a note in its bar grid, as the parser gives it ("t", in beats)."""
    t = n.get("t")
    return float(t) if t is not None else n["sec"] * n.get("bpm", 120.0) / 60.0


if __name__ == "__main__":
    from joblib import Parallel, delayed
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    C = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+", "15") and lab.get(str(c["cid"]), {}).get("label") == "good"]
    sets = [("off " + lv, [c["notes"] for c in C if c["level"] == lv]) for lv in ("13", "13+", "14", "14+", "15")]
    sets = [s for s in sets if len(s[1]) >= 8]
    n_off = len(sets)
    sets += [(a.split("=", 1)[0], load(a.split("=", 1)[1])) for a in sys.argv[1:]]
    R = {}
    for name, cs in sets:
        R[name] = Parallel(n_jobs=5)(delayed(measure)(c) for c in cs)
    measure(sets[-1][1][0])
    print("%-72s" % "median (p10-p90)", "".join("%-24s" % ("%s (%d)" % (n, len(c))) for n, c in sets))
    for k in ORDER:
        cells = []
        for name, _ in sets:
            v = np.array([r[k] for r in R[name]], float)
            cells.append("%.2f (%.2f-%.2f)" % (np.nanmedian(v), *np.nanpercentile(v, [10, 90])) if len(v) > 1 else "%.2f" % v[0])
        print("%-72s" % k, "".join("%-24s" % c for c in cells))
    json.dump({n: {k: [float(x) for x in np.nanpercentile([r[k] for r in R[n]], [10, 25, 50, 75, 90])] for k in ORDER} for n, _ in sets[:n_off]},
              open(os.path.join(corpus.DATA, "video2_ref.json"), "w"), indent=1)

"""Pattern mining over the level 13-15 corpus.

    python -m autochart.patterns      -> data/library.pkl  +  data/pattern_report.json

Produces
  * the phrase library: every half-measure ("cell") of every chart, with its
    rhythm mask, local BPM, note content and source chart
  * transition statistics: how charters move between buttons, conditioned on
    how much time there is (weighted toward well-liked charts)
  * per-level profiles (density quantiles, note-type mix)
  * per-chart pattern features and the good-vs-bad comparison
"""
import json
import math
import os
import pickle
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from . import corpus, labels

LIB = os.path.join(corpus.DATA, "library.pkl")
REPORT = os.path.join(corpus.DATA, "pattern_report.json")
SLOTS = 48            # grid slots per cell (cell = 2 beats, so 1 slot = 1/96 measure)
CELL_BEATS = 2
LABEL_W = {"good": 1.0, "mid": 0.7, "unknown": 0.7, "bad": 0.45}
IOI_EDGES = (0.07, 0.10, 0.135, 0.18, 0.26, 0.40, 0.70)   # seconds -> 8 buckets

# ------------------------------------------------------------ symmetry ----
MIRROR_SHAPE = {"CW": "CCW", "CCW": "CW", "p": "q", "q": "p", "pp": "qq", "qq": "pp", "s": "z", "z": "s"}


def tf_pos(p, r, m):
    """Rotate by r buttons (clockwise) after optional left-right mirror."""
    if isinstance(p, int):
        q = 9 - p if m else p
        return (q - 1 + r) % 8 + 1
    if p[0] == "C":
        return "C"
    i = int(p[1])
    if m:
        i = 9 - i if p[0] in "AB" else (9 - i) % 8 + 1
    return p[0] + str((i - 1 + r) % 8 + 1)


def tf_note(n, r, m):
    if r == 0 and not m:
        return n
    o = dict(n)
    o["p"] = tf_pos(n["p"], r, m)
    if n["k"] == "slide":
        sl = []
        for s in n["slides"]:
            segs = []
            for shape, end in s["segs"]:
                if shape[0] == "V" and len(shape) == 2:
                    shape = "V%d" % tf_pos(int(shape[1]), r, m)
                elif m:
                    shape = MIRROR_SHAPE.get(shape, shape)
                segs.append((shape, tf_pos(end, r, m)))
            s2 = dict(s)
            s2["segs"] = segs
            sl.append(s2)
        o["slides"] = sl
    return o


TRANSFORMS = [(r, m) for m in (0, 1) for r in range(8)]


# --------------------------------------------------------------- helpers ---
def snap(t):
    """Converters nudge timings by microscopic amounts ({409599} etc.); pull onsets
    back onto the 1/48-beat grid when they are within a hair of it."""
    g = Fraction(round(t * 48), 48)
    return g if abs(float(t) - float(g)) < 0.006 else t


def ioi_bucket(sec):
    for i, e in enumerate(IOI_EDGES):
        if sec < e:
            return i
    return len(IOI_EDGES)


def note_end(n):
    """End time in beats of the note's sustained part."""
    t = float(n["t"])
    if n["k"] in ("hold", "thold"):
        return t + n.get("dur", 0.0)
    if n["k"] == "slide":
        return t + max((s["delay"] + s["dur"] for s in n["slides"]), default=0.0)
    return t


def groups(notes):
    """Notes grouped by onset, in time order: [(t, sec, [notes])]."""
    out = []
    for n in sorted(notes, key=lambda x: x["t"]):
        if out and out[-1][0] == n["t"]:
            out[-1][2].append(n)
        else:
            out.append((n["t"], n["sec"], [n]))
    return out


def btn(n):
    return n["p"] if isinstance(n["p"], int) else None


def fold(d):
    """Button distance 0..4 irrespective of direction."""
    d %= 8
    return d if d <= 4 else 8 - d


def signed(d):
    d %= 8
    return d if d <= 4 else d - 8


# ----------------------------------------------------------------- cells ---
def build_cells(chart, weight):
    """Split one chart into half-measure cells."""
    by = defaultdict(list)
    for n in chart["notes"]:
        by[int(n["t"] // CELL_BEATS)].append(n)
    cells = []
    for h, ns in by.items():
        t0 = h * CELL_BEATS
        mask, ok = 0, True
        for n in ns:
            pos = (n["t"] - t0) * SLOTS / CELL_BEATS
            if pos.denominator != 1:
                ok = False
                break
            mask |= 1 << int(pos)
        if not ok:
            continue
        bpm = ns[0]["bpm"]
        if any(abs(n["bpm"] - bpm) > 1e-6 for n in ns) or not (60 <= bpm <= 400):
            continue
        ns = sorted(ns, key=lambda x: x["t"])
        tail = max(note_end(n) for n in ns) - (t0 + CELL_BEATS)
        kinds = Counter(n["k"] for n in ns)
        # per-slot class (0 none,1 tap,2 chord,3 hold,4 slide,5 touch) and stitching info
        K = [0] * SLOTS
        cnt = [0] * SLOTS
        rank = {0: 0, 1: 1, 5: 2, 3: 3, 4: 4}
        rel, sus = [], []
        for n in ns:
            r = float(n["t"] - t0)
            sl = int(round(r * SLOTS / CELL_BEATS))
            cnt[sl] += 1
            k = n["k"]
            cls = 3 if k in ("hold", "thold") else 4 if k == "slide" else 5 if k == "touch" else 1
            if rank[cls] > rank[K[sl]]:
                K[sl] = cls
            rel.append((r, n["p"] if isinstance(n["p"], int) else 0))
            if k == "hold" and n.get("dur", 0) > 0.3:
                sus.append((n["p"], r + n["dur"], "h"))
            elif k == "slide" and n["slides"]:
                sus.append((n["slides"][0]["segs"][-1][1], r + max(x["delay"] + x["dur"] for x in n["slides"]), "s"))
        for sl in range(SLOTS):
            if K[sl] == 1 and cnt[sl] >= 2:
                K[sl] = 2
        first_r, last_r = rel[0][0], rel[-1][0]
        cells.append({
            "cid": chart["cid"], "h": h, "mask": mask, "bpm": bpm, "notes": ns,
            "n": len(ns), "onsets": bin(mask).count("1"), "tail": max(0.0, tail),
            "kinds": dict(kinds), "w": weight, "level": chart["level"], "K": bytes(K),
            "rel": rel, "sus": sus,
            "head": (first_r, tuple(p for r, p in rel if r == first_r)),
            "tailg": (last_r, tuple(p for r, p in rel if r == last_r)),
        })
    return cells


# ------------------------------------------------------- chart features ---
def chart_features(chart):
    notes = chart["notes"]
    g = groups(notes)
    if len(g) < 20:
        return None
    dur = g[-1][1] - g[0][1] + 1e-6
    f = {}
    n = len(notes)
    f["nps"] = n / dur
    secs = np.array([x[1] for x in g])
    # peak density: most onsets inside any 2 second window
    j = np.searchsorted(secs, secs + 2.0)
    win = (j - np.arange(len(secs))) / 2.0
    f["peak_nps"] = float(win.max())
    # how dense the busy parts are, and how fast the fastest runs go
    grid_t = np.arange(secs[0], secs[-1], 0.5)
    loc = (np.searchsorted(secs, grid_t + 2.0) - np.searchsorted(secs, grid_t)) / 2.0
    for q in (50, 75, 90, 97):
        f["dq%d" % q] = float(np.percentile(loc, q)) if len(loc) else 0.0
    j5 = np.searchsorted(secs, secs + 6.0)
    f["peak6"] = float((j5 - np.arange(len(secs))).max()) / 6.0
    ioi = np.diff(secs)
    ioi = ioi[ioi > 1e-4]
    f["ioi_q05"] = float(np.percentile(ioi, 5)) if len(ioi) else 1.0
    f["ioi_q20"] = float(np.percentile(ioi, 20)) if len(ioi) else 1.0
    f["note_rate"] = len(notes) / dur
    k = Counter(x["k"] for x in notes)
    for name in ("tap", "hold", "slide", "touch", "thold"):
        f["r_" + name] = k.get(name, 0) / n
    f["r_break"] = sum(1 for x in notes if x.get("br")) / n
    f["r_ex"] = sum(1 for x in notes if x.get("ex")) / n
    f["r_each"] = sum(1 for x in g if len(x[2]) >= 2) / len(g)
    f["r_triple"] = sum(1 for x in g if len(x[2]) >= 3) / len(g)
    # movement between consecutive single button notes
    jack = trill = stair = jump = fast = 0
    prev_d = None
    run = 0
    stair_notes = 0
    for a, b in zip(g, g[1:]):
        ioi = b[1] - a[1]
        pa = [btn(x) for x in a[2]]
        pb = [btn(x) for x in b[2]]
        if len(pa) != 1 or len(pb) != 1 or pa[0] is None or pb[0] is None or ioi > 0.2:
            prev_d, run = None, 0
            continue
        fast += 1
        d = signed(pb[0] - pa[0])
        if d == 0:
            jack += 1
        if abs(d) >= 3:
            jump += 1
        if prev_d is not None and d == -prev_d and d != 0:
            trill += 1
        if abs(d) == 1 and d == prev_d:
            run += 1
            if run >= 2:
                stair_notes += 1
        else:
            run = 0
        prev_d = d
    fast = max(fast, 1)
    f["r_stream"] = fast / len(g)            # share of onsets inside fast single-note runs
    f["jack"] = jack / fast
    f["trill"] = trill / fast
    f["stair"] = stair_notes / fast
    f["jump"] = jump / fast
    # each pairs: spacing
    ed = Counter()
    for x in g:
        ps = [btn(y) for y in x[2] if btn(y)]
        if len(ps) == 2:
            ed[fold(ps[1] - ps[0])] += 1
    te = max(1, sum(ed.values()))
    for d in range(1, 5):
        f["each_d%d" % d] = ed.get(d, 0) / te
    # slides
    sl = [x for x in notes if x["k"] == "slide"]
    shapes = Counter(seg[0][:1] if seg[0].startswith("V") else seg[0] for x in sl for s in x["slides"] for seg in s["segs"])
    ts = max(1, sum(shapes.values()))
    for s in ("L", "CW", "CCW", "v", "p", "q", "pp", "qq", "s", "z", "w", "V"):
        f["sl_" + s] = shapes.get(s, 0) / ts
    f["sl_dur"] = float(np.mean([s["dur"] for x in sl for s in x["slides"]])) if sl else 0.0
    f["sl_multi"] = sum(1 for x in sl if len(x["slides"]) > 1 or any(len(s["segs"]) > 1 for s in x["slides"])) / max(1, len(sl))
    # notes that start while a slide is still travelling (multitasking)
    busy = 0
    spans = sorted((float(x["t"]) + min(s["delay"] for s in x["slides"]), note_end(x)) for x in sl if x["slides"])
    starts = np.array([s[0] for s in spans]) if spans else np.zeros(0)
    ends = np.array([s[1] for s in spans]) if spans else np.zeros(0)
    for t, _, ns in g:
        tt = float(t)
        if len(starts) and np.any((starts < tt - 1e-6) & (ends > tt + 1e-6)):
            busy += 1
    f["during_slide"] = busy / len(g)
    hd = [x.get("dur", 0) for x in notes if x["k"] == "hold"]
    f["hold_dur"] = float(np.mean(hd)) if hd else 0.0
    # rhythm: share of onsets by the finest grid they sit on
    grid = Counter()
    for t, _, _ in g:
        fr = Fraction(t) % 1
        den = fr.denominator
        grid[4 if den == 1 else 8 if den == 2 else 16 if den == 4 else 12 if den == 3 else 24 if den == 6 else 32 if den == 8 else 99] += 1
    for d in (4, 8, 16, 12, 24, 32, 99):
        f["grid_%d" % d] = grid.get(d, 0) / len(g)
    f["bpm"] = float(np.median([x["bpm"] for x in notes]))
    return f


# ------------------------------------------------------------ transitions ---
def transitions(charts, lab):
    """Counts of button movement between consecutive single notes.
    uni[b][d]      : folded distance d (0..4) at IOI bucket b
    bi[b][d1][d2]  : signed move d2 after signed move d1 (mirror-normalised so d1>=0), index +3
    each[d]        : spacing of two-note chords
    e2s[b][d]      : distance from the nearer chord note to the next single note
    """
    nb = len(IOI_EDGES) + 1
    uni = np.ones((nb, 5)) * 0.5
    bi = np.ones((nb, 8, 8)) * 0.2
    each = np.ones(5) * 0.5
    e2s = np.ones((nb, 5)) * 0.5
    for c in charts:
        w = LABEL_W[lab[c["cid"]]["label"]]
        g = groups(c["notes"])
        prev_d = None
        for a, b in zip(g, g[1:]):
            ioi = b[1] - a[1]
            bk = ioi_bucket(ioi)
            pa = [btn(x) for x in a[2] if btn(x)]
            pb = [btn(x) for x in b[2] if btn(x)]
            if len(pb) == 2:
                each[fold(pb[1] - pb[0])] += w
            if len(pa) == 1 and len(pb) == 1 and len(a[2]) == 1 and len(b[2]) == 1:
                d = signed(pb[0] - pa[0])
                uni[bk][abs(d)] += w
                if prev_d is not None:
                    d1, d2 = (prev_d, d) if prev_d > 0 or (prev_d == 0 and d >= 0) else (-prev_d, -d)
                    if d1 == -4:
                        d1 = 4
                    if d2 == -4:
                        d2 = 4
                    bi[bk][d1 + 3][d2 + 3] += w
                prev_d = d
            else:
                prev_d = None
                if len(pa) == 2 and len(pb) == 1 and len(b[2]) == 1:
                    e2s[bk][min(fold(pb[0] - pa[0]), fold(pb[0] - pa[1]))] += w
    return {"uni": uni / uni.sum(1, keepdims=True), "bi": bi / bi.sum(2, keepdims=True),
            "each": each / each.sum(), "e2s": e2s / e2s.sum(1, keepdims=True)}


# ----------------------------------------------------------------- build ---
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    charts = corpus.load()
    lab = labels.load()
    cells, feats = [], {}
    for c in charts:
        for n in c["notes"]:
            n["t"] = snap(n["t"])
        w = LABEL_W[lab[c["cid"]]["label"]]
        cells.extend(build_cells(c, w))
        f = chart_features(c)
        if f:
            feats[c["cid"]] = f
    trans = transitions(charts, lab)

    # level profiles: distribution of onsets-per-second over non-empty cells, type mix
    prof = {}
    for lv in corpus.LEVELS:
        cs = [x for x in cells if x["level"] == lv]
        if not cs:
            continue
        rate = np.array([x["onsets"] / (CELL_BEATS * 60.0 / x["bpm"]) for x in cs])
        nrate = np.array([x["n"] / (CELL_BEATS * 60.0 / x["bpm"]) for x in cs])
        fl = [feats[c["cid"]] for c in charts if c["level"] == lv and c["cid"] in feats]
        prof[lv] = {
            "onset_rate_q": np.quantile(rate, np.linspace(0, 1, 21)).tolist(),
            "note_rate_q": np.quantile(nrate, np.linspace(0, 1, 21)).tolist(),
            "mean": {k: float(np.mean([f[k] for f in fl])) for k in fl[0]},
            "charts": len(fl),
        }

    meta = {c["cid"]: {k: c[k] for k in ("title", "level", "level_num", "diff", "version", "charter")} for c in charts}
    for cid, m in meta.items():
        m["label"] = lab[cid]["label"]
        m["b50"] = lab[cid].get("b50", 0.5)
    pickle.dump({"cells": cells, "trans": trans, "profiles": prof, "meta": meta, "feats": feats}, open(LIB, "wb"))

    # ---------------- report: what separates well-liked charts from the rest
    rep = {"levels": {}, "profiles": {lv: p["mean"] for lv, p in prof.items()}, "trans_uni": trans["uni"].tolist(),
           "each": trans["each"].tolist()}
    print("cells:", len(cells), " distinct rhythm masks:", len(set(x["mask"] for x in cells)))
    keys = sorted(next(iter(feats.values())).keys())
    for lv in corpus.LEVELS:
        good = [feats[c["cid"]] for c in charts if c["level"] == lv and lab[c["cid"]]["label"] == "good" and c["cid"] in feats]
        bad = [feats[c["cid"]] for c in charts if c["level"] == lv and lab[c["cid"]]["label"] == "bad" and c["cid"] in feats]
        if len(good) < 10 or len(bad) < 10:
            continue
        rows = []
        for k in keys:
            a, b = np.array([f[k] for f in good]), np.array([f[k] for f in bad])
            sd = math.sqrt((a.var() + b.var()) / 2) or 1e-9
            rows.append((k, float(a.mean()), float(b.mean()), float((a.mean() - b.mean()) / sd)))
        rows.sort(key=lambda r: -abs(r[3]))
        rep["levels"][lv] = {"n_good": len(good), "n_bad": len(bad), "features": rows}
        print("\n== level %s: good (n=%d) vs bad (n=%d), biggest differences" % (lv, len(good), len(bad)))
        for k, a, b, d in rows[:14]:
            print("   %-13s good %.3f  bad %.3f  effect %+.2f" % (k, a, b, d))
    json.dump(rep, open(REPORT, "w", encoding="utf-8"), indent=1)
    print("\nmovement between fast single notes (rows: time gap bucket, cols: button distance 0..4)")
    for i, row in enumerate(trans["uni"]):
        lo = 0 if i == 0 else IOI_EDGES[i - 1]
        hi = IOI_EDGES[i] if i < len(IOI_EDGES) else 9
        print("   %.2f-%.2fs " % (lo, hi), " ".join("%.2f" % v for v in row))
    print("each-pair spacing 1..4:", " ".join("%.2f" % v for v in trans["each"][1:]))
    for lv, p in prof.items():
        print(lv, "onset/s quantiles (10..100%%):", " ".join("%.1f" % v for v in p["onset_rate_q"][2::2]))


def load():
    return pickle.load(open(LIB, "rb"))


if __name__ == "__main__":
    main()

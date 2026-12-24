"""What level a chart PLAYS like, and whether hands can keep it up.

difficulty.py learns the printed constant.  This file learns the level real players' scores say
(labels.json "fit"), adds what difficulty.py cannot see (taps per second over 4/10/30/60 s, rest,
how long one hand keeps going, speed in notes per beat), and keeps a tap budget measured on the
popular charts of the same level and tempo.

    python -m autochart.feel            -> data/feel.pkl (+ cross-validated error)
    feel.report(notes, 14.3)            -> text: plays like ..., every measure against the budget
"""
import json
import os
import pickle
import sys

import numpy as np

from . import corpus, patterns, player, trees

MODEL = os.path.join(corpus.DATA, "feel.pkl")
LIGHT = 4.5          # presses per second (both hands) that still let the arms recover
CF = ["nps", "peak_nps", "peak6", "dq50", "dq75", "dq90", "dq97", "ioi_q05", "ioi_q20", "r_stream", "jack", "trill", "stair", "jump",
      "r_each", "r_triple", "r_slide", "r_hold", "r_touch", "r_break", "r_ex", "during_slide", "sl_multi"]
# measure: (what it is, which side is tiring)
BUDGET = {"taps": ("plain taps per second", 1), "press": ("all presses per second", 1), "q25": ("pace of the quiet quarter (4 s)", 1),
          "q50": ("usual pace (4 s)", 1), "q90": ("busy pace (4 s)", 1), "max10": ("busiest 10 s", 1), "max30": ("busiest 30 s", 1),
          "max60": ("busiest minute", 1), "norest": ("longest time without a light 2 s", 1), "easy": ("share of the song that is light", -1),
          "slides": ("slides per minute", -1), "h40": ("busiest hand over 40 s", 1), "bursts_min": ("one-hand bursts per minute", 1),
          "fatigue": ("tiredness that builds up", 1), "notes_beat": ("presses per beat", 1)}


def windows(t, w, step=.5):
    a = np.arange(t[0], max(t[-1] - w, t[0] + step), step)
    return a, (np.searchsorted(t, a + w) - np.searchsorted(t, a)) / w


def rest_map(notes):
    """[(start, end)] of every stretch with no light 2 s window, longest first."""
    t = np.sort([x["sec"] for x in notes])
    a, v = windows(t, 2, .25)
    out, s = [], None
    for u, z in zip(a, v):
        if z >= LIGHT and s is None:
            s = u
        if z < LIGHT and s is not None:
            out.append((s, u + 1))
            s = None
    if s is not None:
        out.append((s, t[-1]))
    return sorted(out, key=lambda x: x[0] - x[1])


def features(notes):
    t = np.sort([x["sec"] for x in notes])
    d = t[-1] - t[0]
    f = {k: v for k, v in patterns.chart_features({"notes": notes}).items() if k in CF}
    f["press"] = len(t) / d
    f["taps"] = sum(x["k"] == "tap" for x in notes) / d
    f["slides"] = 60 * sum(len(x.get("slides") or []) for x in notes) / d
    f["bpm"] = float(np.median([x["bpm"] for x in notes]))
    f["notes_beat"] = 60 * f["press"] / f["bpm"]
    for w in (2, 5, 10, 30, 60):
        f["max%d" % w] = windows(t, w)[1].max()
    v = windows(t, 4)[1]
    f["q25"], f["q50"], f["q75"], f["q90"] = np.percentile(v, [25, 50, 75, 90])
    f["easy"] = float(np.mean(v < LIGHT))
    r = rest_map(notes)
    f["norest"] = r[0][1] - r[0][0] if r else 0.0
    mv = player.simulate(notes)["moves"]
    pr = [m for m in mv if m["kind"] != "slide"]
    gaps, hot, tired, bursts = [], 0, [], 0
    for h in (0, 1):
        q = sorted((m["t"], m["d"]) for m in pr if m["hand"] == h)
        if len(q) < 5:
            continue
        s = np.array([x[0] for x in q])
        hot = max(hot, windows(s, 40, 1)[1].max())
        fat, run = 0.0, 1
        for (a, _), (b, dx) in zip(q, q[1:]):
            g = b - a
            gaps.append(g)
            run = run + 1 if g < .215 else 1
            bursts += run == 4
            # a press costs more the faster that hand moves and the further it goes; half is gone after ~17 s
            fat = fat * np.exp(-g / 25) + min(6, (.30 / max(g, .05)) ** 2) * (1 + .35 * dx)
            tired.append(fat / 25)
    g = np.array(gaps)
    f["g170"], f["g210"], f["g330"] = [100 * float(np.mean(g < x)) for x in (.175, .215, .34)]
    f["h40"], f["bursts_min"], f["fatigue"] = hot, 60 * bursts / d, float(np.mean(tired))
    m = player.metrics(notes)
    for k in ("travel_per_s", "big_jumps_per_min", "far_side_rate", "effort_p90"):
        f[k] = m[k]
    return f


def build():
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    rows = []
    for c in corpus.load():
        l = lab.get(str(c["cid"]))
        if l and l.get("fit") and (l.get("ds") or 0) >= 13:
            f = features(c["notes"])
            f.update(cid=c["cid"], title=c["title"], ds=l["ds"], fit=l["fit"], b50=l.get("b50") or 0)
            rows.append(f)
    return rows


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_predict
    sys.stdout.reconfigure(encoding="utf-8")
    rows = build()
    keys = [k for k in rows[0] if k not in ("cid", "title", "ds", "fit", "b50")]
    X = np.array([[float(r[k]) for k in keys] for r in rows])
    y, d = np.array([r["fit"] for r in rows]), np.array([r["ds"] for r in rows])
    mk = lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=.04, max_leaf_nodes=8, l2_regularization=3, min_samples_leaf=15, random_state=0)
    p = cross_val_predict(mk(), X, y, cv=10)
    print("%d charts; error %.3f, on 13.8+ %.3f" % (len(y), np.abs(p - y).mean(), np.abs(p - y)[d >= 13.8].mean()))
    pickle.dump({"model": mk().fit(X, y), "keys": keys, "rows": rows}, open(MODEL, "wb"))


_m = []


def _load():
    if not _m:
        if os.path.exists(MODEL):
            _m.append(pickle.load(open(MODEL, "rb")))
        else:
            _m.append(dict(json.load(open(corpus.find("feel_rows.json"))), model=trees.load(corpus.find("feel.npz"))))
    return _m[0]


def plays_like(notes, f=None):
    m = _load()
    f = f or features(notes)
    return float(m["model"].predict(np.array([[float(f[k]) for k in m["keys"]]]))[0])


def peers(level, bpm, n=24):
    """popular charts closest in level and tempo."""
    r = [x for x in _load()["rows"] if abs(x["ds"] - level) <= .15 and x["b50"] >= .6]
    return sorted(r, key=lambda x: abs(np.log(x["bpm"] / bpm)))[:n]


def budget(level, bpm):
    q = peers(level, bpm)
    return {k: np.percentile([r[k] for r in q], [20, 50, 80]) for k in BUDGET}


def report(notes, level):
    f = features(notes)
    b = budget(level, f["bpm"])
    p = peers(level, f["bpm"])
    out = ["plays like %.2f (popular %.1f charts at this tempo play like %.2f)" % (plays_like(notes, f), level, np.median([r["fit"] for r in p]))]
    for k, (nm, side) in BUDGET.items():
        lo, mid, hi = b[k]
        bad = f[k] > hi if side > 0 else f[k] < lo
        out.append("  %s %-38s %6.2f   popular %.2f / %.2f / %.2f" % ("TIRING" if bad else "ok    ", nm, f[k], lo, mid, hi))
    for a, z in rest_map(notes)[:4]:
        out.append("  no light moment for %.0f s, from note time %d:%04.1f" % (z - a, a // 60, a % 60))
    return "\n".join(out)


# ======================================================================= patterns a player feels as a whole
# Patterns a player feels as a whole, which no check of single moves can see.
#
# Four things a player reported after playing a generated chart, each of which passed every per-move check:
#
#   tilt      chords with both hands on one half of the screen and presses on the other hand's half, many of
#             them within a few seconds, the side changing about every second: the body has to turn to follow
#   2-1-2-1   chord, single, chord, single at 8th-note speed.  Liked where holds and slides are mixed in, called
#             awkward, repetitive and too fast where it is plain taps for bars on end
#   repeats   the same button tapped again and again at stream speed.  The chart played had 10% of its onsets in
#             such runs of four or more (nine official level-13 charts in ten: under 4.5%): "repetitive, boring"
#   chains    "umiyuri" slides: each star is tapped while the slide before it is still waiting or travelling,
#             with taps in between.  Named after ウミユリ海底譚 MASTER, where an 8th note lasts 0.25 s and each
#             slide travels for 0.25 s; borrowed into a faster song with shorter slides it cannot be followed
#
# Everything here works on a chart's notes (dicts with sec, k, p, dur, slides, bpm) and, where hands matter,
# on the two-handed simulator's reading of them.

HALF = 0.2            # a press this far past the centre line is on that half
WINDOW = 5.0          # seconds
GAP_MAX = 0.26        # onsets this close together are a stream (an 8th note at 115 BPM or faster)
RUN_MIN = 6           # onsets: chord single chord single chord single
LINK_MAX = 0.65       # seconds between stars of one chain
CHAIN_MIN = 3         # slides


def _end(n):
    spb = 60.0 / n.get("bpm", 120.0)
    if n["k"] == "slide":
        return n["sec"] + max((float(s["delay"]) + float(s["dur"])) * spb for s in n["slides"])
    return n["sec"] + float(n.get("dur", 0.0)) * spb


def onsets(notes):
    """[(time, [note indices])] for note heads, in time order."""
    by = {}
    for i, n in enumerate(notes):
        if not n.get("nohead"):
            by.setdefault(round(n["sec"], 3), []).append(i)
    return sorted(by.items())


# --------------------------------------------------------------------------------------------- tilt

def presses(notes, sim=None):
    """Per press of a note head: time, hand, x of the press, whether it is on the other hand's half,
    and for two-hand chords whether both presses are on one half.  Returns a list of dicts in time order."""
    sim = sim or player.simulate(notes)
    out = []
    for m in sorted(sim["moves"], key=lambda m: (m["t"], m["hand"])):
        if m["kind"] == "slide" or m["flag"]:
            continue
        x = player.pos_of(notes[m["i"]]["p"])[0]
        out.append({"t": m["t"], "hand": m["hand"], "x": x, "i": m["i"],
                    "wrong": x > HALF if m["hand"] == 0 else x < -HALF, "same_side": False})
    k = 0
    while k < len(out) - 1:
        a, b = out[k], out[k + 1]
        if abs(a["t"] - b["t"]) < 0.02 and a["hand"] != b["hand"]:
            if (a["x"] > HALF and b["x"] > HALF) or (a["x"] < -HALF and b["x"] < -HALF):
                a["same_side"] = b["same_side"] = True
            a["chord"] = b["chord"] = True
            k += 2
        else:
            k += 1
    return out


def tilt_windows(notes, sim=None, step=1.0):
    """Rows (start, onsets, wrong-side presses, same-side chords) for every WINDOW seconds, a second apart."""
    pr = presses(notes, sim)
    if not pr:
        return np.zeros((0, 4))
    t = np.array([p["t"] for p in pr])
    wrong = np.array([p["wrong"] for p in pr], float)
    same = np.array([0.5 * p["same_side"] for p in pr])            # each chord has two presses
    ts = np.unique(np.round(t, 3))
    rows = []
    for a in np.arange(t[0] - 1e-6, max(t[0], t[-1] - WINDOW) + step, step):
        m = (t >= a) & (t < a + WINDOW)
        rows.append((a, int(((ts >= a) & (ts < a + WINDOW)).sum()), float(wrong[m].sum()), float(same[m].sum())))
    return np.array(rows)


# ------------------------------------------------------------------------------------------ 2-1-2-1

def runs_212(notes):
    """Runs of chord, single, chord, single ... at stream speed.

    Returns a list of dicts: a (first onset index), n (onsets), t0, t1, gap (median seconds between onsets),
    plain (share of the run's notes that are plain taps: no hold, slide, touch or break), idx (note indices)."""
    on = onsets(notes)
    out = []
    k = 0
    while k < len(on) - 1:
        j = k
        while (j + 1 < len(on) and on[j + 1][0] - on[j][0] <= GAP_MAX and len(on[j][1]) in (1, 2) and len(on[j + 1][1]) in (1, 2)
               and len(on[j + 1][1]) != len(on[j][1])
               and (j == k or abs((on[j + 1][0] - on[j][0]) - (on[j][0] - on[j - 1][0])) < 0.03)):
            j += 1
        if j - k + 1 >= RUN_MIN:
            idx = [i for _, g in on[k:j + 1] for i in g]
            gaps = np.diff([t for t, _ in on[k:j + 1]])
            plain = sum(1 for i in idx if notes[i]["k"] == "tap" and not notes[i].get("br")) / len(idx)
            out.append({"a": k, "n": j - k + 1, "t0": on[k][0], "t1": on[j][0], "gap": float(np.median(gaps)), "plain": plain, "idx": idx})
            k = j + 1
        else:
            k = max(j, k + 1)
    return out


def stats_212(notes):
    on = onsets(notes)
    rs = runs_212(notes)
    n_on = max(1, len(on))
    plain = [r for r in rs if r["plain"] >= 0.9]
    return {"share": sum(r["n"] for r in rs) / n_on, "plain_share": sum(r["n"] for r in plain) / n_on,
            "longest": max([r["n"] for r in rs] or [0]), "longest_plain": max([r["n"] for r in plain] or [0]),
            "runs": len(rs), "fastest_gap": min([r["gap"] for r in rs] or [9.0])}


# ------------------------------------------------------------------------------------------ repeats

def repeats(notes, least=3):
    """Runs of onsets at stream speed that all tap one button: [(t0, n, button, note indices)] for n >= least."""
    live, out = {}, []                           # button -> [start time, last time, note indices]
    for t, g in onsets(notes):
        nxt = {}
        for i in g:
            p = notes[i]["p"]
            if notes[i]["k"] != "tap" or not isinstance(p, int):
                continue
            if p in live and t - live[p][1] <= GAP_MAX:
                nxt[p] = [live[p][0], t, live[p][2] + [i]]
            else:
                nxt[p] = [t, t, [i]]
        out += [(v[0], len(v[2]), p, v[2]) for p, v in live.items() if p not in nxt and len(v[2]) >= least]
        live = nxt
    out += [(v[0], len(v[2]), p, v[2]) for p, v in live.items() if len(v[2]) >= least]
    return sorted(out, key=lambda r: (r[0], r[2]))


def stats_repeats(notes):
    r = repeats(notes)
    n = max(1, len(onsets(notes)))
    return {"share3": sum(x[1] for x in r) / n, "share4": sum(x[1] for x in r if x[1] >= 4) / n, "longest": max([x[1] for x in r] or [0])}


# ------------------------------------------------------------------------------------------- chains

def slide_chains(notes):
    """Chains of slides where each star is tapped before the slide before it has been traced.

    Returns a list of dicts: idx (note indices of the slides), n, interval (median seconds from star to star),
    travel (shortest travel time in seconds), taps (other onsets from the first star to the last trace's end)."""
    sl = [(n["sec"], i) for i, n in enumerate(notes) if n["k"] == "slide" and not n.get("nohead")]
    sl.sort()
    def travel(n):
        spb = 60.0 / n.get("bpm", 120.0)
        return min(float(s["dur"]) for s in n["slides"]) * spb
    chains, cur = [], []
    for t, i in sl:
        if cur:
            pt, pi = cur[-1]
            if 0.05 < t - pt <= LINK_MAX and t <= _end(notes[pi]) + 0.02:
                cur.append((t, i))
                continue
            if len(cur) >= CHAIN_MIN:
                chains.append(cur)
        cur = [(t, i)]
    if len(cur) >= CHAIN_MIN:
        chains.append(cur)
    on = [t for t, _ in onsets(notes)]
    out = []
    for c in chains:
        idx = [i for _, i in c]
        t0, t1 = c[0][0], _end(notes[idx[-1]])
        stars = {round(t, 3) for t, _ in c}
        out.append({"idx": idx, "n": len(c), "t0": t0, "t1": t1, "interval": float(np.median(np.diff([t for t, _ in c]))),
                    "travel": min(travel(notes[i]) for i in idx),
                    "taps": sum(1 for t in on if t0 <= t <= t1 and round(t, 3) not in stars)})
    return out


def stats_chains(notes):
    cs = slide_chains(notes)
    dur = max(1.0, (notes[-1]["sec"] - notes[0]["sec"])) if notes else 1.0
    return {"chains": len(cs), "chain_slides": sum(c["n"] for c in cs), "longest": max([c["n"] for c in cs] or [0]),
            "fastest_interval": min([c["interval"] for c in cs] or [9.0]), "shortest_travel": min([c["travel"] for c in cs] or [9.0]),
            "per_min": 60.0 * sum(c["n"] for c in cs) / dur}


def chain_details(notes):
    """slide_chains with what makes a chain hard: how many onsets a second it carries, how fast its traces
    travel (screen radii per second), and whether it is of the umiyuri kind: each star tapped as the slide
    before it starts to move, with taps in between."""
    on = np.array([t for t, _ in onsets(notes)])
    out = []
    for c in slide_chains(notes):
        idx = c["idx"]
        sync = 0
        for a, b in zip(idx[:-1], idx[1:]):
            A = notes[a]
            spb = 60.0 / A.get("bpm", 120.0)
            sync += abs(notes[b]["sec"] - (A["sec"] + min(float(s["delay"]) for s in A["slides"]) * spb)) < 0.03
        v = []
        for a in idx:
            v.append(slide_speed(notes[a]))
        w = on[(on >= c["t0"] - 1e-3) & (on <= c["t1"] + 1e-3)]
        d = dict(c, rate=len(w) / max(0.3, c["t1"] - c["t0"]), speed=float(np.median(v)), speed_max=float(max(v)),
                 sync=sync / max(1, len(idx) - 1))
        d["umiyuri"] = d["sync"] >= 0.75 and c["taps"] >= c["n"] - 1
        out.append(d)
    return out


def slide_speed(n):
    """Fastest of a slide note's traces, in screen radii per second."""
    spb = 60.0 / n.get("bpm", 120.0)
    return max(player.slide_route(n["p"], s["segs"])[1] / max(1e-3, float(s["dur"]) * spb) for s in n["slides"])


# ----------------------------------------------------------------------------------- official reference

_ref = {}
_LOADS = [0, 8, 12, 16, 20, 24, 28, 34, 999]
# 90th percentile of official level-13 windows by onsets in the window, used until data/feel_ref.json exists
_WRONG = [3, 5, 7, 7, 8, 9, 10, 14]
_SAME = [2, 3, 4, 5, 5, 5, 4, 5]


def ref():
    """data/feel_ref.json (tools/feel.py builds it), or {} if it is not there."""
    if "r" not in _ref:
        import json, os
        f = corpus.find("feel_ref.json")
        _ref["r"] = json.load(open(f)) if os.path.exists(f) else {}
    return _ref["r"]


def level_ref(level, key, q, default):
    try:
        return float(ref()["levels"][level if level in ref()["levels"] else "13"][key][q])
    except Exception:
        return default


BUSY = 24             # onsets in five seconds: the busiest fifth of official level-13 windows
_W50, _S50 = [1, 2, 3, 3, 4, 5, 6, 8], [0, 1, 1, 1, 2, 1, 1, 1]
_W75, _S75 = [2, 4, 5, 5, 6, 7, 8, 11], [1, 2, 3, 3, 3, 3, 3, 3]


def _line(loads, level, q):
    """Per window, by its onset count: the q-th percentile (p50, p75, p90) of official windows of that load for
    presses on the other hand's half and for chords with both hands on one half."""
    level = level if level in ref().get("tilt", {}) else "13"
    r = ref().get("tilt", {}).get(level) or {}
    edges = ref().get("loads", _LOADS)
    dw, ds = {"p50": (_W50, _S50), "p75": (_W75, _S75), "p90": (_WRONG, _SAME)}[q]
    wr = [x if x is not None else dw[min(k, len(dw) - 1)] for k, x in enumerate(r.get("wrong_" + q, dw))]
    sm = [x if x is not None else ds[min(k, len(ds) - 1)] for k, x in enumerate(r.get("same_" + q, ds))]
    b = np.clip(np.searchsorted(np.array(edges[1:-1]), np.asarray(loads), side="right"), 0, len(wr) - 1)
    return np.array(wr, float)[b], np.array(sm, float)[b]


def tilt_caps(loads, level="13"):
    """For each window's onset count: the most presses on the other hand's half, and the most same-side
    chords, that nine in ten official windows of that load stay under."""
    return _line(loads, level, "p90")


def tilt_lines(tw, level="13"):
    """What a generated chart is held to, per window of tilt_windows: the 75th percentile of official windows of
    its load, and the median where the five seconds before were busy and themselves over the median.  (Official
    charts do not ease off after such a stretch; a player asked that generated ones do.)"""
    w75, s75 = _line(tw[:, 1], level, "p75")
    w50, s50 = _line(tw[:, 1], level, "p50")
    lw, ls = w75.copy(), s75.copy()
    back = int(round(WINDOW))                              # windows are a second apart
    for k in range(back, len(tw)):
        j = k - back
        if tw[j, 1] >= BUSY and (tw[j, 2] > w50[j] or tw[j, 3] > s50[j]):
            lw[k], ls[k] = w50[k], max(s50[k], 1.0)
    return lw, ls


def tilt_over(tw, level="13"):
    """Share of windows with more presses on the other hand's half, or more same-side chords, than the cap."""
    if not len(tw):
        return 0.0
    cw, cs = tilt_caps(tw[:, 1], level)
    return float(((tw[:, 2] > cw + 1e-9) | (tw[:, 3] > cs + 1e-9)).mean())


if __name__ == "__main__":
    main()

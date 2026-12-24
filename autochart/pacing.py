"""Pacing of a chart: how steady the rhythm is, how fast the fastest parts are, and
how much room there is to breathe.  All numbers are per chart; `tools/research_play.py`
collects them for official charts so generated charts can be held to the same range."""
from fractions import Fraction

import numpy as np

SUB = ["quarter", "8th", "16th", "triplet", "finer"]


def beat_class(ts):
    """Finest subdivision used inside one beat (ts = onset positions within the beat, as Fractions)."""
    c = 0
    for t in ts:
        d = Fraction(t).limit_denominator(48).denominator
        k = 0 if d == 1 else 1 if d == 2 else 2 if d == 4 else 3 if d in (3, 6, 12) else 4
        c = max(c, k)
    return c


def metrics(notes):
    on = sorted({(n["t"], n["sec"]) for n in notes if not n.get("nohead")})
    if len(on) < 8:
        return None
    tb = [x[0] for x in on]
    ts = np.array([x[1] for x in on])
    ioi = np.diff(ts)
    dur = ts[-1] - ts[0]
    out = {}
    # --- rests: time when no new note arrives
    out["rests_per_min"] = 60.0 * float((ioi >= 0.6).sum()) / dur            # gaps of 0.6 s or more
    out["rest_time_share"] = float(ioi[ioi >= 0.6].sum() / dur)
    k = np.nonzero(ioi >= 0.4)[0]
    edges = np.concatenate([[ts[0]], ts[k], ts[k + 1], [ts[-1]]]) if len(k) else np.array([ts[0], ts[-1]])
    runs = np.diff(np.concatenate([[ts[0]], ts[k + 1]])) if len(k) else np.array([dur])
    seg_start = np.concatenate([[ts[0]], ts[k + 1]])
    seg_end = np.concatenate([ts[k], [ts[-1]]])
    out["longest_no_rest_s"] = float((seg_end - seg_start).max())             # longest stretch without a 0.4 s gap
    # --- speed
    sec = np.arange(ts[0], ts[-1] + 1e-6, 0.25)
    cnt = np.searchsorted(ts, sec + 1.0) - np.searchsorted(ts, sec)
    out["onsets_per_s"] = float(len(ts) / dur)
    out["peak_onsets_per_s"] = float(cnt.max())
    out["p90_onsets_per_s"] = float(np.percentile(cnt, 90))
    out["quiet_share"] = float((cnt <= 2).mean())                             # seconds with at most 2 onsets
    out["busy_share"] = float((cnt >= 0.8 * cnt.max()).mean())                # time spent near the chart's own peak
    out["density_cv"] = float(cnt.std() / (cnt.mean() + 1e-9))
    out["fastest_gap_ms"] = float(1000 * np.percentile(ioi, 1))
    # fastest run of 4+ onsets in a row with the same spacing
    best, run = 9.0, 1
    for a, b in zip(ioi[:-1], ioi[1:]):
        run = run + 1 if abs(a - b) < 0.004 else 1
        if run >= 3:
            best = min(best, b)
    out["fastest_stream_ms"] = float(1000 * best)
    # --- steadiness
    lr = np.abs(np.log2(ioi[1:] / ioi[:-1]))
    out["gap_change_rate"] = float((lr > 0.3).mean())                         # share of gaps that differ from the one before
    beats = {}
    for t in tb:
        b = int(t)
        beats.setdefault(b, []).append(t - b)
    lo, hi = min(beats), max(beats)
    cls = np.array([beat_class(beats[b]) if b in beats else -1 for b in range(lo, hi + 1)])
    both = (cls[1:] >= 0) & (cls[:-1] >= 0)
    out["beat_switch_rate"] = float((cls[1:] != cls[:-1])[both].mean()) if both.any() else 0.0
    fast = cls >= 2
    pad = np.concatenate([[False], fast, [False]])
    starts = np.nonzero(pad[1:-1] & ~pad[:-2])[0]
    ends = np.nonzero(pad[1:-1] & ~pad[2:])[0]
    lens = ends - starts + 1
    out["fast_beat_share"] = float(fast.mean())
    out["lone_fast_beats"] = float((lens == 1).sum() / max(1, fast.sum()))    # one-beat bursts as a share of fast beats
    out["fast_run_beats"] = float(lens.mean()) if len(lens) else 0.0
    out["finer_beat_share"] = float((cls == 4).mean())                        # 32nds and other odd subdivisions
    # rhythm reuse: share of bars whose rhythm equals the bar before or the one 2 bars before
    bars = {}
    for t in tb:
        bars.setdefault(int(t // 4), set()).add(t % 4)
    keys = sorted(bars)
    same = sum(1 for b in keys if (b - 1 in bars and bars[b - 1] == bars[b]) or (b - 2 in bars and bars[b - 2] == bars[b]))
    out["bar_rhythm_repeat"] = same / max(1, len(keys))
    return out

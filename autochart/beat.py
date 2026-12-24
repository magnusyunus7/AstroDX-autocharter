"""Does the chart hit where the song hits?  From the fifth review (2026-12-15): "there are some times that feels off and
not match the beat", in a chart whose notes are all exactly on the grid.

What was off: the song leaves some beats nearly silent and hits the half beat beside them, and the chart had its doubles
and slides on the silent one.  Well-liked official 13 and 13+ charts (48 with audio) have a double or a slide on 0% of
those quiet slots (median; 5.5% for the loosest tenth), the criticised chart had 19%, the one the same player called
perfect 2.4%.  Single notes on quiet slots did not bother them (42% in both).

  heavy    a double or a slide on a quiet slot, with a loud one right beside it
  skipped  a loud hit without a note, while the quiet slots on both sides have one
  nothing  a 16th the song does not play

Song(path, first, bpm).hit(beat)   how hard the song hits there; about 1 on a clear drum hit
spots(notes, hit)                  [(beat, kind, louder beat or None)]
fix(notes, hit, bpm, keep)         moves the weight to the beat that has it
"""
import os
from collections import defaultdict
from fractions import Fraction

import numpy as np

from . import compact, flow, player

ON = os.environ.get("BEAT", "1") != "0"
QUIET, LOUD = 0.33, 0.50
# 16ths: under EMPTY the song plays nothing (official charts: 0 to 3% of their 16ths, median); under WEAK it plays little
# (12% at 13, 27% at 13+, 18% at 14; three quarters of the charts stay under about 35%)
EMPTY, WEAK, SHARE = 0.30, 0.42, 0.35
KEY = flow.key


class Song:
    """Attack strength of a song at its beats (the louder of the whole spectrum and 0.8 times the voice and melody)."""

    def __init__(self, path, first, bpm, sr=44100, hop=128):
        import librosa
        y, sr = librosa.load(path, sr=sr, mono=True)
        X = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
        f = librosa.fft_frequencies(sr=sr, n_fft=1024)
        L = np.log1p(40 * X / (np.percentile(X, 99.5) + 1e-9))

        def flux(lo, hi):
            m = L[(f >= lo) & (f < hi)]
            d = np.maximum(0, m[:, 4:] - m[:, :-4]).mean(0)
            d = np.r_[np.zeros(2), d, np.zeros(2)]
            return d / (np.percentile(d, 99) + 1e-9)
        self.all, self.mid = flux(30, 15000), flux(250, 2500)
        self.fps, self.first, self.spb = sr / hop, float(first), 60.0 / float(bpm)
        n = int((len(y) / sr - self.first) / self.spb)
        self.lag = 0.0
        self.lag = max(np.arange(-0.03, 0.031, 0.005), key=lambda d: sum(self._at(self.all, self.first + b * self.spb + d, 0.012) for b in range(max(1, n))))

    def _at(self, e, t, w=0.03):
        a, b = int((t - w) * self.fps), int((t + w) * self.fps) + 1
        return float(e[max(0, a):b].max()) if b > 0 and max(0, a) < len(e) else 0.0

    def hit(self, beat):
        t = self.first + float(beat) * self.spb + self.lag
        return max(self._at(self.all, t), 0.8 * self._at(self.mid, t))


def weight(ns):
    return sum(1.5 if n["k"] == "slide" else 1.0 for n in ns)


def _at(notes):
    T = defaultdict(list)
    for n in notes:
        T[round(float(n["t"]), 3)].append(n)
    return T


def floor(notes, hit):
    """How hard the song must hit under a 16th of this chart: EMPTY, or more when too many of them are weak."""
    h = sorted(hit(t) for t in _at(notes) if abs(t * 2 - round(t * 2)) > 0.01 and abs(t * 4 - round(t * 4)) < 0.01)
    f = EMPTY
    while True:
        left = [x for x in h if x >= f]
        weak = [x for x in left if x < WEAK]
        if len(weak) <= SHARE * len(left):
            return f
        f = weak[0] + 1e-6


def spots(notes, hit, least=WEAK):
    T, out = _at(notes), []
    for t in sorted(T):
        if abs(t * 2 - round(t * 2)) < 0.01:
            a, b, c = hit(t - 0.5), hit(t), hit(t + 0.5)
            u = t + 0.5 if c >= a else t - 0.5
            if weight(T[t]) > 1 and b < QUIET and b < 0.5 * max(a, c) and max(a, c) > LOUD:
                out.append((t, "heavy", u))
            # t is followed by a loud hit without a note, then a quiet slot with one
            if not T.get(round(t + 0.5, 3)) and T.get(round(t + 1.0, 3)) and c > 0.7 and min(b, hit(t + 1.0)) < QUIET:
                out.append((t + 0.5, "skipped", t if b < hit(t + 1.0) else t + 1.0))
        elif abs(t * 4 - round(t * 4)) < 0.01 and hit(t) < least:
            out.append((t, "nothing", None))
    return out


def _tap(p, t, spb, bpm):
    return dict(p=p, k="tap", t=Fraction(t).limit_denominator(48), sec=float(t) * spb, bpm=bpm)


def _moved(n, t, spb):
    """The same note at another beat; a slide still waits a beat and ends on a beat or half beat no sooner than before."""
    m = dict(n, t=Fraction(t).limit_denominator(48), sec=float(t) * spb)
    if n["k"] == "slide":
        z = []
        for s in n["slides"]:
            end = float(n["t"]) + float(s["delay"]) + float(s["dur"])
            dur = max(0.5, end - float(t) - float(s["delay"]))
            if abs((float(t) + float(s["delay"]) + dur) % 1) > 0.01:
                dur += 0.5
            z.append(dict(s, dur=dur))
        m["slides"] = z
    return m


def _options(T, t, kind, u):
    """[(notes that go, notes that come, cost)]"""
    here, there = T.get(round(t, 3), []), T.get(round(u, 3), []) if u is not None else []
    out = []
    if kind == "nothing":
        out.append((here, [], 0.0))
        for s in (-0.25, 0.25):                        # its partner on the 8th beside it
            g = T.get(round(t + s, 3), [])
            if len(g) == 1 and g[0]["k"] != "hold":
                out += [(here, [("tap", p, t + s)], -1.0) for p in range(1, 9) if p != g[0]["p"]]
        return out
    if kind == "skipped":
        g = T.get(round(u, 3), [])
        out.append((g, [("move", n, t) for n in g], 0.5))
        out += [([], [("tap", p, t)], 0.0) for p in range(1, 9)]
        return out
    taps = [n for n in here if n["k"] == "tap"]
    stars = [n for n in here if n["k"] == "slide"]
    for x in taps:
        if weight(here) - 1.0 <= 1.0:
            out.append(([x], [], 4.0))
            if len(there) <= 1:
                out += [([x], [("tap", p, u)], 0.0) for p in range(1, 9) if not there or p != there[0]["p"]]
                out.append(([x], [("move", x, u)], -0.3))
    if not there:
        out.append((here, [("move", n, u) for n in here], 0.0))
    if len(there) <= 2 and all(n["k"] == "tap" for n in there):
        back = there[:1]
        out.append((here + there, [("move", n, u) for n in here] + [("move", n, t) for n in back], 1.5 * max(0, len(there) - 1)))
        out.append((here + there, [("move", n, u) for n in here], 1.0 + 1.5 * len(there)))
        if len(stars) == 1 and len(here) == 1:         # the star goes to the hit, a tap takes its place
            out += [(here + there, [("move", here[0], u), ("tap", p, t)], 0.4 + 1.5 * max(0, len(there) - 1)) for p in range(1, 9)]
            out += [(here + there, [("move", here[0], u), ("move", m, u), ("tap", p, t)], 0.2) for m in there[:1] for p in range(1, 9)]
    return out


def fix(notes, hit, bpm, keep=(), cap=0.6, least=None):
    """least: how hard the song must hit under a 16th (None: floor())."""
    from . import handlm
    spb, did, left = 60.0 / bpm, defaultdict(int), []
    notes = sorted((dict(n) for n in notes), key=KEY)
    tried = set()
    least = floor(notes, hit) if least is None else least
    while True:
        todo = [s for s in spots(notes, hit, least) if (s[0], s[1]) not in tried and not flow._kept(s[0] * spb, keep) and not (s[2] is not None and flow._kept(s[2] * spb, keep))]
        if not todo:
            return notes, dict(did), left
        t, kind, u = todo[0]
        tried.add((t, kind))
        sec = t * spb
        lo, hi = compact._window(notes, sec)
        was = notes[lo:hi]
        s0 = player.simulate(was)
        j0, e0 = compact._judge(was, s0, sec)
        b0, n0, best = float(handlm.surprise(was).sum()), len(spots(was, hit, least)), None
        for go, come, cost in _options(_at(was), t, kind, u):
            new = [n for n in was if not any(n is g for g in go)]
            add = [_tap(c[1], c[2], spb, bpm) if c[0] == "tap" else _moved(c[1], c[2], spb) for c in come]
            if any(n["p"] == a["p"] and (abs(n["sec"] - a["sec"]) < 0.01 or (n["k"] != "tap" and n["sec"] < a["sec"] < flow._end(n) + 0.12) or (a["k"] == "hold" and a["sec"] < n["sec"] < flow._end(a) + 0.12)) for a in add for n in new):
                continue
            new = sorted(new + add, key=KEY)
            if len(spots(new, hit, least)) >= n0:
                continue
            s1 = player.simulate(new)
            j1, e1 = compact._judge(new, s1, sec)
            if any(a > b for a, b in zip(j1, j0)) or e1 > max(cap, e0):
                continue
            c = float(handlm.surprise(new).sum()) - b0 + cost + 2.0 * max(0, len(was) - len(new) - (kind == "nothing")) + 5.0 * max(0.0, e1 - 0.4)
            if best is None or c < best[0]:
                best = (c, new)
        if best is None:
            left.append((round(t, 2), kind))
            continue
        notes[lo:hi] = best[1]
        notes.sort(key=KEY)
        did[kind] += 1


def refill(notes, before, hit, bpm, keep=(), more=0):
    """Bars that lost notes to fix() get them back on the song's hits: empty 8ths it plays first, then partners for
    single notes on its hardest beats.  Never on a quiet slot."""
    def per(ns):
        d = defaultdict(list)
        for n in ns:
            d[int(float(n["t"]) // 4)].append(n)
        return d
    A, B, want = per(before), per(notes), {}
    for b, g in A.items():
        lost = len(g) - len(B.get(b, []))
        if lost + more > 0 and lost > 0:
            m = len({round(float(n["t"]), 3) for n in B.get(b, [])})
            want[b] = (len(g) + more, m + 1)
    n0 = len(spots(notes, hit))
    out, k = compact.fill(notes, want, lambda b: hit(b) if hit(b) >= LOUD else -1.0, bpm, keep)
    return (out, k) if len(spots(out, hit)) <= n0 else (notes, 0)

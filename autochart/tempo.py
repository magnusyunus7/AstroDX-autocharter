"""Songs whose tempo moves (played live, speeding up): follow the beat, straighten the audio to one steady tempo so
the rest of the app can chart it, and write the real tempo back into the chart bar by bar."""
from fractions import Fraction

import numpy as np

from . import audio

WIN = 8.0          # seconds of music per tempo reading
TIGHT = 220.0      # how strongly one 8th must be as long as the last ones
SMOOTH = 8         # 8ths on each side that decide where one 8th really lies


def local_tempo(env, bpm, spread=0.10, hop=0.5):
    """(times, beats a minute) around `bpm`: the tempo of every few seconds, smooth from one to the next."""
    e = audio._norm(env)
    W, H = int(WIN * audio.FPS), int(hop * audio.FPS)
    e = np.concatenate([np.zeros(W // 2), e, np.zeros(W // 2)])
    b = bpm * np.exp(np.linspace(-spread, spread, 81))
    win = np.hanning(W)
    at = np.arange(W) / audio.FPS
    waves = [np.exp(-2j * np.pi * np.outer(b * h / 60.0, at)) * win for h in (1, 2, 4)]
    S = []
    for a in range(0, len(e) - W, H):
        w = e[a:a + W]
        s = sum(g * np.abs(v @ w) for g, v in zip((0.6, 1.0, 0.6), waves))
        S.append(s / (s.mean() + 1e-9))
    S = np.array(S)
    d = np.abs(np.arange(81)[:, None] - np.arange(81)[None, :])
    pen = 0.02 * d ** 1.5
    V, back = S[0].copy(), []
    for s in S[1:]:
        q = V[:, None] - pen
        k = q.argmax(0)
        back.append(k)
        V = q[k, np.arange(81)] + s
    path = [int(V.argmax())]
    for k in back[::-1]:
        path.append(int(k[path[-1]]))
    return np.arange(len(S)) * H / audio.FPS, b[np.array(path[::-1])]


def track(env, bpm):
    """Seconds of every 8th of the song, following the tempo."""
    e = audio._norm(env)
    e = np.convolve(e, [0.25, 0.5, 1.0, 0.5, 0.25], "same")
    T, B = local_tempo(env, bpm)
    per = 30.0 / np.interp(np.arange(len(e)) / audio.FPS, T, B) * audio.FPS          # frames in an 8th
    V, back = np.zeros(len(e)), np.full(len(e), -1)
    for i in range(len(e)):
        p = per[i]
        a, z = int(i - 1.35 * p), int(i - 0.7 * p)
        V[i] = e[i]
        if a >= 0:
            j = np.arange(a, z + 1)
            q = V[j] - TIGHT * np.log((i - j) / p) ** 2
            k = int(q.argmax())
            V[i], back[i] = e[i] + q[k], j[k]
    end = int(len(e) - 1.5 * per[-1])
    i = end + int(V[end:].argmax())
    out = [i]
    while back[i] >= 0:
        i = back[i]
        out.append(i)
    raw = np.array(out[::-1], float) / audio.FPS
    # where each one really lies: a straight line through its neighbours, trusting the loud ones
    fine = []
    for t in raw:
        f = int(round(t * audio.FPS))
        a = max(1, f - 2)
        w = e[a:f + 3]
        k = a + int(w.argmax()) if len(w) else f
        k = min(max(k, 1), len(e) - 2)
        d = e[k - 1] - 2 * e[k] + e[k + 1]
        fine.append((k + (0.5 * (e[k - 1] - e[k + 1]) / d if d else 0.0), e[k]))
    at, wt = np.array([x[0] for x in fine]) / audio.FPS - audio.PHASE_LAG, np.array([max(0.05, x[1]) for x in fine])
    k = np.arange(len(at))
    y = at.copy()
    for i in k:
        j = k[max(0, i - SMOOTH):i + SMOOTH + 1]
        w = wt[j] * np.exp(-0.5 * ((j - i) / (SMOOTH / 2)) ** 2)
        for _ in range(3):
            c = np.polyfit(j - i, at[j], 1, w=np.sqrt(w))
            r = np.abs(at[j] - np.polyval(c, j - i))
            w = wt[j] * np.exp(-0.5 * ((j - i) / (SMOOTH / 2)) ** 2) / (1 + (r / 0.015) ** 2)
        y[i] = c[1]
    return np.maximum.accumulate(y)


def support(env, at):
    """Mean attack strength at the given seconds."""
    n = audio._norm(env)
    i = np.clip(np.round((np.asarray(at) + audio.PHASE_LAG) * audio.FPS).astype(int), 1, len(n) - 2)
    return float(np.maximum(np.maximum(n[i - 1], n[i]), n[i + 1]).mean())


def clean(env, at, parts=12):
    """How clearly the attacks sit on these 8ths and not between them, in the worse parts of the song (0 = not at all)."""
    at = np.asarray(at)
    v = []
    for q in np.array_split(np.arange(len(at) - 1), parts):
        v.append(support(env, at[q]) - support(env, (at[q] + at[q + 1]) / 2))
    return float(np.mean(sorted(v)[:parts // 2]))


STRAY = 0.06       # seconds a fixed tempo may be off somewhere in the song before the beat is followed instead
CLEARER = 2.5      # and the followed beat must fit this many times better in the song's worse half (steady official songs: 1.8 at most)


FOLLOW = __import__("os").environ.get("FOLLOW", "1") != "0"


def wav(y):
    """The straightened recording as a temporary file (for the steps that read one)."""
    import tempfile
    import soundfile as sf
    p = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(p, y, audio.SR)
    return p


def place(notes, bars, per=4):
    """Gives notes the second and the tempo they have when bar lines lie at `bars`; seconds count from the first."""
    for n in notes:
        m = min(int(float(n["t"]) // per), len(bars) - 2)
        d = bars[m + 1] - bars[m]
        n["sec"], n["bpm"] = float(bars[m] - bars[0] + (float(n["t"]) / per - m) * d), float(60.0 * per / d)


def follow(env, bpm):
    """(8ths in seconds, or None when a fixed tempo is right; what was measured)."""
    T2 = 30.0 / bpm
    n = len(env) / audio.FPS
    fixed = np.arange(audio.half_phase(env, bpm), n - 0.1, T2)
    e = track(env, bpm)
    d = e[(e > 0.1 * n) & (e < 0.9 * n)]                    # openings and fade-outs often have no beat to follow
    k = np.arange(len(d))
    stray = float(np.percentile(np.abs(d - np.polyval(np.polyfit(k, d, 1), k)), 95))
    a, b = clean(env, fixed), clean(env, e)
    m = {"stray": round(stray, 3), "fixed": round(a, 2), "followed": round(b, 2)}
    return (e if stray > STRAY and b > max(0.3, CLEARER * a) else None), m


class Map:
    """Steady time <-> the recording's own time."""

    def __init__(self, eighths, bpm):
        self.bpm, self.real = float(bpm), np.asarray(eighths, float)
        self.flat = np.arange(len(self.real)) * 30.0 / self.bpm
        a, z = self.real[1] - self.real[0], self.real[-1] - self.real[-2]
        n = 64                                                  # carry the first and last tempo on past the ends
        self.real = np.concatenate([self.real[0] - a * np.arange(n, 0, -1), self.real, self.real[-1] + z * np.arange(1, n + 1)])
        self.flat = np.concatenate([self.flat[0] - 30.0 / self.bpm * np.arange(n, 0, -1), self.flat, self.flat[-1] + 30.0 / self.bpm * np.arange(1, n + 1)])
        self.shift = float(np.interp(0.0, self.real, self.flat))   # steady time of the recording's start
        self.flat = self.flat - self.shift

    def to_real(self, t):
        return np.interp(t, self.flat, self.real)

    def to_flat(self, t):
        return np.interp(t, self.real, self.flat)

    def straighten(self, y):
        """The recording at a steady tempo (its pitch moves by as little as the tempo did)."""
        n = int(self.to_flat(len(y) / audio.SR) * audio.SR)
        at = self.to_real(np.arange(n) / audio.SR) * audio.SR
        return np.interp(at, np.arange(len(y)), y).astype(np.float32)

    def bars(self, offset, beats, per=4):
        """Real seconds of every bar line (and of the last one's end) for a chart starting at steady time `offset`."""
        return self.to_real(offset + np.arange(0, beats + per, per) * 60.0 / self.bpm)


def steady(y, bpm, eighths):
    """An analysis (see audio.analyze) of the straightened recording, with the map back."""
    m = Map(eighths, bpm)
    z = m.straighten(y)
    L, env, bands = audio.spectral(z)
    off = audio.bar_offset(env, bands, bpm)
    return {"y": z, "L": L, "env": env, "bands": bands, "bpm": float(bpm), "offset": float(off), "duration": len(z) / audio.SR, "candidates": [], "map": m}


def write_chart(notes, bars, per=4):
    """Like simai.write_chart, with the tempo of every bar: `bars` = real seconds of the bar lines."""
    from . import simai
    lines = simai.write_chart(notes, 100.0, end_beat=(len(bars) - 1) * per - 1).split("\n")
    out = []
    for m, s in enumerate(lines):
        if s.startswith("(100)"):
            s = s[5:]
        if s.startswith("{") and m + 1 < len(bars):
            s = "(%.4f)" % (60.0 * per / (bars[m + 1] - bars[m])) + s
        out.append(s)
    return "\n".join(out)


def bars_of(bpms, end):
    """Seconds (from the first bar line) of the bar lines of a parsed chart: bpms = [(beat, bpm)], end = last beat."""
    out, t, k, bpm = [0.0], 0.0, 0, bpms[0][1]
    for m in range(int(end // 4) + 2):
        while k < len(bpms) and bpms[k][0] <= m * 4 + 1e-6:
            bpm, k = bpms[k][1], k + 1
        t += 240.0 / bpm
        out.append(t)
    return np.array(out)


def body(notes, info, bpm):
    """The &inote text for a chart that was parsed with simai.parse_chart: its own tempo, bar by bar if it moves."""
    from . import simai
    if len({round(b, 3) for _, b in info["bpms"]}) < 2:
        return simai.write_chart(notes, bpm)
    return write_chart(notes, bars_of(info["bpms"], max(float(n["t"]) for n in notes) + 8))


def source(song, first, bpm, info, end):
    """(audio file at a steady tempo, where its first bar starts, its tempo, whether the file is temporary)."""
    if len({round(b, 3) for _, b in info["bpms"]}) < 2:
        return song, first, bpm, False
    bars = first + bars_of(info["bpms"], end)
    k = np.arange((len(bars) - 1) * 8 + 1)
    m = Map(np.interp(k / 8.0, np.arange(len(bars)), bars), bpm)
    return wav(m.straighten(audio.load_audio(song))), float(m.to_flat(bars[0])), bpm, True

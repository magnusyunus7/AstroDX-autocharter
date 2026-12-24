"""How heavy each bar of a song sounds, and how heavy its chart is there.

A chart that is equally busy from start to end is tiring in the quiet parts and dull in the loud ones.  This
compares the two bar by bar.  What a sound is worth in notes was learned from official 13+ to 14+ charts that
have audio (`tools/energy.py learn` writes energy_model.npz).

Load of a bar = hand work per second: every press 1 (a pair 2), a break .15 more, a tracing hand 1 a beat, and
a press within 175 ms of the one before counts up to half again.
"""
import numpy as np

from . import corpus

FOLLOWS = (.47, .68)         # official 14+ charts, middle half: how closely load follows the sound (correlation)
RATIO = (1.72, 2.51)         # ... and how many times the load of the quietest quarter the loudest one carries
MIN_BARS = 16


def sound(path, edges):
    """One row of sound features per span between edges (seconds)."""
    import librosa
    y, sr = librosa.load(path, sr=22050)
    hop = 512
    X = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    return feats(X, librosa.fft_frequencies(sr=sr, n_fft=2048), sr / hop, edges)


def feats(X, f, fps, edges):
    """[loudness, onset strength, low band, mid band, high band, brightness, strong onsets a second] per span."""
    L = np.log1p(40 * X / np.percentile(X, 99.5))
    fl = np.r_[0, np.maximum(0, np.diff(L, axis=1)).mean(0)]
    P = X ** 2
    db = lambda v: 10 * np.log10(v + 1e-9)
    bands = [P[(f >= a) & (f < b)].sum(0) for a, b in ((20, 150), (150, 1000), (1000, 4000), (4000, 11000))]
    total = sum(bands)
    bright = (X * f[:, None]).sum(0) / (X.sum(0) + 1e-9)
    w = int(.12 * fps) + 1
    top = np.array([fl[max(0, i - w):i + w + 1].max() for i in range(len(fl))])
    peak = (fl == top) & (fl > 1.35 * np.convolve(fl, np.ones(4 * w) / (4 * w), "same"))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        s = slice(max(0, int(a * fps)), max(int(a * fps) + 1, int(b * fps)))
        if s.start >= X.shape[1] - 1:
            rows.append([np.nan] * 7)
            continue
        rows.append([db(total[s].mean()), fl[s].mean(), db(bands[0][s].mean()), db(bands[1][s].mean()),
                     db(bands[3][s].mean()), bright[s].mean() / 1000, (fl[s] * peak[s]).sum() / (b - a)])
    return np.array(rows)


def load(notes, edges):
    """Hand work a second in each span between edges (seconds, on the chart's own clock)."""
    at = {}
    for n in notes:
        if not n.get("nohead"):
            at.setdefault(round(n["sec"], 3), []).append(n)
    events, last = [], -9
    for t in sorted(at):
        k = len(at[t])
        v = k + .15 * sum(bool(n.get("br")) for n in at[t])
        if t - last < .175:
            v += .5 * k * min(1, (.175 - (t - last)) / .115)
        last = t
        events.append((t, v))
    for n in notes:
        for s in n.get("slides") or []:
            beat = 60 / n["bpm"]
            a, d = n["sec"] + float(s["delay"]) * beat, float(s["dur"]) * beat
            m = max(1, int(d / .1))
            events += [(a + d * (i + .5) / m, d / beat / m) for i in range(m)]
    T, V = np.array([e[0] for e in events]), np.array([e[1] for e in events])
    return np.array([V[(T >= a - .01) & (T < b - .01)].sum() / (b - a) for a, b in zip(edges[:-1], edges[1:])])


def z(v):
    return (v - np.nanmean(v, 0)) / (np.nanstd(v, 0) + 1e-6)


def smooth(v, k=3):
    v = np.asarray(v, float)
    w = np.array([1, 2, 1]) / 4 if k == 3 else np.ones(k) / k
    if v.ndim == 1:
        return np.convolve(np.pad(v, (k // 2, k // 2), "edge"), w, "valid")
    p = np.pad(v, ((k // 2, k // 2), (0, 0)), "edge")
    return np.array([np.convolve(p[:, i], w, "valid") for i in range(v.shape[1])]).T


def design(F):
    """Features of a bar against the whole song, and against the four bars before it."""
    Z = z(F)
    prev = np.array([Z[max(0, i - 4):i].mean(0) if i else Z[0] for i in range(len(Z))])
    pos = np.linspace(0, 1, len(Z))[:, None]
    return np.hstack([smooth(Z), Z - prev, pos, pos ** 2])


def wanted(F):
    m = np.load(corpus.find("energy_model.npz"))
    return (design(F) - m["m"]) @ m["w"] + float(m["y0"])


def compare(notes, track, first, F=None, phrase=4):
    """The load the sound asks for and the load the chart has, bar by bar, both as a share of the song's mean.

    first: where the chart's clock starts in the audio (&first).  None if the chart is too short to say anything."""
    bar = 240 / notes[0]["bpm"]
    k = int(np.ceil((max(n["sec"] for n in notes) + .01) / bar))
    edges = np.arange(k + 1) * bar
    if k < MIN_BARS:
        return None
    if F is None:
        F = sound(track, edges + first)
    F = F[:k]
    good = np.isfinite(F).all(1)
    if good.sum() < MIN_BARS:
        return None
    k = int(np.nonzero(good)[0][-1]) + 1              # the chart may run a bar past the audio
    F, edges = F[:k], edges[:k + 1]
    L = load(notes, edges)
    S = z(wanted(F))
    have = L / L.mean()
    want = np.interp(S, (-2.5, -1.2, 0, 1.2, 2), (.15, .5, 1, 1.4, 1.65))
    want /= want.mean()
    K = k // phrase
    by = lambda v: np.array([v[phrase * a:phrase * a + phrase].mean() for a in range(K)])
    s, h, d = by(want), by(have), np.diff(by(S))
    order = np.argsort(s)
    m = max(1, K // 4)
    return dict(want=want, have=have, S=S, F=F, L=L, bar=bar, s=s, h=h, d=d, q=np.diff(h), up=d > .6, down=d < -.6,
                r=float(np.corrcoef(S, smooth(L))[0, 1]), ratio=float(h[order[-m:]].mean() / max(1e-6, h[order[:m]].mean())))


def steps(c):
    """Two-bar steps where the sound clearly rises and the chart gets lighter, or the reverse: [(bar index, rises, before, after)]."""
    S, H = np.asarray(c["S"]), c["have"]
    k = len(S) // 2
    s = np.array([S[2 * a:2 * a + 2].mean() for a in range(k)])
    h = np.array([H[2 * a:2 * a + 2].mean() for a in range(k)])
    out = []
    for a in range(k - 1):
        up, more = s[a + 1] - s[a], h[a + 1] - h[a]
        if (up > .45 and more < -.1) or (up < -.45 and more > .1):
            out.append((2 * a + 2, bool(up > 0), float(h[a]), float(h[a + 1])))
    return out


def places(c, base=1):
    """steps() as text, with bars counted from `base`."""
    return ["bars %d-%d: %s %.2f -> %.2f" % (b + base, b + base + 1, "sound rises, chart drops" if up else "sound calms, chart grows", x, y)
            for b, up, x, y in steps(c)]

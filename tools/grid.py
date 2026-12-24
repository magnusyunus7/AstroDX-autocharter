"""What each song does on every 16th: drums, voice, loudness, and which bars come back.

    python tools/grid.py            all nine songs -> data/grid/<key>.npz
    G = grid.load("lev"); G.hit[slot]  (slot = 16th from beat 0)   G.sec(beat)   G.like[bar, bar]
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from autochart import simai

SONGS = {"ell": "L", "ln": "lnguistics", "ent": "Precipitation at the Entrance II", "perek": "PEREK", "hava": "Hava Nagila", "kon": "KONSPIRASI", "eeee": "EEEE A", "jeans": "jeans", "lev": "Levitate", "girls": "girls.exe", "nackal": "NACKAL (Mama Papa Larang)", "senggol": "Senggol Bacok Rewel Cipok", "amba": "Ambatukam Termuwani", "chlor": "Chlorine", "jeans14": "jeans", "lev14": "Levitate"}
LEVEL = {"ell": "14+", "ln": "14+", "ent": "14+", "perek": "13+", "hava": "13+", "kon": "13+", "eeee": "13", "jeans": "13+", "lev": "14", "girls": "14", "nackal": "13+", "senggol": "15", "amba": "13+", "chlor": "14", "jeans14": "14", "lev14": "14"}


class Grid:
    def __init__(s, key):
        z = np.load("data/grid/%s.npz" % key); s.key = key; s.bp = [tuple(x) for x in z["bpms"]]; s.first = float(z["first"]); s.dur = float(z["dur"])
        for k in ("hit", "low", "mid", "high", "loud", "like"): setattr(s, k, z[k])
        s.bars = len(s.hit) // 16; s.end = int(z["end"])

    def sec(s, beat):
        """seconds from the first beat"""
        t = 0.0; b = float(beat)
        for i, (a, v) in enumerate(s.bp):
            e = s.bp[i + 1][0] if i + 1 < len(s.bp) else 1e9
            if b <= e: return t + (b - a) * 60 / v
            t += (e - a) * 60 / v

    def bpm(s, beat): return [v for a, v in s.bp if a <= float(beat) + 1e-6][-1]


def load(key): return Grid(key)


def tempo(key):
    m = open("out/%s/maidata.txt" % SONGS[key], encoding="utf-8").read()
    first = float(re.search(r"&first=([0-9.]+)", m).group(1)); n, info = simai.parse_chart(m.split("&inote_5=")[1]); b = []
    for a, v in info["bpms"]:
        if not b or abs(v - b[-1][1]) > 1e-6: b.append((float(a), float(v)))
    return first, b


def make(key):
    import librosa
    first, bp = tempo(key); d = "out/%s/track.mp3" % SONGS[key]; d = d if os.path.exists(d) else d[:-3] + "ogg"
    y, sr = librosa.load(d, sr=22050, mono=True); hop = 128; X = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)); fr = librosa.fft_frequencies(sr=sr, n_fft=1024)
    L = np.log1p(40 * X / (np.percentile(X, 99.5) + 1e-9)); fps = sr / hop

    def flux(lo, hi):
        m = L[(fr >= lo) & (fr < hi)]; v = np.r_[np.zeros(2), np.maximum(0, m[:, 4:] - m[:, :-4]).mean(0), np.zeros(2)]; return v / (np.percentile(v, 99) + 1e-9)
    E = {"all": flux(30, 11000), "low": flux(30, 160), "mid": flux(250, 2500), "high": flux(5000, 11000)}
    g = Grid.__new__(Grid); g.bp = bp; dur = len(y) / sr; nb = 0
    while first + g.sec((nb + 1) * 4) < dur: nb += 1
    at = lambda e, t, w=.03: float(e[max(0, int((t - w) * fps)):int((t + w) * fps) + 1].max(initial=0))
    T = np.array([first + g.sec(i / 4) for i in range(nb * 16)])
    lag = max(np.arange(-.03, .031, .005), key=lambda q: sum(at(E["all"], t + q, .012) for t in T[::4]))
    R = {k: np.array([at(e, t + lag) for t in T]) for k, e in E.items()}
    hit = np.maximum(R["all"], .8 * R["mid"])
    rms = np.sqrt(np.convolve(y ** 2, np.ones(2048) / 2048, "same")); loud = np.array([rms[int(t * sr):int((t + (g.sec(4 * (i // 16) + 4) - g.sec(4 * (i // 16))) / 16) * sr)].mean() if t * sr < len(rms) else 0 for i, t in enumerate(T)])
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512); M = librosa.feature.mfcc(y=y, sr=sr, hop_length=512, n_mfcc=13); M = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-6)
    V = []
    for b in range(nb):
        v = []
        for q in range(8):
            i, j = [int((first + g.sec(4 * b + q / 2 + o)) * sr / 512) for o in (0, .5)]
            c = C[:, i:max(i + 1, j)].mean(1); v += list((c - c.mean()) / (c.std() + 1e-6)); v += list(.6 * M[:, i:max(i + 1, j)].mean(1))
        h = hit[16 * b:16 * b + 16]; v += list(2.5 * (h - h.mean()) / (h.std() + 1e-6)); V.append(v)
    V = np.array(V); V -= V.mean(0); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    end = max(i for i in range(len(hit)) if hit[i] > .3)
    os.makedirs("data/grid", exist_ok=True); np.savez("data/grid/%s.npz" % key, hit=hit, low=R["low"], mid=R["mid"], high=R["high"], loud=loud / (np.percentile(loud, 95) + 1e-9), like=V @ V.T, first=first, bpms=np.array(bp), dur=dur, end=end)
    return "%-8s first %.3f  %d tempo(s) %.1f  bars %d  last hit bar %d+%.2f  16ths the song plays %.0f%%" % (key, first, len(bp), bp[0][1], nb, end // 16, end % 16 / 4, 100 * np.mean(hit[1::2] > .42))


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(9) as p:
        for r in p.imap_unordered(make, SONGS): print(r)

"""python tools/sound_patterns.py [make]   which pattern official 14 and 14+ charts put on which sound (charts with audio in data/audio) -> data/sound_patterns.pkl; without "make" prints the tables"""
import sys, os, pickle, warnings, collections
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
OUT = "data/sound_patterns.pkl"; HOP = 220; SR = 22050; FPS = SR / HOP
def sounds(path):
    """curves of a song: how hard kick, snare, hat and pitched sounds start; loudness; the clearest pitch; how long tones ring"""
    import librosa
    from scipy.ndimage import median_filter
    y, _ = librosa.load(path, sr=SR); S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)).astype(np.float32); f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    H = median_filter(S, size=(1, 21)); Pc = median_filter(S, size=(17, 1)); m = H ** 2 / (H ** 2 + Pc ** 2 + 1e-9); ref = np.percentile(S, 99.5)
    lg = lambda X: np.log1p(40 * X / ref)
    def flux(X, lo, hi):
        q = lg(X[(f >= lo) & (f < hi)]); return np.r_[0, np.maximum(0, q[:, 2:] - q[:, :-2]).mean(0), 0]
    pe, ha = S * (1 - m), S * m
    B = np.abs(librosa.stft(y, n_fft=4096, hop_length=HOP)).astype(np.float32); fb = librosa.fft_frequencies(sr=SR, n_fft=4096); i = (fb > 230) & (fb < 2400); fb = fb[i]; B = B[i]
    return dict(kick=flux(S, 30, 130), snare=flux(pe, 180, 5000), hat=flux(pe, 7000, 11000), tone=flux(ha, 230, 4000), loud=lg(S).mean(0), high=lg(S[f > 6000]).mean(0), B=B, fb=fb, all=flux(S, 30, 11000))
def at(v, t, w=.025): return float(v[max(0, int((t - w) * FPS)):int((t + w) * FPS) + 2].max(initial=0))
def pitch(s, t):
    a = int((t + .03) * FPS); c = s["B"][:, a:a + 5].mean(1)
    if not len(c) or c.max() <= 0: return None
    c = c / np.sqrt(s["fb"]) ; j = int(c.argmax()); return 12 * np.log2(s["fb"][j] / 440) + 69, float(c[j] / (np.median(c) + 1e-9)), j
def ring(s, t, j):
    a = int((t + .04) * FPS); v = s["B"][max(0, j - 1):j + 2, a:a + int(2 * FPS)].max(0); 
    if len(v) < 5: return 0
    r = np.convolve(v, np.ones(5) / 5, "same"); k = np.where(r < .45 * r[:8].max())[0]; return (k[0] if len(k) else len(r)) / FPS
def groups(notes):
    T = collections.defaultdict(list)
    for x in notes: T[round(float(x["sec"]), 4)].append(x)
    return [(t, T[t]) for t in sorted(T)]
def label(g, first=0.0):
    """pattern of every moment of a chart: what is hit, and the figure of the run it sits in"""
    o = []
    for i, (t, v) in enumerate(g):
        ks = [x["k"] for x in v]; st = [x for x in v if x.get("slides")]; bt = [x["p"] for x in v if isinstance(x["p"], int) and x["k"] != "touch"]
        d = dict(t=t, n=len(v), star=len(st), hold=sum(k in ("hold", "thold") for k in ks), touch=sum(k in ("touch", "thold") for k in ks), brk=any(x.get("br") for x in v), p=bt, beat=float(v[0]["t"]), bpm=v[0]["bpm"], run=None)
        o.append(d)
    for i in range(1, len(o) - 1):
        a, b, c = o[i - 1:i + 2]; g1, g2 = b["t"] - a["t"], c["t"] - b["t"]
        if max(g1, g2) > .135 or abs(g1 - g2) > .012 or not (len(a["p"]) == len(b["p"]) == len(c["p"]) == 1): continue
        p, q, r = a["p"][0], b["p"][0], c["p"][0]; s1, s2 = (q - p + 4) % 8 - 4, (r - q + 4) % 8 - 4
        k = "jack" if s1 == 0 or s2 == 0 else "trill" if p == r else "sweep" if s1 == s2 and abs(s1) == 1 else "zigzag" if s1 * s2 < 0 else "wide"
        for z in (a, b, c): z["run"] = z["run"] or k
        b["run"] = k
    return o
def row(a):
    from autochart import corpus
    cid, path, first, notes, lev, title = a; s = sounds(path); g = label(groups(notes)); ref = {k: np.percentile([at(s[k], first + z["t"]) for z in g], 90) + 1e-9 for k in ("kick", "snare", "hat", "tone", "all")}; R = []; last = None; L = np.percentile(s["loud"], (10, 90))
    for z in g:
        t = first + z["t"]; q = {k: at(s[k], t) / ref[k] for k in ref}; pt = pitch(s, t); i = int(t * FPS); z.update(q); z["cid"] = cid; z["lev"] = lev
        z["pitch"], z["clear"], z["ring"] = (pt[0], pt[1], ring(s, t, pt[2]) * z["bpm"] / 60) if pt else (None, 0, 0); z["loudness"] = float((s["loud"][i:i + 40].mean() - L[0]) / (L[1] - L[0] + 1e-9)) if i + 40 < len(s["loud"]) else 0
        z["wash"] = float(s["high"][i + 12:i + 45].mean() / (s["high"][max(0, i - 30):max(1, i - 3)].mean() + 1e-3)) if i + 45 < len(s["high"]) else 1
        sp = 60 / z["bpm"] / 4; z["dense"] = sum(at(s["all"], t + k * sp, .018) / ref["all"] > .45 for k in range(-3, 4)); R.append(z)
    return R
def make():
    import json
    from multiprocessing import Pool
    from autochart import corpus
    I = json.load(open("data/audio/index.json", encoding="utf-8")); J = [(c["cid"], "data/audio/" + I[str(c["cid"])]["file"], float(I[str(c["cid"])].get("first", c["first"])), c["notes"], c["level"], c["title"]) for c in corpus.load() if c["level"] in ("14", "14+") and str(c["cid"]) in I]
    with Pool(6) as p: R = p.map(row, J, chunksize=2)
    pickle.dump(R, open(OUT, "wb")); print(len(R), "charts,", sum(map(len, R)), "moments")
if __name__ == "__main__" and "make" in sys.argv: make()
def show():
    R = [z for r in pickle.load(open(OUT, "rb")) for z in r]; N = len(R)
    big = lambda z, k: z[k] > .75
    SND = {"kick + snare/crash together": lambda z: big(z, "kick") and big(z, "snare") and big(z, "hat"), "kick, little above it": lambda z: big(z, "kick") and z["snare"] < .5, "snare or clap, no kick": lambda z: big(z, "snare") and z["kick"] < .4,
           "hat only": lambda z: z["hat"] > .6 and z["snare"] < .45 and z["kick"] < .4, "pitched sound, soft drums": lambda z: big(z, "tone") and z["snare"] < .5 and z["kick"] < .5, "weak sound": lambda z: max(z["kick"], z["snare"], z["hat"], z["tone"]) < .4,
           "tone that rings a beat or more": lambda z: z["ring"] >= 1 and z["clear"] > 8 and z["tone"] > .6, "crash that washes out": lambda z: z["wash"] > 1.6 and z["hat"] > .7, "16th-dense passage": lambda z: z["dense"] >= 6, "sparse passage": lambda z: z["dense"] <= 2, "loudest tenth": lambda z: z["loudness"] > 1.0, "quiet quarter": lambda z: z["loudness"] < .35}
    PAT = {"single": lambda z: z["n"] == 1 and not z["star"] and not z["hold"] and not z["touch"], "double": lambda z: z["n"] > 1, "star": lambda z: z["star"] > 0, "twin star": lambda z: z["star"] > 1, "hold": lambda z: z["hold"] > 0, "touch": lambda z: z["touch"] > 0, "break": lambda z: z["brk"], "in a run": lambda z: z["run"] is not None}
    pr = lambda q, d: " ".join("%s %5.1f%% (x%.2f)" % (n, 100 * np.mean([f(z) for z in q]), np.mean([f(z) for z in q]) / max(1e-9, np.mean([f(z) for z in R]))) for n, f in d.items())
    print("all", N, pr(R, PAT))
    for n, f in SND.items(): q = [z for z in R if f(z)]; print("%-30s %6d  %s" % (n, len(q), pr(q, PAT)))
    run = [z for z in R if z["run"]]; F = {k: (lambda z, k=k: z["run"] == k) for k in ("trill", "sweep", "zigzag", "wide", "jack")}
    print("\nfigure inside runs, by sound; all runs", len(run), " ".join("%s %.0f%%" % (k, 100 * np.mean([f(z) for z in run])) for k, f in F.items()))
    # pitch of the run: does the sound alternate, repeat, climb?
    T = collections.defaultdict(list); D = collections.Counter(); up = []; rep = []
    for a, b, c in zip(R, R[1:], R[2:]):
        if not (a["cid"] == b["cid"] == c["cid"] and b["run"] and all(z["pitch"] and z["clear"] > 6 for z in (a, b, c)) and c["t"] - a["t"] < .28): continue
        d1, d2 = b["pitch"] - a["pitch"], c["pitch"] - b["pitch"]; e = c["pitch"] - a["pitch"]
        k = "same pitch three times" if abs(d1) < .6 and abs(d2) < .6 else "two pitches in turn" if abs(e) < .6 and abs(d1) > .9 else "climbing" if d1 > .6 and d2 > .6 else "falling" if d1 < -.6 and d2 < -.6 else "other"
        T[k].append(b["run"])
    for k, v in T.items(): c = collections.Counter(v); print("%-24s %6d  %s" % (k, len(v), " ".join("%s %.0f%%" % (x, 100 * c[x] / len(v)) for x in F)))
    X = {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 3, 7: 2, 8: 1}   # 1 = top row, 4 = bottom row
    for a, b in zip(R, R[1:]):
        if a["cid"] != b["cid"] or not (len(a["p"]) == len(b["p"]) == 1 and a["pitch"] and b["pitch"] and min(a["clear"], b["clear"]) > 8 and b["t"] - a["t"] < .4): continue
        d = b["pitch"] - a["pitch"]; h = X[a["p"][0]] - X[b["p"][0]]
        if abs(d) < .5: rep.append((a["p"][0] == b["p"][0]))
        elif abs(d) > 1.5 and h: up.append((d > 0) == (h > 0)); D["n"] += 1
    base = np.mean([a["p"] == b["p"] for a, b in zip(R, R[1:]) if a["cid"] == b["cid"] and len(a["p"]) == len(b["p"]) == 1 and b["t"] - a["t"] < .4])
    print("\nsame button again: %.1f%% when the pitch repeats, %.1f%% overall; button moves up the screen when the pitch rises: %.1f%% (%d pairs; 50%% = no link)" % (100 * np.mean(rep), 100 * base, 100 * np.mean(up), len(up)))
    # what a slide's travel sits on
    G = collections.defaultdict(list)
    for z in R: G[z["cid"]].append(z)
    dn = lambda q: "kick %.2f snare %.2f hat %.2f tone %.2f ring %.2f" % tuple(np.median([z[k] for z in q]) for k in ("kick", "snare", "hat", "tone", "ring"))
    for n in ("single", "double", "star", "twin star", "hold", "touch", "break"): print("%-10s sits on: %s" % (n, dn([z for z in R if PAT[n](z)])))
    for s, w in (("bar line", 0), ("beat", 1), ("off-beat 8th", 2), ("16ths", 3)):
        q = [z for z in R if ((z["beat"] % 4 < .01) if w == 0 else (z["beat"] % 1 < .01 and z["beat"] % 4 > .01) if w == 1 else abs(z["beat"] % 1 - .5) < .01 if w == 2 else min(abs(z["beat"] % 1 - .25), abs(z["beat"] % 1 - .75)) < .01)]; print("%-14s %6d %s" % (s, len(q), pr(q, PAT)))
if __name__ == "__main__" and "make" not in sys.argv: show()

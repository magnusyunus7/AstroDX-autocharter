"""Which pattern sits on which sound, measured on official charts lined up with their own audio.

    python tools/l2_soundfit.py [LEVELS=13+,14,14+]     prints the table, keeps the raw rows in data/l2_soundfit.pkl

For every moment of a chart: what the song does there (drum low / mid / high attack, how long the sound rings on, how loud,
whether the song itself runs on in 16ths, whether the pitch stays or moves), against what the charter wrote there.
Everything is ranked inside its own song first, so loud songs do not count more than quiet ones.
"""
import json, os, pickle, sys
sys.path.insert(0, os.environ.get("AUTOCHART", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
OUT = os.environ.get("SOUNDFIT_OUT", "data/l2_soundfit.pkl")
F = ("low", "mid", "high", "ring", "loud", "tone", "runs", "same", "gap")
SR, HOP, N = 22050, 256, 1024


def sound(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True); X = np.abs(librosa.stft(y, n_fft=N, hop_length=HOP)); fr = librosa.fft_frequencies(sr=SR, n_fft=N)
    L = np.log1p(40 * X / (np.percentile(X, 99.5) + 1e-9))
    def fx(a, b): m = L[(fr >= a) & (fr < b)]; return np.r_[0, np.maximum(0, m[:, 2:] - m[:, :-2]).mean(0), 0]
    M = librosa.feature.chroma_stft(S=X[:, :] ** 2, sr=SR, n_fft=N)
    band = (fr > 180) & (fr < 4000); E = X[band].mean(0); gm = np.exp(np.log(X[band] + 1e-9).mean(0)); C = (X[band] * np.log2(fr[band] / 180)[:, None]).sum(0) / (X[band].sum(0) + 1e-9)
    return dict(low=fx(30, 160), mid=fx(250, 2500), high=fx(5000, 11000), all=fx(30, 11000), E=E, tone=1 - gm / (E + 1e-9), chroma=M / (np.linalg.norm(M, axis=0) + 1e-9), cen=C, rms=np.sqrt((X ** 2).mean(0)))


def rank(v): v = np.asarray(v, float); return np.argsort(np.argsort(v)) / max(1, len(v) - 1)


def one(a):
    path, first, lev, c = a
    try: s = sound(path)
    except Exception as e: return None
    fps = SR / HOP; n = [x for x in c["notes"] if not (x["k"] == "slide" and x.get("nohead"))]; T = {}
    for x in n: T.setdefault(round(first + x["sec"], 4), []).append(x)
    ts = sorted(T); last = len(s["all"]) - 60; ts = [t for t in ts if .1 < t and t * fps < last]
    if len(ts) < 150: return None
    i = lambda t: int(round(t * fps)); pk = lambda e, t: float(e[max(0, i(t) - 2):i(t) + 3].max()); av = lambda e, t, u: float(e[i(t):max(i(t) + 1, i(u))].mean())
    q = np.quantile([pk(s["all"], t) for t in ts], .35); rows = {k: [] for k in F}
    for t in ts:
        b = 60 / T[t][0]["bpm"]; 
        while b > .62: b /= 2
        while b < .29: b *= 2
        for k in ("low", "mid", "high"): rows[k].append(pk(s[k], t))
        rows["ring"].append(av(s["E"], t + .16, t + .45) / (av(s["E"], t, t + .07) + 1e-9)); rows["loud"].append(av(s["rms"], t - .4, t + .4)); rows["tone"].append(av(s["tone"], t + .02, t + .12))
        rows["runs"].append(np.mean([pk(s["all"], t + j * b / 4) > q for j in (-3, -2, -1, 1, 2, 3)]))
        rows["same"].append(float(s["chroma"][:, i(t) + 2:i(t) + 6].mean(1) @ s["chroma"][:, i(t - b / 4) + 2:i(t - b / 4) + 6].mean(1)))
        g = b / 4
        while g < 2 * b and pk(s["all"], t + g) <= q: g += b / 4
        rows["gap"].append(g / b)
    R = np.stack([rank(rows[k]) for k in F], 1); B = [T[t] for t in ts]; ix = {t: j for j, t in enumerate(ts)}
    lab = [set() for _ in ts]; beat = np.array([60 / x[0]["bpm"] for x in B])
    for j, x in enumerate(B):
        ks = {y["k"] for y in x}; h = [y for y in x if y["k"] in ("hold", "thold")]; sl = [y for y in x if y["k"] == "slide"]
        if any(y.get("br") for y in x): lab[j].add("break")
        if len(x) >= 2 and ks <= {"tap", "hold", "slide"} : lab[j].add("double")
        if h and max(y["dur"] for y in h) >= .5: lab[j].add("hold")
        if h and max(y["dur"] for y in h) >= 1.5: lab[j].add("long hold")
        if sl: lab[j].add("slide star")
        if "touch" in ks: lab[j].add("touch")
        if ks == {"tap"} and len(x) == 1: lab[j].add("tap")
    # where slides start to move and where they land: what sounds there
    ex = {"slide moves": [], "slide lands": []}
    pos = [y["p"] if len(x) == 1 and isinstance((y := x[0])["p"], int) and y["k"] in ("tap", "hold", "slide") else None for x in B]
    j = 0; runs = []
    while j < len(ts) - 2:
        if pos[j] is None: j += 1; continue
        g = ts[j + 1] - ts[j]; e = j + 1
        while e < len(ts) and pos[e] is not None and abs((ts[e] - ts[e - 1]) - g) < .012: e += 1
        if e - j >= 4 and g < .17:
            p = pos[j:e]; d = [((b - a + 4) % 8) - 4 for a, b in zip(p, p[1:])]; m = len(d); w = {}
            for r in range(m):
                k = "one button" if d[r] == 0 else None
                if k is None and r + 1 < m and d[r] == -d[r + 1] and (r + 2 >= m or d[r + 2] == d[r] or r and d[r - 1] == -d[r]): k = "trill"
                if k is None and r + 1 < m and d[r] == d[r + 1] and abs(d[r]) == 1: k = "stairs"
                if k is None and r and d[r] == d[r - 1] and abs(d[r]) == 1: k = "stairs"
                w[r] = k or "mixed run"
            fast = "32nd burst" if g < .092 else None
            for r in range(m):
                lab[j + r].add(fast or w[r])
                if not fast: lab[j + r].add("16th run")
            cen = [float(np.mean(s["cen"][i(t) + 1:i(t) + 6])) for t in ts[j:e]]; y = [-np.cos(np.pi / 8 * (2 * v - 1)) * -1 for v in p]
            for r in range(m):
                if w[r] in ("stairs", "trill", "mixed run", "one button") and not fast: runs.append((w[r], cen[r + 1] - cen[r], y[r + 1] - y[r], d[r]))
        j = max(e - 1, j + 1)
    return dict(cid=c["cid"], title=c["title"], lev=lev, bpm=float(60 / np.median(beat)), R=R, lab=lab, runs=runs)


def main(levels):
    from multiprocessing import Pool
    from autochart import corpus
    C = {str(c["cid"]): c for c in corpus.load()}; M = json.load(open("data/audio/index.json", encoding="utf-8"))
    A = [("data/audio/" + m["file"], m["first"], C[k]["level"], C[k]) for k, m in M.items() if k in C and C[k]["level"] in levels]
    with Pool(9) as p: D = [r for r in p.imap_unordered(one, A, chunksize=2) if r]
    pickle.dump(D, open(OUT, "wb")); return D


def table(D, keep=lambda d: True):
    from collections import defaultdict
    Z = defaultdict(list); cnt = defaultdict(int)
    for d in D:
        if not keep(d): continue
        base = d["R"].mean(0)
        for l in set().union(*d["lab"]):
            m = np.array([l in x for x in d["lab"]]); cnt[l] += int(m.sum())
            if m.sum() >= 8: Z[l].append(d["R"][m].mean(0) - base)
    print("%-12s %6s %5s  " % ("written as", "notes", "songs") + " ".join("%7s" % f for f in F))
    for l in ("tap", "double", "break", "hold", "long hold", "slide star", "touch", "16th run", "trill", "stairs", "mixed run", "one button", "32nd burst"):
        if len(Z[l]) < 5: print("%-12s %6d %5d  too few" % (l, cnt[l], len(Z[l]))); continue
        z = np.array(Z[l]); mu = 100 * z.mean(0); t = z.mean(0) / (z.std(0, ddof=1) / np.sqrt(len(z)) + 1e-9)
        print("%-12s %6d %5d  " % (l, cnt[l], len(z)) + " ".join("%+5.0f%s" % (a, "**" if abs(b) > 4 else "* " if abs(b) > 2.6 else "  ") for a, b in zip(mu, t)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); lv = (sys.argv[1] if len(sys.argv) > 1 else "13+,14,14+").split(",")
    D = pickle.load(open(OUT, "rb")) if os.path.exists(OUT) else main(lv)
    print(len(D), "songs. Points of rank (0-100) above or below the song's own average moment; ** t>4, * t>2.6"); table(D)
    print("\nonly 14 and 14+"); table(D, lambda d: d["lev"] in ("14", "14+"))
    r = [x for d in D for x in d["runs"]]
    for k in ("stairs", "mixed run", "trill", "one button"):
        v = [(a, b, c) for w, a, b, c in r if w == k and abs(a) > .08]
        if v: a = np.array(v); m = abs(a[:, 1]) > .2; print("%-10s pitch moves with height on the ring %.0f%% (n=%d), pitch step size %.2f" % (k, 100 * np.mean(np.sign(a[m, 0]) == np.sign(a[m, 1])) if m.any() else float("nan"), m.sum(), np.mean([abs(x[1]) for x in r if x[0] == k])))

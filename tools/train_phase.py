"""Learn where the bar line sits: a linear template over band onset energy folded
into the 8 half-beats of a bar. Trained on charts with known offsets."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import audio, corpus, placement

def main():
    X, Y = [], []
    for f in sorted(os.listdir(placement.FEAT)):
        d = np.load(os.path.join(placement.FEAT, f), allow_pickle=True)
        bands = {k: d[k] for k in ("low", "mid", "high")}
        bpm, first = float(d["bpm"]), float(d["first"])
        ph = audio.half_phase(d["env"], bpm)
        E = audio.bar_profile(d["env"], bands, bpm, ph)
        T2 = 30.0 / bpm
        k = ((first - ph) / T2) % 8
        if abs(k - round(k)) > 0.3:      # fine phase itself is off: unusable example
            continue
        X.append(E); Y.append(int(round(k)) % 8)
    X, Y = np.array(X), np.array(Y)
    print("examples", len(X), "class counts", np.bincount(Y, minlength=8))

    def shifts(E):   # (8 candidates, features): candidate k assumes the bar starts at half-beat k
        return np.stack([np.roll(E, -k, axis=1).ravel() for k in range(8)])
    S = np.stack([shifts(e) for e in X])          # (n, 8, F)

    def fit(S, Y, l2=0.05, it=3000, lr=0.05):
        w = np.zeros(S.shape[2])
        for _ in range(it):
            z = S @ w
            p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            g = ((p[:, :, None] * S).sum(1) - S[np.arange(len(Y)), Y]).mean(0) + l2 * w
            w -= lr * g
        return w
    idx = np.random.RandomState(0).permutation(len(X))
    ok = np.zeros(len(X), int); pred = np.zeros(len(X), int)
    for fold in range(5):
        te = idx[fold::5]; tr = np.setdiff1d(idx, te)
        w = fit(S[tr], Y[tr])
        pred[te] = (S[te] @ w).argmax(1)
    d = (pred - Y) % 8
    print("5-fold CV: exact bar %.3f | beat phase right (even shift) %.3f | half-bar right %.3f" % (
        (d == 0).mean(), (d % 2 == 0).mean(), (d % 4 == 0).mean()))
    w = fit(S, Y)
    json.dump({"w": w.tolist()}, open(os.path.join(corpus.DATA, "phase_model.json"), "w"))
    print("train acc", ((S @ w).argmax(1) == Y).mean())
main()

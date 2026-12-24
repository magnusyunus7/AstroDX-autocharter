"""Can a model tell generated charts from the official charts of the same songs, note by note?
Leave-one-song-out, so it is always tested on a song it has not seen. 50% = cannot tell. Then: which kind of
information gives the generated charts away (shuffling one group of columns at a time on the unseen song).

  python tools/tell_apart.py data/gen_r3 [data/gen_hands ...]
"""
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from autochart import corpus, handlm
import orient_test as OT
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
NP = handlm.NPREV
names = (["rhythm"] * 10 + ["side balance of recent notes", "rhythm", "side balance of recent notes", "rhythm"] + ["own note type and length"] * 9 + ["chord partner"] * 8)
for q in range(NP):
    names += ["types and timing of the last notes", "positions of the last notes", "positions of the last notes", "positions of the last notes",
              "positions of the last notes", "types and timing of the last notes", "types and timing of the last notes", "positions of the last notes"]
names += ["what is still held or traced"] * 12 + ["own position"] * 4
names = np.array(names)


def run(d):
    C = {c["cid"]: c for c in corpus.load()}
    data = []
    for f in sorted(glob.glob(os.path.join(d, "*.pkl"))):
        g = pickle.load(open(f, "rb"))
        a, _ = OT.rows(C[g["cid"]]["notes"])
        b, _ = OT.rows(g["notes"])
        data.append((a, b))
    assert data[0][0].shape[1] == len(names), (data[0][0].shape, len(names))
    auc, drop = [], {k: [] for k in dict.fromkeys(names)}
    rng = np.random.RandomState(0)
    for j in range(len(data)):
        tr = [x for k, x in enumerate(data) if k != j]
        X = np.vstack([a for a, b in tr] + [b for a, b in tr])
        y = np.concatenate([np.zeros(sum(len(a) for a, b in tr)), np.ones(sum(len(b) for a, b in tr))])
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=0).fit(X, y)
        Xt = np.vstack(data[j]); yt = np.concatenate([np.zeros(len(data[j][0])), np.ones(len(data[j][1]))])
        base = roc_auc_score(yt, m.decision_function(Xt))
        auc.append(base)
        for k in drop:
            Xs = Xt.copy(); cols = np.where(names == k)[0]
            Xs[:, cols] = Xs[rng.permutation(len(Xs))][:, cols]
            drop[k].append(base - roc_auc_score(yt, m.decision_function(Xs)))
    print("%s: %d songs. Told apart note by note (AUC): %.3f  (0.5 = cannot tell, 1.0 = always)" % (d, len(data), np.mean(auc)))
    for k, v in sorted(drop.items(), key=lambda z: -np.mean(z[1])):
        print("    %-38s gives away %.3f" % (k, np.mean(v)))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)

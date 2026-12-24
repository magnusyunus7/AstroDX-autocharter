"""Which way round does a chart read? A model learns to tell official DX charts from their left-right mirror
images, on charts it is not tested on. Then every chart (official or generated) is asked: does the model
prefer it as it is, or mirrored?  A right-handed chart should be preferred as it is.

  python tools/orient_test.py fit                       5-fold models + official results -> data/orient.pkl
  python tools/orient_test.py name=dir_or_file ...      grade generated charts
"""
import glob, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingClassifier
from autochart import corpus, handlm, player
import train_handlm as TH
import transition_study as TS
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
OUT = os.path.join(corpus.DATA, "orient.pkl")
STEER = os.path.join(corpus.DATA, "orient_steer.pkl")     # trained on one half of the charts; used by the generator
GRADE = os.path.join(corpus.DATA, "orient_grade.pkl")     # trained on the other half; grades generated charts
WINS = (5.0, 10.0, 20.0, 1e9)


def rows(notes):
    """Features of every note head with its own position added; seconds from the first note."""
    X, yb, ys, idx = handlm.features(notes, hands=False)
    X = np.delete(X, handlm.HAND_COLS, axis=1)
    own = np.array([list(player.pos_of(notes[i]["p"])) + [yb[j], ys[j]] for j, i in enumerate(idx)], dtype=np.float32)
    sec = np.array([notes[i]["sec"] for i in idx])
    return np.hstack([X, own]), sec - sec.min()


def both(notes):
    a, ta = rows(notes)
    b, tb = rows(TH.mirrored(notes))
    return a, ta, b, tb


def score(models, notes):
    """For each window: summed log-odds 'as it is' minus the same for the mirror image, per note."""
    a, ta, b, tb = both(notes)
    za = np.mean([m.decision_function(a) for m in models], axis=0)
    zb = np.mean([m.decision_function(b) for m in models], axis=0)
    out = []
    for w in WINS:
        ka, kb = ta <= w, tb <= w
        out.append(((za[ka].sum() - zb[kb].sum()) / 2.0, int(ka.sum())))
    return out


def fit():
    t = time.time()
    data = []
    for c, l, w in TH.charts():
        a, ta, b, tb = both(c["notes"])
        data.append({"cid": c["cid"], "label": l, "a": a, "ta": ta, "b": b, "tb": tb})
    print(len(data), "charts", round(time.time() - t), "s", flush=True)
    rng = np.random.RandomState(3)
    fold = rng.randint(0, 5, len(data))
    models, res = [], {}
    for f in range(5):
        tr = [d for d, k in zip(data, fold) if k != f]
        X = np.vstack([d["a"] for d in tr] + [d["b"] for d in tr])
        y = np.concatenate([np.ones(sum(len(d["a"]) for d in tr)), np.zeros(sum(len(d["b"]) for d in tr))])
        m = HistGradientBoostingClassifier(max_iter=int(os.environ.get("ITERS", 80)), learning_rate=0.1, max_leaf_nodes=31,
                                           min_samples_leaf=200, l2_regularization=1.0, random_state=f)
        m.fit(X, y)
        models.append(m)
        for d in [d for d, k in zip(data, fold) if k == f]:
            za, zb = m.decision_function(d["a"]), m.decision_function(d["b"])
            res[d["cid"]] = {"label": d["label"], "note_acc": float(((za > 0).mean() + (zb < 0).mean()) / 2),
                             "w": [((za[d["ta"] <= w].sum() - zb[d["tb"] <= w].sum()) / 2.0, int((d["ta"] <= w).sum())) for w in WINS]}
        print("fold", f, round(time.time() - t), "s", flush=True)
    pickle.dump({"models": models, "res": res}, open(OUT, "wb"))
    # Two more models on disjoint halves of the charts: one steers the generator (autochart/orient.py), the
    # other grades what the generator made, so the grade does not come from the model that was steered by.
    half = np.random.RandomState(11).randint(0, 2, len(data))
    mk = lambda tr, seed: HistGradientBoostingClassifier(max_iter=int(os.environ.get("ITERS", 80)), learning_rate=0.1, max_leaf_nodes=31,
                                                         min_samples_leaf=200, l2_regularization=1.0, random_state=seed).fit(
        np.vstack([d["a"] for d in tr] + [d["b"] for d in tr]),
        np.concatenate([np.ones(sum(len(d["a"]) for d in tr)), np.zeros(sum(len(d["b"]) for d in tr))]))
    steer = mk([d for d, k in zip(data, half) if k == 0], 21)
    grade = mk([d for d, k in zip(data, half) if k == 1], 22)
    gres = {}
    for d in [d for d, k in zip(data, half) if k == 0]:          # the grader on charts it has not seen
        za, zb = grade.decision_function(d["a"]), grade.decision_function(d["b"])
        gres[d["cid"]] = {"label": d["label"], "note_acc": float(((za > 0).mean() + (zb < 0).mean()) / 2),
                          "w": [((za[d["ta"] <= w].sum() - zb[d["tb"] <= w].sum()) / 2.0, int((d["ta"] <= w).sum())) for w in WINS]}
    pickle.dump({"models": [steer]}, open(STEER, "wb"))
    pickle.dump({"models": [grade], "res": gres}, open(GRADE, "wb"))
    print("steering model on %d charts, grading model on %d" % (int((half == 0).sum()), int((half == 1).sum())), flush=True)
    report_official(res)


def report_official(res):
    print("\nofficial DX charts 13-14+, each judged by a model that never saw it:")
    print("single notes told apart from their mirror image: %.1f%% (50%% = no handedness at all)" % (100 * np.mean([r["note_acc"] for r in res.values()])))
    for lab in ("good", "mid", "bad", None):
        rs = [r for r in res.values() if lab is None or r["label"] == lab]
        print("  %-10s %4d charts   reads better as it is than mirrored: " % (lab or "all", len(rs)) + "   ".join(
            "%s %.0f%%" % (n, 100 * np.mean([r["w"][j][0] > 0 for r in rs])) for j, n in enumerate(("first 5 s", "first 10 s", "first 20 s", "whole chart"))))


def main():
    if sys.argv[1] == "fit":
        return fit()
    d = pickle.load(open(OUT, "rb"))
    report_official(d["res"])
    if os.path.exists(GRADE):
        d = pickle.load(open(GRADE, "rb"))
        print("\ngenerated charts are graded by a model trained on the half of the official charts the generator's own model did not see;")
        print("that grader on official charts it has not seen:", "   ".join("%s %.0f%%" % (n, 100 * np.mean([r["w"][j][0] > 0 for r in d["res"].values() if r["label"] == "good"]))
                                                                             for j, n in enumerate(("first 5 s", "first 10 s", "first 20 s", "whole chart"))), "(well-liked charts)")
    off = {j: np.array([r["w"][j][0] / max(1, r["w"][j][1]) for r in d["res"].values()]) for j in range(4)}
    print("\nper chart: preference for 'as it is' per note (positive = right way round), and where that sits among official charts")
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        files = sorted(glob.glob(os.path.join(path, "*.pkl"))) if os.path.isdir(path) else [path]
        S = [score(d["models"], TS.load(f)) for f in files]
        line = []
        for j, n in enumerate(("first 5 s", "first 10 s", "first 20 s", "whole chart")):
            v = np.array([s[j][0] / max(1, s[j][1]) for s in S])
            pct = np.mean([(off[j] < x).mean() for x in v]) * 100
            line.append("%s: %3.0f%% right way round, median %+.3f (official median %+.3f), percentile %2.0f, lowest chart at percentile %2.0f" % (
                n, 100 * (v > 0).mean(), np.median(v), np.median(off[j]), pct, 100 * (off[j] < v.min()).mean()))
        print("%-12s %2d charts\n     %s" % (name, len(S), "\n     ".join(line)))


if __name__ == "__main__":
    main()

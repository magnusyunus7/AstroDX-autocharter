"""Train the note-placement model (autochart/handlm.py) on DX charts, weighted by how well liked they are.

  python tools/train_handlm.py feats     features of every DX chart and its mirror image -> data/handlm_feats.pkl (about 450 MB)
  python tools/train_handlm.py fit       charts split in three: data/handlm_s1.pkl + handlm_s2.pkl steer the generator,
                                         handlm_g.pkl grades; reference numbers from unseen charts -> data/handlm_ref.json
"""
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import HistGradientBoostingClassifier
from autochart import corpus, handlm, player
sys.stdout.reconfigure(encoding="utf-8")
FEATS = os.path.join(corpus.DATA, "handlm_feats.pkl")
W = {"good": 1.0, "mid": 0.5, "bad": 0.2}
FAV = ("18", "19", "20", "21")


def charts():
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    for c in corpus.load():
        if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+"):
            l = lab.get(str(c["cid"]), {}).get("label", "mid")
            yield c, l, W.get(l, 0.5) * (1.25 if c["version"][:2] in FAV else 1.0)


def mirrored(notes):
    """The chart flipped left-right. Placement habits are the same on both sides to within a point or two
    (the right-hand lead is handled separately in the generator), so every chart teaches twice."""
    from autochart.patterns import tf_note
    out = []
    for n in notes:
        o = dict(n)
        o.update(tf_note(n, 0, True))
        out.append(o)
    return out


def feats():
    out, t = [], time.time()
    for c, l, w in charts():
        for mir in (False, True):
            notes = mirrored(c["notes"]) if mir else c["notes"]
            X, yb, ys, idx = handlm.features(notes, hands=False)
            out.append({"cid": c["cid"], "label": l, "w": w, "mir": mir, "X": np.delete(X, handlm.HAND_COLS, axis=1), "yb": yb, "ys": ys})
        if len(out) % 200 == 0:
            print(len(out) // 2, "charts", round(time.time() - t), "s", flush=True)
    pickle.dump(out, open(FEATS, "wb"), protocol=4)
    print("saved", len(out) // 2, "charts,", sum(len(o["X"]) for o in out), "rows")


def cut(X, hands):
    return X if hands or X.shape[1] < 92 else np.delete(X, handlm.HAND_COLS, axis=1)


def fit(rows, iters=250, hands=True):
    X = cut(np.concatenate([r["X"] for r in rows]), hands)
    yb = np.concatenate([r["yb"] for r in rows])
    ys = np.concatenate([r["ys"] for r in rows])
    w = np.concatenate([np.full(len(r["X"]), r["w"]) for r in rows])
    b, s = yb >= 0, ys >= 0
    mb = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.08, max_leaf_nodes=48, min_samples_leaf=40,
                                        l2_regularization=1.0, early_stopping=False, random_state=0)
    mb.fit(X[b], yb[b], sample_weight=w[b])
    ms = HistGradientBoostingClassifier(max_iter=max(60, iters // 3), learning_rate=0.08, max_leaf_nodes=24, min_samples_leaf=30,
                                        l2_regularization=1.0, early_stopping=False, random_state=0)
    ms.fit(X[s], ys[s], sample_weight=w[s])
    return {"button": mb, "sensor": ms, "hands": hands}


def _ref(res, lab):
    for l in ("good", "mid", "bad"):
        v = np.concatenate([res[c] for c in res if lab[c] == l])
        per = [res[c].mean() for c in res if lab[c] == l]
        print("  %-4s charts %3d  bits/note mean %.3f  median %.3f  p90 %.2f  p95 %.2f  p99 %.2f   per-chart mean p10/50/90 %s" % (
            l, len(per), v.mean(), np.median(v), np.percentile(v, 90), np.percentile(v, 95), np.percentile(v, 99), np.round(np.percentile(per, [10, 50, 90]), 3)))
    g = [c for c in res if lab[c] == "good"]
    allv = np.concatenate([res[c] for c in g])
    p99, p95 = float(np.percentile(allv, 99)), float(np.percentile(allv, 95))
    pc = lambda f: [float(x) for x in np.percentile([f(res[c]) for c in g], [5, 25, 50, 75, 95])]
    return {"good_p50": float(np.median(allv)), "good_p90": float(np.percentile(allv, 90)), "good_p95": p95, "good_p99": p99,
            "good_mean": float(allv.mean()), "chart_mean": pc(np.mean),
            "chart_over_p99": pc(lambda v: float((v > p99).mean())), "chart_over_p95": pc(lambda v: float((v > p95).mean()))}


def final():
    """Three models that never saw the same charts: s1 and s2 steer the generator together (a note must
    look usual to both), g grades the result.  Reference numbers always come from charts the scoring
    model(s) had not seen."""
    rows = pickle.load(open(FEATS, "rb"))
    rng = np.random.RandomState(1)
    side = {c: int(rng.randint(0, 3)) for c in sorted({r["cid"] for r in rows})}
    part = np.array([side[r["cid"]] for r in rows])
    iters = int(os.environ.get("ITERS", 120))
    Ms = []
    for name, k in (("handlm_s1.pkl", 0), ("handlm_s2.pkl", 1), ("handlm_g.pkl", 2)):
        M = fit([r for r, h in zip(rows, part) if h == k], iters=iters, hands=False)
        pickle.dump(M, open(os.path.join(corpus.DATA, name), "wb"))
        Ms.append(M)
        print(name, "done", flush=True)
    json.dump({str(c): h for c, h in side.items()}, open(os.path.join(corpus.DATA, "handlm_halves.json"), "w"))
    lab = {r["cid"]: r["label"] for r in rows}
    steer, grade = {}, {}
    for r, h in zip(rows, part):
        if r["mir"]:
            continue
        if h == 2:
            steer[r["cid"]] = -np.minimum(handlm._logp(Ms[0], r["X"], r["yb"], r["ys"]), handlm._logp(Ms[1], r["X"], r["yb"], r["ys"]))
        else:
            grade[r["cid"]] = -handlm._logp(Ms[2], r["X"], r["yb"], r["ys"])
    del rows
    print("steering pair on the grader's charts:")
    out = {"steer": _ref(steer, lab)}
    print("grader on the steering models' charts:")
    out["grade"] = _ref(grade, lab)
    json.dump(out, open(handlm.REF, "w"), indent=1)
    print("saved")


if __name__ == "__main__":
    {"feats": feats, "fit": final}[sys.argv[1]]()

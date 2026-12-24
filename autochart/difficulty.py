"""Difficulty estimator: chart -> level constant (e.g. 13.7), learned from every
official chart of level 10 and up.  Used to steer generation to the requested level.

    python -m autochart.difficulty     -> data/difficulty.pkl (+ cross-validated error)
"""
import glob
import os
import pickle
import sys

import numpy as np

from . import corpus, simai, labels, patterns, trees

MODEL = os.path.join(corpus.DATA, "difficulty.pkl")
FEATS = ["nps", "note_rate", "peak_nps", "peak6", "dq50", "dq75", "dq90", "dq97", "ioi_q05", "ioi_q20", "r_stream", "jack",
         "trill", "stair", "jump", "r_each", "r_triple", "r_slide", "r_hold", "r_touch", "r_break", "during_slide", "sl_multi"]
MONO = {"nps": 1, "note_rate": 1, "peak_nps": 1, "peak6": 1, "dq50": 1, "dq75": 1, "dq90": 1, "dq97": 1, "ioi_q05": -1, "ioi_q20": -1}
# what the estimator itself says about official charts of each level (it compresses the top end)
TARGET = {"13": 13.15, "13+": 13.65, "14": 14.1, "14+": 14.45, "15": 14.65}


def vec(notes):
    f = patterns.chart_features({"notes": notes})
    return None if f is None else np.array([f[k] for k in FEATS])


def build():
    rows = []
    for path in sorted(glob.glob(os.path.join(corpus.DATA, "raw", "*", "*", "maidata.txt"))):
        try:
            md = simai.read_maidata(path)
        except Exception:
            continue
        for d in range(3, 7):
            lv, body = md.get("lv_%d" % d), md.get("inote_%d" % d)
            if not lv or not body:
                continue
            lab, num = corpus.level_bucket(lv)
            if num is None or num < 10:
                continue
            try:
                notes, _ = simai.parse_chart(body)
            except Exception:
                continue
            if len(notes) < 100:
                continue
            rows.append({"cid": len(rows), "title": md.get("title", ""), "diff": d, "level_num": num,
                         "notes": notes, "counts": simai.count_notes(notes)})
    return rows


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_predict
    sys.stdout.reconfigure(encoding="utf-8")
    rows = build()
    ds = labels.match(rows)
    X, y = [], []
    for r in rows:
        v = vec(r["notes"])
        if v is None:
            continue
        X.append(v)
        y.append(ds[r["cid"]]["ds"] if r["cid"] in ds else r["level_num"])
    X, y = np.array(X), np.array(y)
    print("charts:", len(y), "with exact constants:", len(ds), " level range %.1f-%.1f" % (y.min(), y.max()))
    mk = lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                               monotonic_cst=[MONO.get(k, 0) for k in FEATS], random_state=0)
    pred = cross_val_predict(mk(), X, y, cv=5)
    hi = y >= 13
    print("5-fold CV mean abs error: all %.3f | level 13+ charts %.3f | within 0.5 of truth (13+): %.0f%%" % (
        np.abs(pred - y).mean(), np.abs(pred - y)[hi].mean(), 100 * (np.abs(pred - y)[hi] < 0.5).mean()))
    for lo in (13.0, 13.6, 14.0, 14.6):
        m = (y >= lo) & (y < lo + 0.5)
        print("   true %.1f-%.1f: predicted mean %.2f (n=%d)" % (lo, lo + 0.4, pred[m].mean(), m.sum()))
    model = mk().fit(X, y)
    pickle.dump({"model": model, "feats": FEATS}, open(MODEL, "wb"))
    print("saved", MODEL)


_m = []


def from_features(f):
    if not _m:
        _m.append(pickle.load(open(MODEL, "rb"))["model"] if os.path.exists(MODEL) else trees.load(corpus.find("difficulty.npz")))
    return float(_m[0].predict(np.array([[f[k] for k in FEATS]]))[0])


def estimate(notes):
    """Estimated level constant of a chart (None if too short)."""
    f = patterns.chart_features({"notes": notes})
    return None if f is None else from_features(f)


if __name__ == "__main__":
    main()

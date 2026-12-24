"""The shipped level models as plain numbers.

They were trained with scikit-learn (difficulty.py, feel.py), whose saved models load only in the version that made
them.  save() writes the decision trees of one into an .npz, load() reads them back with nothing but numpy.
"""
import numpy as np

FIELDS = ("value", "feature_idx", "num_threshold", "missing_go_to_left", "left", "right", "is_leaf")


class Trees:
    def __init__(self, base, start, **fields):
        self.base, self.start, self.f = float(base), start, fields

    def predict(self, X):
        """Every row walks down every tree at once; the leaves it ends in are added up."""
        X, f = np.asarray(X, float), self.f
        at = np.repeat(self.start[None], len(X), 0)
        row = np.arange(len(X))[:, None]
        while True:
            inner = f["is_leaf"][at] == 0
            if not inner.any():
                return self.base + f["value"][at].sum(1)
            x = X[row, f["feature_idx"][at]]
            left = np.where(np.isnan(x), f["missing_go_to_left"][at] == 1, x <= f["num_threshold"][at])
            at = np.where(inner, np.where(left, f["left"][at], f["right"][at]), at)


def save(model, path):
    """A HistGradientBoostingRegressor without categorical features -> .npz"""
    nodes = [p[0].nodes for p in model._predictors]
    assert not any(n["is_categorical"].any() for n in nodes)
    start = np.cumsum([0] + [len(n) for n in nodes[:-1]])
    out = {k: np.concatenate([n[k] for n in nodes]) for k in FIELDS}
    for side in ("left", "right"):                              # node numbers count from the start of all trees
        out[side] = np.concatenate([n[side].astype(np.int64) + s for n, s in zip(nodes, start)]).astype(np.int32)
    out["feature_idx"] = out["feature_idx"].astype(np.int16)
    np.savez_compressed(path, base=float(np.ravel(model._baseline_prediction)[0]), start=start, **out)


def load(path):
    with np.load(path) as z:
        return Trees(**{k: z[k] for k in z.files})

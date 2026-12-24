"""Which way round a phrase reads.

The placement model (handlm) learns from every chart and its mirror image, so it has no idea of left and
right.  This one is its complement: a model that tells notes of official DX charts from notes of their
mirror images (tools/orient_test.py trains it on half of the charts; the other half trains the grader).
For a note with log-odds z of being the right way round, P(note) = P_symmetric(note) * 2 * sigmoid(z), so
log2(2 * sigmoid(z)) is the number of bits by which the note is more usual this way round than mirrored.
One note says little (53% of notes are told apart); a phrase or an opening says more.
"""
import os
import pickle
import numpy as np
from . import corpus, handlm, player

PATH = os.path.join(corpus.DATA, "orient_steer.pkl")
_m = {}


def model(path=None):
    path = path or PATH
    if path not in _m:
        try:
            _m[path] = pickle.load(open(path, "rb"))["models"]
        except Exception:
            _m[path] = None
    return _m[path]


def rows(notes, prefix=None):
    """Feature rows of the note heads of `notes` (the placement model's view without the hands, plus the
    note's own place), and their indices in `notes`."""
    X, yb, ys, idx = handlm.features(notes, prefix=prefix, hands=False)
    if not len(idx):
        return None, []
    X = np.delete(np.asarray(X, dtype=np.float32), handlm.HAND_COLS, axis=1)
    own = np.array([list(player.pos_of(notes[i]["p"])) + [yb[j], ys[j]] for j, i in enumerate(idx)], dtype=np.float32)
    return np.hstack([X, own]), list(idx)


def bits(cands, prefix=None, path=None):
    """For each candidate continuation of `prefix`: an array with, per note, the bits by which it reads
    better this way round than mirrored (0 for notes without a head)."""
    M = model(path)
    out = [np.zeros(len(c)) for c in cands]
    if M is None:
        return out
    parts = [rows(c, prefix) for c in cands]
    full = [(k, X, idx) for k, (X, idx) in enumerate(parts) if X is not None]
    if not full:
        return out
    Z = np.mean([m.decision_function(np.vstack([X for _, X, _ in full])) for m in M], axis=0)
    Z = np.clip(Z, -3.0, 3.0)
    b = 1.0 - np.log2(1.0 + np.exp(-Z))
    k0 = 0
    for k, X, idx in full:
        out[k][np.asarray(idx, dtype=int)] = b[k0:k0 + len(idx)]
        k0 += len(idx)
    return out


def opening(notes, seconds=10.0, path=None):
    """Bits by which the first `seconds` of a chart read better as they are than mirrored, in total."""
    from .patterns import tf_note
    if model(path) is None or not notes:
        return 0.0
    t0 = min(n["sec"] for n in notes)
    head = [n for n in sorted(notes, key=lambda n: n["sec"]) if n["sec"] - t0 <= seconds]
    mir = [dict(n, **{k: v for k, v in tf_note(n, 0, True).items() if k in ("p", "slides")}) for n in head]
    a, b = bits([head, mir], path=path)
    return float(a.sum() - b.sum()) / 2.0

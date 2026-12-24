"""Learned note placement: what the charters put on each grid slot, given the sound.

For every 1/96-measure slot the model predicts one of
    0 nothing   1 single tap   2 chord (each)   3 hold starts   4 slide starts   5 touch
from the audio around that slot.  It is trained on real charts aligned to their
audio (known BPM and offset), so it learns which sounds charters follow at each level.

    python -m autochart.placement cache    -> data/feat/<cid>.npz
    python -m autochart.placement train    -> data/placement.pkl  (+ held-out evaluation)
"""
import json
import os
import pickle
import sys

import numpy as np

from . import audio, corpus
from .patterns import SLOTS, CELL_BEATS, snap

FEAT = os.path.join(corpus.DATA, "feat")
MODEL = os.path.join(corpus.DATA, "placement.pkl")
NB = 8                      # mel band groups
N_CLASS = 6


def cell_classes(notes, n_cells):
    """(n_cells, 48) int8 class per slot from chart notes (cell 0 starts at beat 0)."""
    K = np.zeros((n_cells, SLOTS), dtype=np.int8)
    cnt = np.zeros((n_cells, SLOTS), dtype=np.int8)
    for n in notes:
        t = snap(n["t"])
        pos = t * SLOTS / CELL_BEATS
        if pos.denominator != 1:
            continue
        pos = int(pos)
        c, s = divmod(pos, SLOTS)
        if not (0 <= c < n_cells):
            continue
        cnt[c, s] += 1
        k = n["k"]
        cls = 3 if k in ("hold", "thold") else 4 if k == "slide" else 5 if k == "touch" else 1
        # priority: slide > hold > touch > tap
        rank = {0: 0, 1: 1, 2: 1, 5: 2, 3: 3, 4: 4}
        if rank[cls] > rank[int(K[c, s])]:
            K[c, s] = cls
    K[(K == 1) & (cnt >= 2)] = 2
    return K


def slot_features(an, level_num):
    """Feature matrix (n_cells*48, F) for every grid slot of the song."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    bpm, off = an["bpm"], an["offset"]
    T = 60.0 / bpm
    L = an["L"]
    nfr = L.shape[1]
    n_cells = int((an["duration"] - off) / (CELL_BEATS * T))
    n_slots = n_cells * SLOTS
    dt = T / (SLOTS / CELL_BEATS)
    st = off + audio.PHASE_LAG + np.arange(n_slots) * dt
    fi = np.round(st * audio.FPS).astype(int)

    def at(x, shift=0):
        return x[np.clip(fi + shift, 0, nfr - 1)]

    env = audio._norm(an["env"])
    half = max(1, int(round(dt * audio.FPS / 2)))
    envm = maximum_filter1d(env, 2 * half + 1)
    flux = np.maximum(0.0, np.diff(L, axis=1, prepend=L[:, :1]))
    feats, names = [], []

    def add(name, v):
        feats.append(np.asarray(v, dtype=np.float32))
        names.append(name)

    a = at(envm)
    add("env", a)
    for sh in (-4, -3, -2, -1, 1, 2, 3, 4):
        add("env_f%+d" % sh, at(env, sh))
    A = a.reshape(n_cells, SLOTS)
    add("env_rel_cell", (A / (A.max(1, keepdims=True) + 1e-6)).ravel())
    add("env_rank_cell", (np.argsort(np.argsort(A, 1), 1) / (SLOTS - 1.0)).ravel())
    for k in (2, 3, 4, 6, 12, 24, 48):       # rhythmic context: neighbours on finer/coarser grids
        add("env_prev%d" % k, np.concatenate([np.zeros(k), a[:-k]]))
        add("env_next%d" % k, np.concatenate([a[k:], np.zeros(k)]))
    add("is_peak", (a >= maximum_filter1d(a, 5) - 1e-9).astype(np.float32))
    bl = np.stack([L[i * 10:(i + 1) * 10].mean(0) for i in range(NB)])          # band levels
    bf = np.stack([audio._norm(flux[i * 10:(i + 1) * 10].sum(0)) for i in range(NB)])
    bfm = maximum_filter1d(bf, 2 * half + 1, axis=1)
    song_lvl = bl.mean(1, keepdims=True)
    hb, ob = int(round(T / 2 * audio.FPS)), int(round(T * audio.FPS))
    bl_c = np.cumsum(np.concatenate([np.zeros((NB, 1)), bl], 1), 1)

    def mean_after(n):
        i0 = np.clip(fi + 2, 0, nfr - 1)
        i1 = np.clip(fi + 2 + n, 0, nfr)
        return (bl_c[:, i1] - bl_c[:, i0]) / np.maximum(1, i1 - i0)

    def mean_before(n):
        i1 = np.clip(fi - 1, 0, nfr)
        i0 = np.clip(fi - 1 - n, 0, nfr)
        return (bl_c[:, i1] - bl_c[:, i0]) / np.maximum(1, i1 - i0)
    now = bl[:, np.clip(fi + 1, 0, nfr - 1)]
    aft_h, aft_b, bef_h = mean_after(hb), mean_after(ob), mean_before(hb)
    for i in range(NB):
        add("bflux%d" % i, bfm[i][np.clip(fi, 0, nfr - 1)])
        add("blevel%d" % i, now[i] - song_lvl[i, 0])
        add("sustain_h%d" % i, aft_h[i] - now[i])
        add("sustain_b%d" % i, aft_b[i] - now[i])
        add("rise%d" % i, now[i] - bef_h[i])
    # loudness / busyness of the surrounding bar relative to the song
    rms = np.log(np.expm1(L).mean(0) + 1e-6)
    r1 = uniform_filter1d(rms, int(4 * T * audio.FPS))
    add("loud_bar", at(r1) - np.median(rms))
    e1 = uniform_filter1d(an["env"].astype(np.float64), int(4 * T * audio.FPS))
    add("busy_bar", at(e1) / (np.median(an["env"]) + 1e-6))
    e2 = uniform_filter1d(an["env"].astype(np.float64), int(16 * T * audio.FPS))
    add("busy_4bar", at(e2) / (np.median(an["env"]) + 1e-6))
    s = np.arange(n_slots)
    ib = s % 24                                   # position inside the beat
    grid = np.where(ib == 0, 0, np.where(ib % 12 == 0, 1, np.where(ib % 6 == 0, 2, np.where(ib % 8 == 0, 3,
                    np.where(ib % 4 == 0, 4, np.where(ib % 3 == 0, 5, 6))))))
    add("grid", grid)
    add("in_beat", ib)
    add("in_cell", s % SLOTS)
    add("bpm", np.full(n_slots, bpm))
    add("slot_sec", np.full(n_slots, dt))
    add("level", np.full(n_slots, level_num))
    add("song_pos", s / max(1, n_slots))
    return np.stack(feats, 1), names, n_cells


def cache():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(FEAT, exist_ok=True)
    meta = json.load(open(os.path.join(corpus.DATA, "audio", "index.json"), encoding="utf-8"))
    charts = {c["cid"]: c for c in corpus.load()}
    for cid, m in meta.items():
        out = os.path.join(FEAT, cid + ".npz")
        if os.path.exists(out):
            continue
        c = charts[int(cid)]
        try:
            an = audio.analyze(os.path.join(corpus.DATA, "audio", m["file"]), bpm=m["bpm"], offset=m["first"])
        except Exception as e:  # noqa
            print("skip", m["title"], e)
            continue
        X, names, n_cells = slot_features(an, c["level_num"])
        K = cell_classes(c["notes"], n_cells)
        np.savez_compressed(out, X=X, K=K, env=an["env"].astype(np.float32),
                            low=an["bands"]["low"].astype(np.float32), mid=an["bands"]["mid"].astype(np.float32),
                            high=an["bands"]["high"].astype(np.float32), bpm=m["bpm"], first=m["first"],
                            names=np.array(names))
        print("cached", m["title"], X.shape, "notes on grid:", int((K > 0).sum()), "/", len(c["notes"]))


def train(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(f for f in os.listdir(FEAT) if f.endswith(".npz"))
    rng = np.random.RandomState(seed)
    rng.shuffle(files)
    n_test = max(8, len(files) // 6)
    test, tr = files[:n_test], files[n_test:]

    def load(fs):
        Xs, ys = [], []
        for f in fs:
            d = np.load(os.path.join(FEAT, f), allow_pickle=True)
            K = d["K"]
            # skip the silent lead-in / tail so "nothing" rows are informative
            nz = np.where(K.any(1))[0]
            if len(nz) == 0:
                continue
            a, b = nz[0], nz[-1] + 1
            X = d["X"].reshape(K.shape[0], SLOTS, -1)[a:b]
            Xs.append(X.reshape(-1, X.shape[-1]))
            ys.append(K[a:b].ravel())
        return np.concatenate(Xs), np.concatenate(ys)

    Xtr, ytr = load(tr)
    Xte, yte = load(test)
    names = list(np.load(os.path.join(FEAT, files[0]), allow_pickle=True)["names"])
    print("train rows", Xtr.shape, "test rows", Xte.shape, "class share", np.bincount(ytr, minlength=N_CLASS) / len(ytr))
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1, random_state=seed)
    clf.fit(Xtr, ytr)
    P = clf.predict_proba(Xte)
    pn = 1 - P[:, 0]
    yb = yte > 0
    print("held-out songs: AUC note-vs-nothing %.4f" % roc_auc_score(yb, pn))
    base = Xte[:, names.index("env")]
    print("   (raw onset-envelope baseline AUC %.4f)" % roc_auc_score(yb, base))
    best = max(((2 * (yb & (pn > t)).sum() / ((pn > t).sum() + yb.sum() + 1e-9)), t) for t in np.arange(0.1, 0.9, 0.02))
    print("   best F1 %.3f at threshold %.2f" % best)
    for t in np.quantile(base, np.linspace(0.5, 0.99, 50)):
        pass
    bb = max(((2 * (yb & (base > t)).sum() / ((base > t).sum() + yb.sum() + 1e-9)), t)
             for t in np.quantile(base, np.linspace(0.5, 0.995, 80)))
    print("   baseline best F1 %.3f" % bb[0])
    on = yte > 0
    print("   kind accuracy on true onsets (argmax of classes 1-5): %.3f" % (
        (P[on][:, 1:].argmax(1) + 1 == yte[on]).mean()))
    # final model on everything
    Xall, yall = np.concatenate([Xtr, Xte]), np.concatenate([ytr, yte])
    clf_all = HistGradientBoostingClassifier(max_iter=clf.n_iter_, learning_rate=0.08, max_leaf_nodes=63,
                                             l2_regularization=1.0, random_state=seed)
    clf_all.fit(Xall, yall)
    pickle.dump({"clf": clf_all, "names": names, "thr": float(best[1]), "heldout_clf": clf,
                 "test_files": test}, open(MODEL, "wb"))
    print("saved", MODEL)


_cache = {}


def predict(an, level_num, heldout=False):
    """(n_cells, 48, 6) class probabilities for a song analysis.
    heldout=True uses the model that never saw the evaluation songs."""
    if "m" not in _cache:
        _cache["m"] = pickle.load(open(MODEL, "rb"))
    X, _, n_cells = slot_features(an, level_num)
    P = _cache["m"]["heldout_clf" if heldout else "clf"].predict_proba(X)
    return P.reshape(n_cells, SLOTS, N_CLASS)


if __name__ == "__main__":
    {"cache": cache, "train": train}[sys.argv[1]]()

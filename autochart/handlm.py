"""Where does the next note go?  A model of note placement learned from well-liked DX charts.

For every note it looks at what the player is doing at that moment (where both hands are, which
one is holding or sliding, the last few notes, how much time there is, where in the phrase we are)
and gives the probability of each button / touch sensor.  A placement the model finds very
unlikely is one that good charts do not use in that situation: an unorthodox position.

  surprise(notes)  -> per note: -log2 P(position | situation)   (bits; higher = more unusual)

Trained by tools/train_handlm.py.
"""
import math
import os
import pickle

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))

import numpy as np

from . import corpus, player

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A steers the generator; B (trained on the other half of the charts) grades the result.
# The charts were split in three.  Two models (one per third) steer the generator together: a note
# has to look usual to both.  The model of the last third only grades results; nothing it knows was
# used to make them.
STEER = (os.path.join(HERE, "data", "handlm_s1.pkl"), os.path.join(HERE, "data", "handlm_s2.pkl"))
MODEL = "steer"
GRADER = os.path.join(HERE, "data", "handlm_g.pkl")
SENS = ["C"] + [g + str(i) for g in "ABDE" for i in range(1, 9)]
SIDX = {s: i for i, s in enumerate(SENS)}
KIND = {"tap": 0, "hold": 1, "slide": 2, "touch": 3, "thold": 3}
SHAPES = {"L": 0, "CW": 1, "CCW": 2, "v": 3, "p": 4, "q": 5, "pp": 6, "qq": 7, "s": 8, "z": 9, "w": 10}
NPREV = 5
HAND_COLS = list(range(14, 23))     # the simulator's view of the two hands
REF = os.path.join(HERE, "data", "handlm_ref.json")
_m = {}
_ref = {}


def _end(n):
    """(end time s, end position) of a note."""
    spb = 60.0 / n["bpm"]
    if n["k"] == "slide":
        s = max(n["slides"], key=lambda s: s["delay"] + s["dur"])
        return n["sec"] + float(s["delay"] + s["dur"]) * spb, player.pos_of(s["segs"][-1][1])
    return n["sec"] + float(n.get("dur", 0.0)) * spb, player.pos_of(n["p"])


def hand_states(notes, sim):
    """Hands just before each onset time: {round(sec,4): ((x,y,free_at,busy),(x,y,free_at,busy))}"""
    tk = {}
    for x in sim["tasks"]:
        tk[(x["i"], x["kind"], round(x["t"], 4))] = x
    mv = sorted([m for m in sim["moves"] if m["flag"] == 0], key=lambda m: m["t"])
    times = sorted({round(n["sec"], 4) for n in notes if not n.get("nohead")})
    st = [(-0.9, 0.0, -9.0, 0), (0.9, 0.0, -9.0, 0)]
    out, j = {}, 0
    for T in times:
        while j < len(mv) and mv[j]["t"] < T - 1e-4:
            m = mv[j]
            x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
            if x is not None:
                st[m["hand"]] = (x["end_pos"][0], x["end_pos"][1], x["end_t"],
                                 1 if x["kind"] == "hold" else 2 if x["kind"] == "slide" else 0)
            j += 1
        out[T] = (st[0], st[1])
    return out


def features(notes, sim=None, start=None, prefix=None, hands=True):
    """One row per note head, in playing order (chord notes: lower button first).
    Returns X, y_button (0-7 or -1), y_sensor (0-32 or -1), index of the note in `notes`.
    prefix: note heads that came before `notes` (for scoring a phrase that continues a chart).
    hands=False leaves the simulator out (its columns are then meaningless and must be cut)."""
    if hands:
        sim = sim or player.simulate(notes, start=start)
        hs = hand_states(notes, sim)
    else:
        hs = {}
    heads = [(i, n) for i, n in enumerate(notes) if not n.get("nohead")]
    heads.sort(key=lambda z: (z[1]["sec"], z[1]["p"] if isinstance(z[1]["p"], int) else 9 + SIDX.get(z[1]["p"], 0)))
    past = [(n, _end(n)) for n in (prefix or []) if not n.get("nohead")][-40:]
    X, yb, ys, idx = [], [], [], []
    t0 = heads[0][1]["sec"] if heads else 0.0
    first_t = (prefix[0]["sec"] if prefix else t0)
    k = 0
    while k < len(heads):
        g = [heads[k]]
        while k + len(g) < len(heads) and abs(heads[k + len(g)][1]["sec"] - g[0][1]["sec"]) < 1e-4:
            g.append(heads[k + len(g)])
        T = g[0][1]["sec"]
        n0 = g[0][1]
        spb = 60.0 / n0["bpm"]
        L, R = hs.get(round(T, 4), ((-0.9, 0.0, -9.0, 0), (0.9, 0.0, -9.0, 0)))
        # the phrase so far: time since the last full beat of silence, side balance of recent notes
        recent = [(n, e) for n, e in past if T - n["sec"] <= 16 * spb]
        prev_t = past[-1][0]["sec"] if past else T - 99.0
        busy_until = max([e[0] for n, e in past[-12:]], default=T - 99.0)
        phrase_start = T
        for n, e in reversed(past):
            if phrase_start - max(e[0], n["sec"]) >= 1.0 * spb:
                break
            phrase_start = n["sec"]
        sides4 = [player.pos_of(n["p"])[0] for n, e in recent if T - n["sec"] <= 4 * spb]
        sides16 = [player.pos_of(n["p"])[0] for n, e in recent]
        bal = lambda v: (sum(1 for x in v if x > 0.05) - sum(1 for x in v if x < -0.05)) / max(1, len(v))
        beat = float(n0["t"])
        base = [
            n0["bpm"], (T - prev_t) / spb, min(T - prev_t, 9.0), min((T - busy_until) / spb, 16.0), min((T - phrase_start) / spb, 64.0),
            beat % 1.0, beat % 2.0, beat % 4.0, min((T - first_t) / spb, 400.0), len(g),
            bal(sides4), len(sides4), bal(sides16), len(sides16),
            L[0], L[1], min(T - L[2], 4.0), L[3], R[0], R[1], min(T - R[2], 4.0), R[3],
            float(L[0] > R[0] + 0.35),
        ]
        prevf = []
        ps = past[-NPREV:]
        for q in range(NPREV):
            if q < len(ps):
                n, e = ps[-1 - q]
                x, y = player.pos_of(n["p"])
                prevf += [KIND[n["k"]], x, y, e[1][0], e[1][1], (T - n["sec"]) / spb, min(max(T - e[0], -4.0), 4.0),
                          n["p"] if isinstance(n["p"], int) else 0]
            else:
                prevf += [-1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
        # notes still being held / traced by anyone
        act = [(n, e) for n, e in past[-12:] if e[0] > T + 1e-4]
        actf = []
        for q in range(2):
            if q < len(act):
                n, e = act[-1 - q]
                x, y = player.pos_of(n["p"])
                actf += [KIND[n["k"]], x, y, e[1][0], e[1][1], e[0] - T]
            else:
                actf += [-1, np.nan, np.nan, np.nan, np.nan, np.nan]
        placed = []
        for j, (i, n) in enumerate(g):
            sl = n["slides"][0] if n["k"] == "slide" else None
            own = [KIND[n["k"]], float(bool(n.get("br"))), float(n.get("dur", 0.0)) if n["k"] != "slide" else 0.0,
                   float(sl["delay"]) if sl else np.nan, float(sl["dur"]) if sl else np.nan,
                   ((sl["segs"][-1][1] - n["p"]) % 8) if sl else np.nan,
                   SHAPES.get(sl["segs"][0][0] if sl["segs"][0][0][0] != "V" else "v", 11) if sl else np.nan,
                   len(n["slides"]) if sl else 0, j]
            part = []
            for q in range(2):
                if q < len(placed):
                    m = placed[-1 - q]
                    x, y = player.pos_of(m["p"])
                    part += [KIND[m["k"]], x, y, m["p"] if isinstance(m["p"], int) else 0]
                else:
                    part += [-1, np.nan, np.nan, np.nan]
            X.append(base + own + part + prevf + actf)
            if isinstance(n["p"], int):
                yb.append(n["p"] - 1)
                ys.append(-1)
            else:
                yb.append(-1)
                ys.append(SIDX.get(n["p"], 0))
            idx.append(i)
            placed.append(n)
        for i, n in g:
            past.append((n, _end(n)))
        past = past[-40:]
        k += len(g)
    return np.array(X, dtype=np.float32), np.array(yb), np.array(ys), np.array(idx)


def model(path=None):
    path = path or MODEL
    if path not in _m:
        if path == "steer":
            ms = [model(p) for p in STEER]
            _m[path] = None if any(m is None for m in ms) else {"members": ms, "hands": False}
        else:
            _m[path] = pickle.load(open(path, "rb")) if os.path.exists(path) else None
    return _m[path]


def _logp(M, X, yb, ys, rel=False):
    """log2 probability of each note's actual position (rel: relative to the model's first choice, so
    a note in a spot where nothing is clearly expected does not count as odd)."""
    if "members" in M:                       # the least favourable opinion counts
        return np.min([_logp(m, X, yb, ys, rel) for m in M["members"]], axis=0)
    if not M.get("hands", True) and X.shape[1] > M["button"].n_features_in_:
        X = np.delete(X, HAND_COLS, axis=1)
    out = np.zeros(len(X))
    for name, y in (("button", yb), ("sensor", ys)):
        b = y >= 0
        if not b.any():
            continue
        P = M[name].predict_proba(X[b])
        cls = list(M[name].classes_)
        col = np.array([cls.index(v) if v in cls else -1 for v in y[b]])
        p = np.where(col >= 0, P[np.arange(b.sum()), np.maximum(col, 0)], 1e-4)
        out[b] = np.log2(np.maximum(p, 1e-4)) - (np.log2(P.max(1)) if rel else 0.0)
    return out


def surprise(notes, sim=None, path=None, start=None, prefix=None, rel=False):
    """Bits of surprise per note (array aligned with `notes`; 0 for slide bodies without a head)."""
    M = model(path)
    out = np.zeros(len(notes))
    if M is None or not notes:
        return out
    X, yb, ys, idx = features(notes, sim, start=start, prefix=prefix, hands=M.get("hands", True))
    if len(X):
        out[idx] = -_logp(M, X, yb, ys, rel)
    return out


def surprise_many(cands, prefix=None, path=None):
    """The same for several alternative continuations of one prefix, in one model call.
    cands: list of note lists.  Returns a list of arrays (bits per note of each candidate)."""
    M = model(path)
    if M is None:
        return [np.zeros(len(c)) for c in cands]
    parts = [features(c, prefix=prefix, hands=M.get("hands", True)) for c in cands]
    if not sum(len(p[0]) for p in parts):
        return [np.zeros(len(c)) for c in cands]
    full = [p for p in parts if len(p[0])]
    lp = -_logp(M, np.concatenate([p[0] for p in full]), np.concatenate([p[1] for p in full]), np.concatenate([p[2] for p in full]))
    out, k = [], 0
    for c, p in zip(cands, parts):
        a = np.zeros(len(c))
        if len(p[0]):
            a[np.asarray(p[3], dtype=int)] = lp[k:k + len(p[0])]
        k += len(p[0])
        out.append(a)
    return out


def ref(key, default, who="steer"):
    """Reference numbers from well-liked charts the model(s) had not seen (tools/train_handlm.py fit)."""
    if not _ref and os.path.exists(corpus.find("handlm_ref.json")):
        _ref.update(__import__("json").load(open(corpus.find("handlm_ref.json"))))
    return _ref.get(who, {}).get(key, default)


def best_positions(notes, i, sim=None, path=None):
    """Buttons / sensors for note i, most likely first: [(position, probability)]"""
    M = model(path)
    X, yb, ys, idx = features(notes, sim, hands=M.get("hands", True))
    if not M.get("hands", True):
        X = np.delete(X, HAND_COLS, axis=1)
    r = int(np.where(idx == i)[0][0])
    out = {}
    for m in M.get("members", [M]):
        if yb[r] >= 0:
            P = m["button"].predict_proba(X[r:r + 1])[0]
            d = {int(c) + 1: float(p) for c, p in zip(m["button"].classes_, P)}
        else:
            P = m["sensor"].predict_proba(X[r:r + 1])[0]
            d = {SENS[int(c)]: float(p) for c, p in zip(m["sensor"].classes_, P)}
        for k, p in d.items():
            out[k] = min(out.get(k, 1.0), p)
    return sorted(out.items(), key=lambda z: -z[1])

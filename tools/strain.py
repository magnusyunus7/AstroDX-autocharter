"""Body lean and hand switches, judged against what the hands did in the seconds before.

Every other check in this project looks at one move at a time: how far a hand travels and how long it has.
A player who tried a generated chart said something those checks cannot see: after the first drop the
tapping made them tilt their body from side to side, the hands had to switch to the other position very
fast, and that a fast switch is fine after a calm stretch but not on top of seconds that were already fast
and twisting.  This tool measures exactly that, in official charts and in generated ones.

For every move of the two-handed simulator it keeps where both hands are, and from that:

  lean       mean of the two hands' left-right positions (-1 far left ... +1 far right; 0 = one hand each side)
  one-sided  both hands on the same half of the screen
  crossed    the right hand left of the left hand
  swing      the lean moved by SWING or more within SWING_S seconds (the body has to turn)
  switch     a hand lands on the other half of the screen, or the hands cross or uncross, with AVAIL s or less

and for the seconds before each move the load: onsets, swings and switches in the last WINDOW seconds.

  python tools/strain.py [name=dir_or_file ...]        compare with official charts
  python tools/strain.py show FILE [from] [to]          list the moves of one chart with lean and load
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, player
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
CACHE = os.path.join(corpus.DATA, "strain_official.pkl")
REF = os.path.join(corpus.DATA, "strain_ref.json")
HOME = (-0.6, 0.6)          # where an idle hand is taken to be, left and right
IDLE = 1.2                  # seconds without a job after which a hand counts as back home
HALF = 0.2                  # a hand this far past the centre line is on that half
SWING, SWING_S = 0.6, 0.5   # lean change that counts as a swing, and within how long
AVAIL = 0.25                # a switch is fast if the hand had this long or less
WINDOW = 5.0


def trace(notes, sim=None):
    """Per move, in time order: arrays t, hand, x, lean, onesided, crossed, wrong, effort, d, avail, flag."""
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    sim = sim or player.simulate(notes)
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"], x.get("si")), x)
        tk.setdefault((x["i"], x["kind"], None), x)
    mv = sorted(sim["moves"], key=lambda m: (m["t"], m["hand"]))
    state = [None, None]                      # per hand: (pos, end_t, end_pos)
    out = {k: [] for k in ("t", "hand", "x", "y", "ox", "lean", "onesided", "crossed", "wrong", "effort", "d", "avail", "flag", "i", "slide")}

    def where(h, t):
        s = state[h]
        if s is None or t - s[1] > IDLE:
            return (HOME[h], -0.6)
        return s[2] if t >= s[1] else s[0]
    for m in mv:
        x = tk.get((m["i"], m["kind"], m.get("si"))) or tk.get((m["i"], m["kind"], None))
        if x is None:
            continue
        h, t = m["hand"], m["t"]
        state[h] = (x["pos"], x["end_t"], x["end_pos"])
        me, other = x["pos"], where(1 - h, t)
        xl, xr = (me[0], other[0]) if h == 0 else (other[0], me[0])
        out["t"].append(t); out["hand"].append(h); out["x"].append(me[0]); out["y"].append(me[1]); out["ox"].append(other[0])
        out["lean"].append(0.5 * (xl + xr))
        out["onesided"].append((xl > HALF and xr > HALF) or (xl < -HALF and xr < -HALF))
        out["crossed"].append(xr < xl - 0.15)
        out["wrong"].append(me[0] > HALF if h == 0 else me[0] < -HALF)
        out["effort"].append(9.0 if m["flag"] else m["effort"]); out["d"].append(m["d"]); out["avail"].append(m["avail"])
        out["flag"].append(m["flag"]); out["i"].append(m["i"]); out["slide"].append(m["kind"] == "slide")
    return {k: np.array(v) for k, v in out.items()}


def events(tr):
    """Adds per-move booleans swing and switch, and the trailing load, to a trace."""
    t, lean = tr["t"], tr["lean"]
    n = len(t)
    swing = np.zeros(n, bool); switch = np.zeros(n, bool)
    last_swing = -9.0
    for k in range(n):
        a = int(np.searchsorted(t, t[k] - SWING_S - 1e-9))
        if k > a:
            w = lean[a:k]
            far = max(abs(lean[k] - w.max()), abs(lean[k] - w.min()))
            # the body turns: lean moves by SWING or more, and ends up leaning (not just coming back to the middle)
            if far >= SWING and abs(lean[k]) >= 0.3 and t[k] - last_swing > 0.3:
                swing[k] = True
                last_swing = t[k]
        fast = tr["avail"][k] <= AVAIL + 1e-9
        prev_crossed = tr["crossed"][k - 1] if k else False
        if fast and not tr["slide"][k] and (tr["wrong"][k] or tr["crossed"][k] != prev_crossed) and tr["d"][k] > 0.3:
            switch[k] = True
    tr["swing"], tr["switch"] = swing, switch
    # onsets (distinct times of note heads) in the trailing window, and swings + switches in it
    ts = np.unique(np.round(t[~tr["slide"]], 3))
    lo = np.searchsorted(ts, t - WINDOW - 1e-9); hi = np.searchsorted(ts, t - 1e-6)
    tr["load"] = (hi - lo).astype(float)
    ev = (swing | switch).astype(float)
    cs = np.concatenate([[0.0], np.cumsum(ev)])
    a = np.searchsorted(t, t - WINDOW - 1e-9)
    tr["twists"] = cs[np.arange(n)] - cs[a]                # twisting moves in the window before this one
    tr["twist"] = swing | switch
    return tr


def per_chart(notes):
    tr = events(trace(notes))
    t = tr["t"]
    n = len(t)
    dur = max(1.0, t[-1] - t[0]) if n else 1.0
    tw = tr["twist"]
    # the busiest window: most twisting moves in any WINDOW seconds
    cs = np.concatenate([[0.0], np.cumsum(tw.astype(float))])
    b = np.searchsorted(t, t + WINDOW + 1e-9)
    peak = float((cs[b] - cs[np.arange(n)]).max()) if n else 0.0
    # twisting moves that come on top of a loaded window: the window before already had LOADED onsets and a twist
    return {"moves": n, "minutes": dur / 60.0, "onesided": float(tr["onesided"].mean()) if n else 0.0,
            "crossed": float(tr["crossed"].mean()) if n else 0.0, "wrong": float(tr["wrong"].mean()) if n else 0.0,
            "swings": int(tr["swing"].sum()), "switches": int(tr["switch"].sum()), "twists": int(tw.sum()),
            "peak": peak, "lean_abs": float(np.abs(tr["lean"]).mean()) if n else 0.0,
            "tw_load": tr["load"][tw].tolist(), "tw_before": tr["twists"][tw].tolist(),
            "all_load": tr["load"].tolist(), "all_before": tr["twists"].tolist()}


def load(path):
    if os.path.isdir(path):
        out = []
        for f in sorted(glob.glob(os.path.join(path, "*.pkl"))):
            d = pickle.load(open(f, "rb"))
            out.append(d["notes"] if isinstance(d, dict) else d)
        return out
    if path.endswith(".pkl"):
        d = pickle.load(open(path, "rb"))
        return [d["notes"] if isinstance(d, dict) else d]
    from autochart import simai
    md = simai.read_maidata(path)
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    return [simai.parse_chart(md["inote_%d" % k])[0]]


def official():
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        return pickle.load(open(CACHE, "rb"))
    from joblib import Parallel, delayed
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+")]
    rows = Parallel(n_jobs=int(os.environ.get("JOBS", 4)))(delayed(per_chart)(c["notes"]) for c in cs)
    out = [dict(r, cid=c["cid"], level=c["level"], good=lab.get(str(c["cid"]), {}).get("label") == "good") for r, c in zip(rows, cs)]
    pickle.dump(out, open(CACHE, "wb"))
    return out


def show(path, t0=0.0, t1=1e9):
    notes = sorted(load(path)[0], key=lambda n: (n["sec"], str(n["p"])))
    tr = events(trace(notes))
    for k in range(len(tr["t"])):
        if not (t0 <= tr["t"][k] <= t1):
            continue
        n = notes[int(tr["i"][k])]
        print("%7.2f  %s  %-5s %-4s  lean %+.2f %s%s%s  effort %.2f  load %2d  twists before %d%s%s" % (
            tr["t"][k], "LR"[int(tr["hand"][k])], "trace" if tr["slide"][k] else n["k"], n["p"], tr["lean"][k],
            "one-sided " if tr["onesided"][k] else "          ", "crossed " if tr["crossed"][k] else "        ",
            "wrong-side " if tr["wrong"][k] else "           ", tr["effort"][k], tr["load"][k], tr["twists"][k],
            "  SWING" if tr["swing"][k] else "", "  SWITCH" if tr["switch"][k] else ""))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        show(sys.argv[2], *(float(x) for x in sys.argv[3:5]))
        sys.exit()
    off = official()
    sets = [("well-liked 13/13+", [r for r in off if r["good"] and r["level"] in ("13", "13+")]),
            ("all DX 13/13+", [r for r in off if r["level"] in ("13", "13+")]),
            ("all DX 14/14+", [r for r in off if r["level"] in ("14", "14+")])]
    for a in sys.argv[1:]:
        name, path = a.split("=", 1) if "=" in a else (os.path.basename(a), a)
        sets.append((name, [per_chart(n) for n in load(path)]))
    def col(r, f):
        v = [f(x) for x in r]
        return "%7.1f (%5.1f-%5.1f)" % (np.median(v), np.percentile(v, 10), np.percentile(v, 90)) if len(v) > 3 else "   " + " ".join("%.1f" % x for x in v)
    ROWS = [("moves with both hands on one half, %", lambda x: 100 * x["onesided"]),
            ("moves with the hands crossed, %", lambda x: 100 * x["crossed"]),
            ("moves on the other hand's half, %", lambda x: 100 * x["wrong"]),
            ("body swings per minute", lambda x: x["swings"] / x["minutes"]),
            ("fast switches per minute", lambda x: x["switches"] / x["minutes"]),
            ("twisting moves per minute (either)", lambda x: x["twists"] / x["minutes"]),
            ("most twisting moves in any 5 s", lambda x: x["peak"]),
            ("twisting moves that follow 2+ in the 5 s before, per minute", lambda x: sum(1 for b in x["tw_before"] if b >= 2) / x["minutes"]),
            ("twisting moves that follow 4+ in the 5 s before, per minute", lambda x: sum(1 for b in x["tw_before"] if b >= 4) / x["minutes"]),
            ("share of twisting moves that follow 2+ others, %", lambda x: 100.0 * sum(1 for b in x["tw_before"] if b >= 2) / max(1, len(x["tw_before"])))]
    print("%-62s" % "median (10th-90th percentile of charts)" + "".join("%24s" % n[:22] for n, _ in sets))
    for label, f in ROWS:
        print("%-62s" % label + "".join("%24s" % col(r, f) for _, r in sets))
    print("%-62s" % "charts" + "".join("%24d" % len(r) for _, r in sets))

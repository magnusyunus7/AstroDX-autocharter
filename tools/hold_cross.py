"""While one hand holds, does the other hand have to play on the far side of it?

For every note a free hand plays while the other hand is on a hold: is the note beyond the holding hand
(the left hand playing to the right of the right hand, or the other way round)?  Counted for official
charts and for generated ones.  Hands are the simulator's (by gut).

  python tools/hold_cross.py "label=path" ...       path: a folder of .pkl charts, one .pkl, or a maidata.txt
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
REF = os.path.join(corpus.DATA, "hold_cross_ref.json")
MARGIN = 0.15          # how far beyond the holding hand, in screen radii
LONG = 0.75            # a hold this long (seconds) pins the hand for good


def events(notes, sim=None):
    """[(time, note index of the hold, note index played, how far beyond the holding hand, seconds since the hold began, hold length)]"""
    sim = sim or player.simulate(notes)
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    mv = [m for m in sim["moves"] if not m["flag"]]
    holds = []
    for m in mv:
        x = tk.get((m["i"], m["kind"]))
        if m["kind"] == "hold" and x and x["end_t"] - m["t"] >= 0.3:
            holds.append((m["t"], x["end_t"], m["hand"], player.pos_of(notes[m["i"]]["p"])[0], m["i"]))
    out = []
    for m in mv:
        if m["kind"] == "slide":
            continue
        for t0, t1, h, hx, hi in holds:
            if h != m["hand"] and t0 + 0.02 < m["t"] < t1 - 0.05:
                x = player.pos_of(notes[m["i"]]["p"])[0]
                beyond = (x - hx) if m["hand"] == 0 else (hx - x)      # left hand right of the right hand, or the reverse
                out.append((m["t"], hi, m["i"], beyond, m["t"] - t0, t1 - t0))
                break
    return out


def offsets(notes, ev):
    """Where the free hand's ring notes sit relative to the held button: steps clockwise round the ring for a hold
    on the right half (4 is straight across); holds on the left half are mirrored onto those."""
    out = [0] * 8
    for t, hi, i, b, since, length in ev:
        h, x = notes[hi]["p"], notes[i]["p"]
        if isinstance(h, int) and isinstance(x, int):
            right = player.pos_of(h)[0] > 0
            out[((x - h) if right else (h - x)) % 8] += 1
    return out


def per_chart(notes):
    ev = events(notes)
    n = len(ev)
    c = sum(1 for e in ev if e[3] > MARGIN)
    lg = [e for e in ev if e[5] >= LONG]
    return {"n": n, "crossed": c, "long_n": len(lg), "long_crossed": sum(1 for e in lg if e[3] > MARGIN),
            "runs": len({e[1] for e in ev if e[3] > MARGIN}), "holds": len({e[1] for e in ev}), "offsets": offsets(notes, ev)}


def load(path):
    import transition_study as TS
    if os.path.isdir(path):
        return [(os.path.basename(f), TS.load(f)) for f in sorted(glob.glob(os.path.join(path, "*.pkl")))]
    return [(os.path.basename(path), TS.load(path))]


def reference(k=80):
    if os.path.exists(REF):
        return json.load(open(REF))
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14") and lab.get(str(c["cid"]), {}).get("label") == "good"]
    rng = np.random.default_rng(1)
    cs = [cs[i] for i in sorted(rng.choice(len(cs), min(k, len(cs)), replace=False))]
    rows = [per_chart(c["notes"]) for c in cs]
    out = summary(rows)
    out["charts"] = len(rows)
    json.dump(out, open(REF, "w"), indent=1)
    return out


def summary(rows):
    share = [r["crossed"] / r["n"] for r in rows if r["n"] >= 10]
    hs = [r["runs"] / r["holds"] for r in rows if r["holds"] >= 5]
    q = lambda v, p: float(np.percentile(v, p)) if v else float("nan")
    off = np.sum([r["offsets"] for r in rows], axis=0).astype(float)
    return {"offsets": [float(v) for v in off / max(1.0, off.sum())],
            "pooled": sum(r["crossed"] for r in rows) / max(1, sum(r["n"] for r in rows)),
            "pooled_long": sum(r["long_crossed"] for r in rows) / max(1, sum(r["long_n"] for r in rows)),
            "holds_with_crossing": sum(r["runs"] for r in rows) / max(1, sum(r["holds"] for r in rows)),
            "p10": q(share, 10), "p50": q(share, 50), "p90": q(share, 90), "h10": q(hs, 10), "h90": q(hs, 90)}


def main():
    ref = reference()
    sets = [(a.split("=", 1)[0], load(a.split("=", 1)[1])) for a in sys.argv[1:]]
    S = [(lab, summary([per_chart(n) for _, n in cs])) for lab, cs in sets]
    print("%-74s %14s " % ("", "well-liked DX") + " ".join("%12s" % lab[:12] for lab, _ in S) + "   official 10-90%")
    for key, text, lo, hi in (("pooled", "notes played during the other hand's hold: beyond the holding hand, %", "p10", "p90"),
                              ("pooled_long", "the same, holds of 0.75 s or more, %", None, None),
                              ("holds_with_crossing", "holds during which the free hand has to play beyond the holding hand, %", "h10", "h90")):
        print("%-74s %14.1f " % (text, 100 * ref[key]) + " ".join("%12.1f" % (100 * s[key]) for _, s in S) +
              ("   %.1f - %.1f" % (100 * ref[lo], 100 * ref[hi]) if lo else ""))
    print("\nwhere the free hand's ring notes sit, counted from the held button (holds on the left half mirrored), %")
    names = ["same button", "next button clockwise", "2 clockwise", "3 clockwise", "straight across", "3 anticlockwise", "2 anticlockwise", "next button anticlockwise"]
    for k in range(8):
        print("  %-72s %14.1f " % (names[k], 100 * ref["offsets"][k]) + " ".join("%12.1f" % (100 * s["offsets"][k]) for _, s in S))
    print("  %-72s %14s " % ("difference from official (share of notes that would have to move)", "") +
          " ".join("%12.1f" % (50 * sum(abs(a - b) for a, b in zip(s["offsets"], ref["offsets"]))) for _, s in S))


if __name__ == "__main__":
    main()

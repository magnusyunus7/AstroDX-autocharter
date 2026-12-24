"""Touch notes: how far does the hand that plays one have to come, and how much time does it get?

A touch note shows up later than a ring note (it does not travel in from the middle), so a touch far from where
the hand is, with little time, is the awkward kind.  For every touch note (hands from the by-gut simulator):
the distance the playing hand travels to it and the time since that hand was last busy.

  python tools/touch_reach.py "label=path" ...
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
REF = os.path.join(corpus.DATA, "touch_reach_ref.json")
FAR, VERY_FAR = 0.8, 1.2          # screen radii: about 2 and 3 buttons along the ring


def per_chart(notes):
    sim = player.simulate(notes)
    out = {"n": 0, "quick": 0, "quick_far": 0, "quick_very_far": 0, "far": 0, "other_side": 0, "quick_other_side": 0, "flag": 0, "d": []}
    for m in sim["moves"]:
        n = notes[m["i"]]
        if n["k"] not in ("touch", "thold") or m["kind"] == "slide":
            continue
        out["n"] += 1
        if m["flag"]:
            out["flag"] += 1
            continue
        beats = m["avail"] * n["bpm"] / 60.0
        quick = beats <= 0.5001
        x = player.pos_of(n["p"])[0]
        across = (x if m["hand"] == 0 else -x) > 0.25           # on the other hand's half
        out["quick"] += quick
        out["far"] += m["d"] > FAR
        out["quick_far"] += quick and m["d"] > FAR
        out["quick_very_far"] += quick and m["d"] > VERY_FAR
        out["other_side"] += across
        out["quick_other_side"] += quick and across
        out["d"].append(float(m["d"]))
    return out


KEYS = (("quick", "the playing hand had an 8th note or less, %"),
        ("far", "the hand came from more than two buttons away, %"),
        ("quick_far", "both: an 8th or less and more than two buttons away, %"),
        ("quick_very_far", "an 8th or less and more than three buttons away, %"),
        ("other_side", "touch on the other hand's half of the screen, %"),
        ("quick_other_side", "an 8th or less and on the other hand's half, %"),
        ("flag", "no hand free for it, %"))


def summary(rows):
    n = max(1, sum(r["n"] for r in rows))
    s = {k: sum(r[k] for r in rows) / n for k, _ in KEYS}
    s["median_d"] = float(np.median(np.concatenate([r["d"] for r in rows if r["d"]]))) if any(r["d"] for r in rows) else 0.0
    for k, _ in KEYS:
        per = [r[k] / r["n"] for r in rows if r["n"] >= 20]
        s[k + "_p10"], s[k + "_p90"] = (float(np.percentile(per, 10)), float(np.percentile(per, 90))) if per else (0.0, 0.0)
    return s


def reference(k=80):
    if os.path.exists(REF):
        return json.load(open(REF))
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14") and lab.get(str(c["cid"]), {}).get("label") == "good"]
    rng = np.random.default_rng(1)
    cs = [cs[i] for i in sorted(rng.choice(len(cs), min(k, len(cs)), replace=False))]
    out = summary([per_chart(c["notes"]) for c in cs])
    out["charts"] = len(cs)
    json.dump(out, open(REF, "w"), indent=1)
    return out


def load(path):
    import transition_study as TS
    if os.path.isdir(path):
        return [TS.load(f) for f in sorted(glob.glob(os.path.join(path, "*.pkl")))]
    return [TS.load(path)]


def main():
    ref = reference()
    S = [(a.split("=", 1)[0], summary([per_chart(n) for n in load(a.split("=", 1)[1])])) for a in sys.argv[1:]]
    print("%-66s %14s " % ("touch notes", "well-liked DX") + " ".join("%12s" % lab[:12] for lab, _ in S) + "   official 10-90%")
    for key, text in KEYS:
        print("%-66s %14.1f " % (text, 100 * ref[key]) + " ".join("%12.1f" % (100 * s[key]) for _, s in S) + "   %.1f - %.1f" % (100 * ref[key + "_p10"], 100 * ref[key + "_p90"]))
    print("%-66s %14.2f " % ("distance the hand travels to a touch note, median (screen radii)", ref["median_d"]) + " ".join("%12.2f" % s["median_d"] for _, s in S))


if __name__ == "__main__":
    main()

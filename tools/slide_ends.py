"""Where do slides start and end, and how much time does the tracing hand get afterwards?

For every traced slide (hands from the by-gut simulator): where the slide leaves the hand (home side, middle,
far side, crossed over the other hand), where its star sits for that hand, how long it travels, and how soon
that hand is needed again.  Official well-liked DX charts against generated ones.

  python tools/slide_ends.py "label=path" ...
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player, polish
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
REF = os.path.join(corpus.DATA, "slide_ends_ref.json")
CLS = ("home", "centre", "far", "crossed")


def per_chart(notes):
    sim = player.simulate(notes)
    rows = polish.after_slides(notes, sim)
    hand = {m["i"]: m["hand"] for m in sim["moves"] if m["kind"] == "slide" and not m["flag"]}
    out = {"n": 0, "cls": {c: 0 for c in CLS}, "quick": {c: 0 for c in CLS}, "rest": {c: 0 for c in CLS},
           "start_far": 0, "long": 0, "heads": sum(1 for n in notes if not n.get("nohead"))}
    for r in rows:
        n = notes[r["slide"]]
        h = hand.get(r["slide"])
        if h is None:
            continue
        out["n"] += 1
        out["cls"][r["cls"]] += 1
        out["quick"][r["cls"]] += r["gap"] <= 0.5001          # that hand is needed within an 8th note
        out["rest"][r["cls"]] += r["gap"] >= 0.9999           # that hand rests a beat or more
        sx = player.pos_of(n["p"])[0]
        out["start_far"] += (sx if h else -sx) < -0.25         # the star sits on the other hand's side
        out["long"] += max(float(s.get("dur", 0)) for s in n["slides"]) >= 1.0
    return out


def summary(rows):
    n = max(1, sum(r["n"] for r in rows))
    s = {"slides_per_100": 100.0 * n / max(1, sum(r["heads"] for r in rows)),
         "start_far": sum(r["start_far"] for r in rows) / n, "long": sum(r["long"] for r in rows) / n}
    for c in CLS:
        k = sum(r["cls"][c] for r in rows)
        s["end_" + c] = k / n
        s["quick_" + c] = sum(r["quick"][c] for r in rows) / max(1, k)
        s["rest_" + c] = sum(r["rest"][c] for r in rows) / max(1, k)
    away = [("far", "crossed")]
    ka = sum(r["cls"]["far"] + r["cls"]["crossed"] for r in rows)
    s["end_away"] = ka / n
    s["quick_away"] = sum(r["quick"]["far"] + r["quick"]["crossed"] for r in rows) / max(1, ka)
    s["rest_away"] = sum(r["rest"]["far"] + r["rest"]["crossed"] for r in rows) / max(1, ka)
    per = [(r["cls"]["far"] + r["cls"]["crossed"]) / r["n"] for r in rows if r["n"] >= 15]
    s["away_p10"], s["away_p90"] = (float(np.percentile(per, 10)), float(np.percentile(per, 90))) if per else (0.0, 0.0)
    per = [r["start_far"] / r["n"] for r in rows if r["n"] >= 15]
    s["startfar_p10"], s["startfar_p90"] = (float(np.percentile(per, 10)), float(np.percentile(per, 90))) if per else (0.0, 0.0)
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
    print("%-70s %14s " % ("", "well-liked DX") + " ".join("%12s" % lab[:12] for lab, _ in S) + "   official 10-90%")
    rows = [("slides_per_100", "traced slides per 100 notes", 1, None),
            ("start_far", "star sits on the other hand's side, %", 100, ("startfar_p10", "startfar_p90")),
            ("long", "slide travels a beat or more, %", 100, None),
            ("end_home", "slide leaves the hand on its own side, %", 100, None),
            ("end_centre", "... in the middle, %", 100, None),
            ("end_far", "... on the far side, %", 100, None),
            ("end_crossed", "... crossed over the other hand, %", 100, None),
            ("end_away", "far side or crossed, together, %", 100, ("away_p10", "away_p90")),
            ("quick_home", "ended on its own side: hand needed again within an 8th, %", 100, None),
            ("quick_centre", "ended in the middle: needed within an 8th, %", 100, None),
            ("quick_away", "ended far or crossed: needed within an 8th, %", 100, None),
            ("rest_home", "ended on its own side: hand rests a beat or more, %", 100, None),
            ("rest_centre", "ended in the middle: rests a beat or more, %", 100, None),
            ("rest_away", "ended far or crossed: rests a beat or more, %", 100, None)]
    for key, text, k, rng in rows:
        print("%-70s %14.1f " % (text, k * ref[key]) + " ".join("%12.1f" % (k * s[key]) for _, s in S) +
              ("   %.1f - %.1f" % (k * ref[rng[0]], k * ref[rng[1]]) if rng else ""))


if __name__ == "__main__":
    main()

"""Do official charts keep notes out of blind spots, and do generated charts?

  python tools/blind_spots.py [name=dir_or_file ...]
"""
import glob, json, os, pickle, sys
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import blind, corpus, player
import transition_study as TS
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
CACHE = os.path.join(corpus.DATA, "blind_official.pkl")


def one(notes):
    sim = player.simulate(notes)
    pins = blind.pinned(notes, sim)
    ex = blind.exposed(notes, pins)
    cov = blind.arm_cover(notes, pins=pins)
    mir = blind.arm_cover(notes, pins=pins, mirror=True)
    hand = {}
    for m in sim["moves"]:
        hand.setdefault(m["i"], m["hand"])
    st = Counter(blind.stacks(notes).values())
    heads = sum(1 for n in notes if not n.get("nohead"))
    touch = lambda idx: sum(1 for i in idx if not isinstance(notes[i]["p"], int))
    return {"heads": heads, "exposed": len(ex), "covered": len(cov), "mirror": len(mir),
            "cov_touch": touch(cov), "exp_touch": touch(ex), "mir_touch": touch(mir),
            "cov_other_hand": sum(1 for i, (h, j) in cov.items() if hand.get(i) != h),
            "cov_top": sum(1 for i, (h, j) in cov.items() if player.pos_of(notes[j]["p"])[1] > 0.3), "stacks": dict(st)}


def table(sets):
    rows = [("notes read while a hand is pinned, per 1000", lambda r: 1000 * sum(x["exposed"] for x in r) / sum(x["heads"] for x in r)),
            ("  of those: under that arm", lambda r: 100 * sum(x["covered"] for x in r) / max(1, sum(x["exposed"] for x in r))),
            ("  of those: would be under it if mirrored", lambda r: 100 * sum(x["mirror"] for x in r) / max(1, sum(x["exposed"] for x in r))),
            ("  touch notes among those: under the arm", lambda r: 100 * sum(x["cov_touch"] for x in r) / max(1, sum(x["exp_touch"] for x in r))),
            ("  touch notes: would be if mirrored", lambda r: 100 * sum(x["mir_touch"] for x in r) / max(1, sum(x["exp_touch"] for x in r))),
            ("notes under an arm, per 1000 notes", lambda r: 1000 * sum(x["covered"] for x in r) / sum(x["heads"] for x in r)),
            ("  played by the other hand, per 1000", lambda r: 1000 * sum(x["cov_other_hand"] for x in r) / sum(x["heads"] for x in r)),
            ("  arm raised to the top half, per 1000", lambda r: 1000 * sum(x["cov_top"] for x in r) / sum(x["heads"] for x in r))]
    for k in ("hold tail", "under a hold", "on a tap's lane", "touch on touch"):
        rows.append(("stacked: %s, per 1000" % k, lambda r, k=k: 1000 * sum(x["stacks"].get(k, 0) for x in r) / sum(x["heads"] for x in r)))
    rows.append(("stacked notes of any kind, per 1000", lambda r: 1000 * sum(sum(x["stacks"].values()) for x in r) / sum(x["heads"] for x in r)))
    print("%-46s" % "" + "".join("%14s" % n[:13] for n, _ in sets) + "   official 10-90%")
    ref = {}
    for lab, f in rows:
        per = [f([x]) for x in sets[0][1] if x["heads"] > 200 and (x["exposed"] > 15 or "per 1000" in lab)]
        ref[lab] = [f(sets[0][1]), float(np.percentile(per, 10)), float(np.percentile(per, 90))]
        print("%-46s" % lab + "".join("%14.1f" % f(r) for _, r in sets) + "   %.1f - %.1f" % (ref[lab][1], ref[lab][2]))
    return ref


if __name__ == "__main__":
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        off = pickle.load(open(CACHE, "rb"))
    else:
        off = [one(n) for n in TS.good_dx()]
        pickle.dump(off, open(CACHE, "wb"))
    sets = [("well-liked DX", off)]
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        files = sorted(glob.glob(os.path.join(path, "*.pkl"))) if os.path.isdir(path) else [path]
        sets.append((name, [one(TS.load(f)) for f in files]))
    ref = table(sets)
    json.dump(ref, open(os.path.join(corpus.DATA, "blind_ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

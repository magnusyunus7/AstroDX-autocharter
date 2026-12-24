"""Touch holds on the centre line: how many a chart has, and how often the free hand has to play on the far side
of the hand that holds one (crossing the held arm).  Ring holds are shown beside them.

  python tools/centre_holds.py "name=folder-or-chart" ...     official DX 13-14 first, then each argument
  SIM_HOLD_LOOK=0.8 python tools/centre_holds.py ...          the same with the old look-ahead rule
"""
import glob, json, os, pickle, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hold_cross as HC
from autochart import corpus, player, polish
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def split(notes):
    ev = HC.events(notes)
    out = {"centre": [0, 0, 0], "ring": [0, 0, 0]}          # notes, beyond, holds
    seen = {"centre": set(), "ring": set()}
    for t, hi, i, b, since, length in ev:
        k = "centre" if abs(player.pos_of(notes[hi]["p"])[0]) < 0.05 else "ring"
        out[k][0] += 1
        out[k][1] += b > HC.MARGIN
        seen[k].add(hi)
    for k in out:
        out[k][2] = len(seen[k])
    return out, sum(1 for n in notes if polish.centre_hold(n))


def group(label, charts):
    tot = {"centre": [0, 0, 0], "ring": [0, 0, 0]}
    nc = nn = 0
    for notes in charts:
        o, c = split(notes)
        nc += c
        nn += len(notes)
        for k in tot:
            for j in range(3):
                tot[k][j] += o[k][j]
    f = lambda v: "%4d notes by the free hand, %5.1f%% on the far side" % (v[0], 100.0 * v[1] / max(1, v[0]))
    print("%-30s %4.1f centre holds per 1000 notes | during centre holds: %s | during ring holds: %s" % (
        label, 1000.0 * nc / max(1, nn), f(tot["centre"]), f(tot["ring"])))


def main():
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    C = [c for c in corpus.load() if c.get("version") and int(str(c["version"])[:2]) >= 14 and c["level"] in ("13", "13+", "14")]
    good = [c for c in C if lab.get(str(c["cid"]), {}).get("label") == "good"]
    random.seed(3)
    random.shuffle(good)
    random.shuffle(C)
    print("simulator: %s" % ("by gut" if not player.HOLD_LOOK else "looking ahead on centre holds (%.1f)" % player.HOLD_LOOK))
    group("well-liked DX 13-14 (150)", [c["notes"] for c in good[:150]])
    group("all DX 13-14 (150)", [c["notes"] for c in C[:150]])
    for a in sys.argv[1:]:
        if "=" not in a:
            continue
        name, path = a.split("=", 1)
        group(name, [notes for _, notes in HC.load(path)])


if __name__ == "__main__":
    main()

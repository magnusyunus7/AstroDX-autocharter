"""Charts read on video with two different players: where do the players agree, and what does the simulator do there?

For every pair of reads of the same chart with the same question list (data/video_reads.json), moment by moment:
both players used the same hand or not, and whether the simulator (by gut) matches them.  Where two players
differ, the hand is a habit and not something the chart decides; where they agree, a simulator that differs is wrong.

  python tools/two_players.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import hand_fit as HF
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def pairs():
    by = {}
    for rid, r in HF.READS.items():
        by.setdefault((int(r.get("cid", rid)), r.get("question_set", "v2")), []).append((rid, r))
    return [(k, v) for k, v in by.items() if len(v) >= 2]


def compare(cid, qset, a, b, detail=True):
    notes = HF.CH[cid]["notes"]
    qs = HF.items(cid, qset)
    hand, marg = HF.expected(cid)
    A = [x.split() for x in a["answers"].split("|")]
    B = [x.split() for x in b["answers"].split("|")]
    out = {"both": 0, "same": 0, "same_sim": 0, "differ": 0, "differ_unsure": 0, "same_unsure": 0, "kinds": {}, "sim_a": [0, 0], "sim_b": [0, 0]}
    for qi, (q, x, y) in enumerate(zip(qs, A, B)):
        if q["kind"] in ("cover", "idle", "arm"):
            continue
        done = set()
        for j, ((i, kind), ha, hb) in enumerate(zip(q["keys"], x, y)):
            if (i, kind) in done:
                continue
            done.add((i, kind))
            exp = HF.lookup(hand, i, kind, q["kind"] == "slide" and j == 0)
            mg = marg.get((i, kind), marg.get((i, "tap"), 9.0))
            for h, key in ((ha, "sim_a"), (hb, "sim_b")):
                if h in "LR" and exp in ("L", "R"):
                    out[key][1] += 1; out[key][0] += h == exp
            if ha not in "LR" or hb not in "LR":
                continue
            out["both"] += 1
            k = out["kinds"].setdefault(q["kind"], [0, 0, 0])      # moments, players agree, simulator right where they agree
            k[0] += 1
            if ha == hb:
                out["same"] += 1; k[1] += 1
                out["same_unsure"] += mg < 0.15
                if exp == ha:
                    out["same_sim"] += 1; k[2] += 1
                elif detail:
                    print("   players agree (%s), simulator says %s: Q%d %s %s%s, cost gap %.2f" % (ha, exp, qi + 1, q["kind"], notes[i]["k"], notes[i]["p"], mg))
            else:
                out["differ"] += 1
                out["differ_unsure"] += mg < 0.4
                if detail:
                    print("   players differ (%s / %s), simulator says %s: Q%d %s %s%s, cost gap %.2f" % (ha, hb, exp, qi + 1, q["kind"], notes[i]["k"], notes[i]["p"], mg))
    return out


def main():
    tot = {"both": 0, "same": 0, "same_sim": 0, "differ": 0, "differ_unsure": 0}
    for (cid, qset), rs in pairs():
        (ra, a), (rb, b) = rs[0], rs[1]
        print("%s (chart %d, question list %s): %s and %s" % (HF.CH[cid]["title"], cid, qset, a["video"], b["video"]))
        o = compare(cid, qset, a, b)
        for k in tot:
            tot[k] += o[k]
        print("   moments both readers could see: %d; same hand %d (%.0f%%); simulator right on %d of those %d; players differ on %d (the simulator was unsure, cost gap under 0.4, on %d of them)" % (
            o["both"], o["same"], 100.0 * o["same"] / max(1, o["both"]), o["same_sim"], o["same"], o["differ"], o["differ_unsure"]))
        print("   simulator against player 1: %d of %d; against player 2: %d of %d" % (o["sim_a"][0], o["sim_a"][1], o["sim_b"][0], o["sim_b"][1]))
        print("   by kind (moments, players agree, simulator right where they agree): " + "  ".join("%s %d/%d/%d" % (k, v[0], v[1], v[2]) for k, v in sorted(o["kinds"].items())))
    if tot["both"]:
        print("\nall pairs: %d moments; two players use the same hand on %d (%.0f%%); where they agree the simulator is right on %d of %d (%.0f%%); they differ on %d, the simulator unsure on %d of those" % (
            tot["both"], tot["same"], 100.0 * tot["same"] / tot["both"], tot["same_sim"], tot["same"], 100.0 * tot["same_sim"] / max(1, tot["same"]), tot["differ"], tot["differ_unsure"]))


if __name__ == "__main__":
    main()

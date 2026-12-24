"""How well does the simulator's choice of hand match blind reads of hand-cam videos (data/video_reads.json),
and which settings match best?  Each video is one player; settings are judged on all videos and on each one.

  python tools/hand_fit.py            current settings
  python tools/hand_fit.py sweep      try a grid of settings
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
import video_blind as VB
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
READS = json.load(open(os.path.join(corpus.DATA, "video_reads.json"), encoding="utf-8"))
CH = {c["cid"]: c for c in corpus.load()}
# the questions of a chart do not depend on the settings (only the expected hands do): fix them once
_fixed = {}


def items(cid, qset):
    """[(question kind, note index, task kind)] in the order the reader answered, from the default simulator."""
    key = (cid, qset)
    if key not in _fixed:
        os.environ.pop("VB_V1", None)
        os.environ["VB_SET"] = qset or "v2"
        VB.SIM_BEAM = None
        z, p = player.ZONE_W, player.PAIR_W
        player.ZONE_W, player.PAIR_W = BASE
        _fixed[key] = VB.questions(CH[cid]["notes"], 0.0, raw=True)
        player.ZONE_W, player.PAIR_W = z, p
    return _fixed[key]


BASE = (player.ZONE_W, player.PAIR_W)


MARGINS = []      # (how much dearer the other hand was, simulator right?, question kind, note kind, task kind)
ARMS = []         # (button held, hand the reader saw, where the reader saw its forearm cross the rim)


def expected(cid, beam=None):
    """The simulator's hands for a chart: {(note, task kind): [(which slide, hand)]} and the cost gaps."""
    sim = player.simulate(CH[cid]["notes"], beam=beam) if beam else player.simulate(CH[cid]["notes"])
    hands, marg = {}, {}
    for m in sim["moves"]:
        hands.setdefault((m["i"], m["kind"]), []).append((m.get("si"), "LR"[m["hand"]] if not m["flag"] else "?"))
        marg[(m["i"], m["kind"])] = m.get("margin", 9.0)
    return hands, marg


def lookup(hands, i, kind, names_first):
    """The simulator's hand for one item.  A star with two different slides traced by different hands is only
    scored where the question named the slide (the first one, in a slide question's heading): elsewhere the
    reader could not know which was meant, and the item is left out ("unclear")."""
    v = hands.get((i, kind)) or hands.get((i, "tap"))
    if not v:
        return "?"
    if len(set(x for _, x in v)) == 1:
        return v[0][1]
    if names_first:
        for si, x in v:
            if si == 0:
                return x
    return "unclear"


def score(beam=None, detail=False):
    tot, per = {}, {}
    del MARGINS[:]
    del ARMS[:]
    for rid, r in READS.items():
        cid = int(r.get("cid", rid))
        qs = items(cid, r.get("question_set", "v2"))
        hand, marg = expected(cid, beam)
        ans = [x.split() for x in r["answers"].split("|")]
        for q, an in zip(qs, ans):
            if q["kind"] in ("cover", "idle"):
                continue
            if q["kind"] == "arm":
                ARMS.append((q["arm"]["button"], an[0], an[1] if len(an) > 1 else "?"))
                an = an[:1]
            done = set()
            for j, ((i, kind), h) in enumerate(zip(q["keys"], an)):
                if (i, kind) in done:
                    continue                                   # the same slide written twice: one moment
                done.add((i, kind))
                exp = lookup(hand, i, kind, q["kind"] == "slide" and j == 0)
                if h in "LR" and exp in ("L", "R"):
                    mg = marg.get((i, kind), marg.get((i, "tap"), 9.0))
                    MARGINS.append((mg, h == exp, q["kind"], CH[cid]["notes"][i]["k"], kind))
                    for k in ("hold" if q["kind"] == "arm" else q["kind"], "all", "video %s" % (r.get("player") or r["title"])[:14]):
                        a = tot.setdefault(k, [0, 0]); a[1] += 1; a[0] += h == exp
                    if detail and h != exp:
                        print("   differs: %s Q%d %s reader %s simulator %s" % ((r.get("player") or r["title"])[:14], qs.index(q) + 1, CH[cid]["notes"][i]["k"] + str(CH[cid]["notes"][i]["p"]), h, exp))
    return tot


def show(tot, label):
    print("%-34s " % label + "  ".join("%s %d/%d" % (k, a, b) for k, (a, b) in sorted(tot.items())))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        for z in (0.0, 0.25, 0.5, 0.75, 1.0):
            for p in (0.0, 0.5):
                for beam in (1, 20):
                    player.ZONE_W, player.PAIR_W = z, p
                    show(score(beam), "side %.2f pair %.1f %s" % (z, p, "gut" if beam == 1 else "planned"))
    else:
        show(score(20), "planning 20 assignments ahead")
        show(score(detail=True), "current settings (by gut)" if player.BEAM == 1 else "current settings")
        print("\nhow sure the simulator was (cost gap to the other hand) against how often it was right:")
        for lo, hi in ((0, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.0), (1.0, 99)):
            x = [ok for mg, ok, *_ in MARGINS if lo <= mg < hi]
            print("   gap %.2f to %-5s %3d of %3d right%s" % (lo, "%.2f" % hi if hi < 99 else "more", sum(x), len(x), "  (%.0f%%)" % (100.0 * sum(x) / len(x)) if x else ""))
        for nk in ("tap", "hold", "touch", "slide star", "slide trace"):
            x = [(mg, ok) for mg, ok, qk, k, tk in MARGINS if (k if k != "slide" else ("slide trace" if tk == "slide" else "slide star")) == nk]
            if x:
                print("   %-11s %3d of %3d right; of the unsure ones (gap under 0.15) %d of %d" % (nk, sum(ok for _, ok in x), len(x), sum(ok for mg, ok in x if mg < 0.15), sum(1 for mg, ok in x if mg < 0.15)))

        if ARMS:
            from autochart import blind

            def arm_err(sh):
                e, n, xs = 0.0, 0, 0
                for b, hand, a in ARMS:
                    got = VB.arm_read_value(a)
                    if hand not in "LR" or got == "bad":
                        continue
                    h = "LR".index(hand)
                    exp = VB.arm_exit_value(b, h, (sh[0] if h else -sh[0], sh[1]))
                    if (exp is None) != (got is None):
                        xs += 1
                    elif exp is not None:
                        d = abs(exp - got) % 8
                        e += min(d, 8 - d); n += 1
                return e / max(1, n), n, xs
            cur = (blind.SHOULDER[1][0], blind.SHOULDER[1][1])
            e, n, xs = arm_err(cur)
            print("\nforearm of a holding hand, %d frames: model's rim crossing is off by %.2f buttons on average (%d frames), over-the-screen or not wrong in %d" % (len(ARMS), e, n, xs))
            best = min(((arm_err((x / 20.0, -y / 20.0)), (x / 20.0, -y / 20.0)) for x in range(0, 41, 2) for y in range(20, 61, 2)), key=lambda z: (z[0][2], z[0][0]))
            print("   best shoulder point on a grid: (%.2f, %.2f): off by %.2f buttons, wrong side of the question in %d   [now (%.2f, %.2f)]" % (best[1][0], best[1][1], best[0][0], best[0][2], cur[0], cur[1]))

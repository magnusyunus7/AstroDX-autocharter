"""Where notes sit around holds, touches and slides, and which side leads.

Everything here is read straight off the chart (no hand simulator), so it cannot
inherit the simulator's opinions.

  python tools/transition_study.py            well-liked DX charts next to generated ones
  python tools/transition_study.py <files>    the same for given pkl / maidata files
"""
import glob, json, math, os, pickle, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, player, simai
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def side(p):
    x = player.pos_of(p)[0]
    return 1 if x > 0.05 else -1 if x < -0.05 else 0


def mirror(p):
    if isinstance(p, int):
        return 9 - p
    if p[0] == "C":
        return p
    i = int(p[1])
    return p[0] + str(9 - i if p[0] in "AB" else (10 - i - 1) % 8 + 1)


def end_of(n):
    """(end beat, end position) of a note."""
    if n["k"] == "slide":
        s = max(n["slides"], key=lambda s: s["delay"] + s["dur"])
        return float(n["t"]) + float(s["delay"]) + float(s["dur"]), s["segs"][-1][1]
    return float(n["t"]) + float(n.get("dur", 0.0)), n["p"]


def study(notes):
    S = defaultdict(Counter)
    L = defaultdict(list)
    heads = [n for n in notes if not n.get("nohead")]
    heads.sort(key=lambda n: float(n["t"]))
    by = defaultdict(list)
    for n in heads:
        by[float(n["t"])].append(n)
    ts = sorted(by)
    # ---- A. which side
    for n in heads:
        s = side(n["p"])
        if s:
            S["side_all"]["R" if s > 0 else "L"] += 1
            S["side_" + n["k"]]["R" if s > 0 else "L"] += 1
            if n.get("br"):
                S["side_break"]["R" if s > 0 else "L"] += 1
    singles = [(t, by[t][0]) for t in ts if len(by[t]) == 1]
    if ts and len(by[ts[0]]) == 1 and side(by[ts[0]][0]["p"]):
        S["side_first"]["R" if side(by[ts[0]][0]["p"]) > 0 else "L"] += 1
    busy_until = -9.0
    for t in ts:
        g = by[t]
        if len(g) == 1 and side(g[0]["p"]) and t - busy_until >= 2.0:
            S["side_after_rest"]["R" if side(g[0]["p"]) > 0 else "L"] += 1
        busy_until = max(busy_until, max(end_of(n)[0] for n in g))
    for t, n in singles:
        s = side(n["p"])
        if not s or n["k"] not in ("tap", "hold", "slide"):
            continue
        f = t % 1.0
        if f < 1e-6:
            S["side_onbeat"]["R" if s > 0 else "L"] += 1
        elif abs(f - 0.5) < 1e-6:
            S["side_offbeat"]["R" if s > 0 else "L"] += 1
    run = []
    def close(run):
        if len(run) >= 4:
            s = side(run[0][1]["p"])
            if s:
                S["side_stream_start"]["R" if s > 0 else "L"] += 1
    for t, n in singles:
        if run and t - run[-1][0] <= 0.2501 and n["k"] == "tap" and float(n["t"]) == t:
            run.append((t, n))
        else:
            close(run)
            run = [(t, n)] if n["k"] == "tap" else []
    close(run)
    if ts:
        w = defaultdict(list)
        for n in heads:
            if side(n["p"]):
                w[int(float(n["t"]) // 4)].append(side(n["p"]) > 0)
        for k, v in w.items():
            if len(v) >= 4:
                r = sum(v) / len(v)
                S["window"]["n"] += 1
                S["window"]["right_heavy"] += r >= 0.8
                S["window"]["left_heavy"] += r <= 0.2
                S["window"]["all_right"] += r == 1.0
                S["window"]["all_left"] += r == 0.0
    # ---- B/C. holds
    for h in heads:
        if h["k"] != "hold" or float(h.get("dur", 0)) < 1.0 or not isinstance(h["p"], int):
            continue
        t0, t1 = float(h["t"]), float(h["t"]) + float(h["dur"])
        mir = h["p"] >= 5
        hp = 9 - h["p"] if mir else h["p"]
        inside = [n for n in heads if t0 + 1e-6 < float(n["t"]) < t1 - 1e-6]
        with_ = [n for n in by[t0] if n is not h]
        S["hold"]["n"] += 1
        S["hold"]["with_partner"] += bool(with_)
        S["hold"]["with_inside"] += bool(inside)
        S["hold"]["inside_notes"] += len(inside)
        S["hold"]["beats"] += t1 - t0
        if inside:
            S["side_hold_pinned"]["L" if mir else "R"] += 1
        for n in with_:
            q = mirror(n["p"]) if mir else n["p"]
            s = side(q)
            S["hold_partner"]["same_side" if s > 0 else "other_side" if s < 0 else "centre"] += 1
            if isinstance(q, int):
                S["hold_partner_ring"][min((q - hp) % 8, (hp - q) % 8)] += 1
        prev_t = t0
        for n in inside:
            q = mirror(n["p"]) if mir else n["p"]
            s = side(q)
            key = "same_side" if s > 0 else "other_side" if s < 0 else "centre"
            S["hold_inside"][key] += 1
            S["hold_inside_kind"][n["k"]] += 1
            gap = float(n["t"]) - prev_t
            if gap > 1e-6:
                S["hold_inside_gap_" + key]["le_quarter" if gap <= 0.2501 else "le_half" if gap <= 0.5001 else "slower"] += 1
            prev_t = float(n["t"])
            if isinstance(q, int):
                d = min((q - hp) % 8, (hp - q) % 8)
                S["hold_inside_ring"][d] += 1
                S["hold_inside_tab"][(hp, q)] += 1
                if d == 1:
                    S["hold_inside_adjacent"]["same_side" if q <= 4 else "other_side"] += 1
        after = [t for t in ts if t >= t1 - 1e-6]
        if after and after[0] - t1 <= 2.0:
            S["hold_next"]["n"] += 1
            S["hold_next"]["immediately"] += after[0] - t1 <= 0.01
            S["hold_next"]["within_half"] += after[0] - t1 <= 0.5001
            for n in by[after[0]]:
                q = mirror(n["p"]) if mir else n["p"]
                s = side(q)
                S["hold_next_side"]["same_side" if s > 0 else "other_side" if s < 0 else "centre"] += 1
                if isinstance(q, int) and after[0] - t1 <= 0.5001:
                    S["hold_next_ring_quick"][min((q - hp) % 8, (hp - q) % 8)] += 1
    # ---- D. touches
    last_pos = []                       # recent end positions (time, xy)
    prev_t, prev_kind = None, None
    for t in ts:
        g = by[t]
        for n in g:
            if n["k"] == "touch":
                S["touch"]["n"] += 1
                S["touch_sensor"][n["p"][0]] += 1
                if prev_t is not None:
                    gap = t - prev_t
                    spb = 60.0 / n["bpm"]
                    S["touch_gap"]["le_quarter" if gap <= 0.2501 else "le_half" if gap <= 0.5001 else "le_one" if gap <= 1.0001 else "slower"] += 1
                    L["touch_gap_s"].append(gap * spb)
                    if last_pos:
                        d = min(math.dist(player.pos_of(n["p"]), xy) for _, xy in last_pos[-2:])
                        fq = gap <= 0.5001
                        S["touch_reach"]["n_quick" if fq else "n_slow"] += 1
                        S["touch_reach"]["far_quick" if fq else "far_slow"] += d > 1.0
                        S["touch_reach"]["near_quick" if fq else "near_slow"] += d < 0.55
                        if prev_kind != "touch":
                            S["touch_entry"]["n"] += 1
                            S["touch_entry"]["quick"] += fq
                            S["touch_entry"]["far"] += d > 1.0
                            S["touch_entry"]["far_quick"] += fq and d > 1.0
            elif prev_kind == "touch" and prev_t is not None and n["k"] in ("tap", "hold", "slide"):
                gap = t - prev_t
                d = min(math.dist(player.pos_of(n["p"]), xy) for _, xy in last_pos[-2:]) if last_pos else 0.0
                S["touch_exit"]["n"] += 1
                S["touch_exit"]["quick"] += gap <= 0.5001
                S["touch_exit"]["far"] += d > 1.0
                S["touch_exit"]["far_quick"] += gap <= 0.5001 and d > 1.0
        for n in g:
            last_pos.append((t, player.pos_of(end_of(n)[1])))
        prev_t = t
        prev_kind = "touch" if all(n["k"] in ("touch", "thold") for n in g) else g[0]["k"] if len(g) == 1 else "mixed"
    # ---- E. slides
    for n in heads:
        if n["k"] != "slide":
            continue
        t0 = float(n["t"])
        for s in n["slides"]:
            e = s["segs"][-1][1]
            te = t0 + float(s["delay"]) + float(s["dur"])
            ss, se = side(n["p"]), side(e)
            cross = ss != se
            S["slide"]["n"] += 1
            S["slide"]["cross"] += cross
            S["slide_start"]["R" if ss > 0 else "L"] += 1
            S["slide_end"]["R" if se > 0 else "L"] += 1
            S["slide_shape"][s["segs"][0][0] if len(s["segs"]) == 1 else "multi"] += 1
            S["slide_span"][min((e - n["p"]) % 8, (n["p"] - e) % 8)] += 1
            L["slide_wait"].append(float(s["delay"]))
            L["slide_dur"].append(float(s["dur"]))
            mir = ss < 0
            # notes while the slide is being traced (after the star tap, before the slide ends)
            ins = [m for m in heads if t0 + 1e-6 < float(m["t"]) < te - 1e-6]
            S["slide"]["with_inside"] += bool(ins)
            for m in ins:
                q = mirror(m["p"]) if mir else m["p"]
                sq = side(q)
                S["slide_inside"]["start_side" if sq > 0 else "other_side" if sq < 0 else "centre"] += 1
                if float(m["t"]) >= t0 + float(s["delay"]) - 1e-6:
                    es = side(mirror(e) if mir else e)
                    S["slide_tracing"]["n"] += 1
                    S["slide_tracing"]["on_end_side"] += sq == es and sq != 0
            aft = [t for t in ts if t >= te - 1e-6]
            if aft:
                gap = aft[0] - te
                key = "cross" if cross else "stay"
                S["slide_next_" + key]["n"] += 1
                S["slide_next_" + key]["immediately"] += gap <= 0.01
                S["slide_next_" + key]["within_half"] += gap <= 0.5001
                S["slide_next_" + key]["rest_1beat"] += gap >= 1.0
                S["slide_next_" + key]["rest_2beat"] += gap >= 2.0
                L["slide_next_gap_" + key].append(min(gap, 8.0))
                if gap <= 0.5001:
                    for m in by[aft[0]]:
                        # is the next note on the side where the sliding hand ended up, or where it started
                        sm = side(m["p"])
                        S["slide_then_" + key]["n"] += 1
                        S["slide_then_" + key]["at_end_side"] += sm == se and sm != 0
                        S["slide_then_" + key]["at_start_side"] += sm == ss and sm != 0
                        if isinstance(m["p"], int):
                            S["slide_then_ring_" + key][min((m["p"] - e) % 8, (e - m["p"]) % 8)] += 1
    S["notes"]["n"] = len(heads)
    return S, L


def facts(S, L):
    f = {}
    sh = lambda c, k: c[k] / max(1e-9, sum(c.values()))
    for k in ("side_all", "side_tap", "side_hold", "side_slide", "side_touch", "side_break", "side_first", "side_after_rest",
              "side_onbeat", "side_offbeat", "side_stream_start", "side_hold_pinned", "slide_start", "slide_end"):
        f[k + " right"] = sh(S[k], "R")
    w = S["window"]
    f["4-beat windows right-heavy (>=80%)"] = w["right_heavy"] / max(1, w["n"])
    f["4-beat windows left-heavy (>=80%)"] = w["left_heavy"] / max(1, w["n"])
    f["4-beat windows all right"] = w["all_right"] / max(1, w["n"])
    f["4-beat windows all left"] = w["all_left"] / max(1, w["n"])
    h = S["hold"]
    f["holds (1+ beat) per 1000 notes"] = 1000 * h["n"] / max(1, S["notes"]["n"])
    f["hold: has notes during it"] = h["with_inside"] / max(1, h["n"])
    f["hold: notes per beat during it"] = h["inside_notes"] / max(1e-9, h["beats"])
    f["hold: starts with a partner note"] = h["with_partner"] / max(1, h["n"])
    for k in ("same_side", "centre", "other_side"):
        f["hold partner on %s" % k] = sh(S["hold_partner"], k)
    for d in (1, 2, 3, 4):
        f["hold partner %d buttons away" % d] = sh(S["hold_partner_ring"], d)
    for k in ("same_side", "centre", "other_side"):
        f["during hold: note on %s" % k] = sh(S["hold_inside"], k)
    for d in (1, 2, 3, 4):
        f["during hold: note %d buttons away" % d] = sh(S["hold_inside_ring"], d)
    f["during hold: adjacent note is on hold's side"] = sh(S["hold_inside_adjacent"], "same_side")
    for k in ("same_side", "other_side"):
        f["during hold: %s notes at 16th speed" % k] = sh(S["hold_inside_gap_" + k], "le_quarter")
        f["during hold: %s notes slower than 8th" % k] = sh(S["hold_inside_gap_" + k], "slower")
    f["during hold: touch share"] = sh(S["hold_inside_kind"], "touch")
    f["during hold: slide share"] = sh(S["hold_inside_kind"], "slide")
    hn = S["hold_next"]
    f["after hold: next note at once"] = hn["immediately"] / max(1, hn["n"])
    f["after hold: next note within an 8th"] = hn["within_half"] / max(1, hn["n"])
    f["after hold: next note on hold's side"] = sh(S["hold_next_side"], "same_side")
    for d in (0, 1, 2, 3, 4):
        f["after hold (quick): next %d buttons away" % d] = sh(S["hold_next_ring_quick"], d)
    f["touches per 1000 notes"] = 1000 * S["touch"]["n"] / max(1, S["notes"]["n"])
    for k in "ABCDE":
        f["touch sensor %s" % k] = sh(S["touch_sensor"], k)
    for k in ("le_quarter", "le_half", "le_one", "slower"):
        f["touch: time since previous note %s" % k] = sh(S["touch_gap"], k)
    tr = S["touch_reach"]
    f["touch within an 8th: far from both recent notes"] = tr["far_quick"] / max(1, tr["n_quick"])
    f["touch within an 8th: next to a recent note"] = tr["near_quick"] / max(1, tr["n_quick"])
    f["touch slower: far from both recent notes"] = tr["far_slow"] / max(1, tr["n_slow"])
    te = S["touch_entry"]
    f["first touch after other notes: within an 8th"] = te["quick"] / max(1, te["n"])
    f["first touch after other notes: far"] = te["far"] / max(1, te["n"])
    f["first touch after other notes: far and within an 8th"] = te["far_quick"] / max(1, te["n"])
    tx = S["touch_exit"]
    f["note after touch: within an 8th"] = tx["quick"] / max(1, tx["n"])
    f["note after touch: far and within an 8th"] = tx["far_quick"] / max(1, tx["n"])
    s = S["slide"]
    f["slides per 1000 notes"] = 1000 * s["n"] / max(1, S["notes"]["n"])
    f["slide ends on the other side"] = s["cross"] / max(1, s["n"])
    f["slide has notes while it runs"] = s["with_inside"] / max(1, s["n"])
    for k in ("start_side", "centre", "other_side"):
        f["during slide: note on %s" % k] = sh(S["slide_inside"], k)
    f["while tracing: note on the slide's end side"] = S["slide_tracing"]["on_end_side"] / max(1, S["slide_tracing"]["n"])
    for d in range(0, 5):
        f["slide spans %d buttons" % d] = sh(S["slide_span"], d)
    for key in ("stay", "cross"):
        x = S["slide_next_" + key]
        for k in ("immediately", "within_half", "rest_1beat", "rest_2beat"):
            f["after %s slide: next note %s" % (key, k)] = x[k] / max(1, x["n"])
        y = S["slide_then_" + key]
        f["after %s slide (quick): next on end side" % key] = y["at_end_side"] / max(1, y["n"])
        for d in range(0, 5):
            f["after %s slide (quick): next %d from end" % (key, d)] = sh(S["slide_then_ring_" + key], d)
    for k in ("touch_gap_s", "slide_wait", "slide_dur", "slide_next_gap_stay", "slide_next_gap_cross"):
        if L[k]:
            f[k + " median"] = float(np.median(L[k]))
    return f


def collect(charts):
    T, TL = defaultdict(Counter), defaultdict(list)
    per = []
    for notes in charts:
        S, L = study(notes)
        per.append(facts(S, L))
        for k, c in S.items():
            T[k].update(c)
        for k, v in L.items():
            TL[k] += v
    return facts(T, TL), per, T


def good_dx():
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    return [c["notes"] for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+")
            and lab.get(str(c["cid"]), {}).get("label") == "good"]


def load(fn):
    if fn.endswith(".pkl"):
        d = pickle.load(open(fn, "rb"))
        return d["notes"] if isinstance(d, dict) else d
    return simai.parse_chart(simai.read_maidata(fn)["inote_5"])[0]


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_hands"), "*.pkl")))
    ref, per, T = collect(good_dx())
    gen, _, G = collect([load(f) for f in files])
    print("%-56s %9s %9s   %s" % ("", "good DX", "generated", "good DX charts, 10th-90th pct"))
    for k in ref:
        v = [p[k] for p in per if k in p]
        lo, hi = (np.percentile(v, 10), np.percentile(v, 90)) if v else (0, 0)
        g = gen.get(k, float("nan"))
        print("%-56s %9.3f %9.3f   %.3f - %.3f%s" % (k, ref[k], g, lo, hi, "" if lo - 1e-9 <= g <= hi + 1e-9 else "  <--"))
    if os.environ.get("TAB"):
        for name, X in (("good DX", T), ("generated", G)):
            print("\nduring a hold on button (row, mirrored to the right side), other notes on button (column) -", name)
            for hp in range(1, 5):
                row = np.array([X["hold_inside_tab"][(hp, q)] for q in range(1, 9)], dtype=float)
                print("  hold %d: %s" % (hp, " ".join("%5.1f%%" % (100 * x / max(1, row.sum())) for x in row)))

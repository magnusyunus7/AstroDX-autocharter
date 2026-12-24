"""One table for the four things the round-3 work was about: holds, touches, left/right lead, slides.
Columns: well-liked DX charts (13-14+), then each set of generated charts given on the command line.

  python tools/round3_eval.py name=dir_or_file [name=dir_or_file ...]
"""
import glob, json, os, pickle, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, handlm, player, polish, rules
import transition_study as TS
import touch_edges as TE
sys.stdout.reconfigure(encoding="utf-8")
CACHE = os.path.join(corpus.DATA, "round3_official.pkl")


def xs(n):
    return player.pos_of(n["p"])[0]


def per_chart(notes, grade=True):
    """Numbers for one chart; counts are kept as (hits, total) so sets can be pooled."""
    f = {}
    heads = [n for n in notes if not n.get("nohead")]
    sec = lambda n: float(n["t"]) * 60.0 / n["bpm"]
    t0 = sec(heads[0])
    sided = [n for n in heads if abs(xs(n)) > 0.05]
    # --- left / right
    f["first note on the right"] = (xs(sided[0]) > 0, 1)
    lng = [n for n in sided if n["k"] in ("hold", "slide") and sec(n) - t0 <= 10]
    if lng:
        f["first hold or slide on the right"] = (xs(lng[0]) > 0, 1)
    w = [n for n in sided if sec(n) - t0 <= 10]
    r = sum(1 for n in w if xs(n) > 0)
    f["opening 10 s right-heavier"] = (r > len(w) - r, 1)
    f["opening 10 s left-heavier"] = (r < len(w) - r, 1)
    f["opening 10 s: notes on the right"] = (r, len(w))
    f["all notes on the right"] = (sum(1 for n in sided if xs(n) > 0), len(sided))
    S, L = TS.study(notes)
    for key, lab in (("side_after_rest", "first note after a 2-beat rest on the right"), ("side_stream_start", "stream starts on the right")):
        f[lab] = (S[key]["R"], S[key]["R"] + S[key]["L"])
    # --- holds
    hi = S["hold_inside_kind"]
    tot = sum(hi.values())
    f["during a hold: touch notes"] = (hi["touch"], tot)
    hs = S["hold_inside"] if "hold_inside" in S else {}
    ft = TS.facts(S, L)
    for k, lab in (("during hold: same_side notes at 16th speed", "during a hold: fast notes on the hold's own side*"),
                   ("after hold: next note at once", "after a hold: next note at once*"),
                   ("after hold (quick): next 3 buttons away", "after a hold, quick: next note 3 buttons away*"),
                   ("after hold (quick): next 4 buttons away", "after a hold, quick: next note opposite*")):
        if k in ft:
            f[lab] = (ft[k], 1.0)
    # the free hand while the other one holds (simulated hands)
    sim = player.simulate(notes)
    tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
    pinned = [[], []]
    for m in sim["moves"]:
        x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
        if x is not None and m["kind"] == "hold" and float(notes[m["i"]].get("dur", 0)) >= 0.95:      # holds of a beat or more
            pinned[m["hand"]].append((m["t"], x["end_t"], m["i"]))
    free = []
    for m in sim["moves"]:
        if m["flag"] or m["kind"] == "slide":
            continue
        if any(a + 1e-4 < m["t"] < b - 1e-4 for a, b, _ in pinned[1 - m["hand"]]):
            free.append((m["d"], m["avail"] * notes[m["i"]]["bpm"] / 60.0, m["effort"], m["i"]))
    f["while one hand holds: other hand's move is quick and far"] = (sum(1 for d, g, e, i in free if g <= 0.5001 and d > 1.2), len(free))
    f["while one hand holds: other hand's move is quick"] = (sum(1 for d, g, e, i in free if g <= 0.5001), len(free))
    if len(free) >= 5:
        f["while one hand holds: other hand's effort, 90th pct*"] = (float(np.percentile([e for d, g, e, i in free], 90)), 1.0)
    held_idx = sorted({i for d, g, e, i in free})
    # --- touches
    ed = TE.edges(notes)
    for kind, lab in (("in", "into touches within an 8th"), ("out", "out of touches within an 8th")):
        e = [x for x in ed if x[0] == kind]
        f[lab] = (sum(1 for x in e if x[1] <= 0.5001), len(e))
        q = [x for x in e if x[1] <= 0.5001]
        f[lab + ", and far away"] = (sum(1 for x in q if x[3] > 1.0), len(e))
    f["touch notes per 1000"] = (1000 * sum(1 for n in heads if n["k"] in ("touch", "thold")), len(heads))
    # --- slides
    rows = polish.after_slides(notes)
    for cls in ("home", "centre", "far", "crossed"):
        rr = [x for x in rows if x["cls"] == cls]
        f["after a slide (hand ends %s): that hand rests a beat+" % cls] = (sum(1 for x in rr if x["gap"] >= 1.0), len(rr))
    f["after a slide: that hand rests a beat+"] = (sum(1 for x in rows if x["gap"] >= 1.0), len(rows))
    rr = [x for x in rows if x["cls"] != "home"]
    f["after a slide away from home: that hand needed within an 8th"] = (sum(1 for x in rr if x["gap"] <= 0.5001), len(rr))
    x = S["slide_next_cross"]
    f["after a side-changing slide: next note at once"] = (x["immediately"], x["n"])
    f["after a side-changing slide: whole chart rests a beat+"] = (x["rest_1beat"], x["n"])
    # --- rules
    iss = rules.check(sorted(notes, key=lambda n: n.get("sec", sec(n)))) if all("sec" in n for n in notes) else []
    chords = defaultdict(list)
    for n in heads:
        if isinstance(n["p"], int):
            chords[round(float(n["t"]), 4)].append(n["p"])
    two = [set(v) for v in chords.values() if len(v) == 2]
    f["two-note chords on 2+3 or 6+7"] = (sum(1 for v in two if v in ({2, 3}, {6, 7})), len(two))
    # --- placement grader
    if grade:
        s = handlm.surprise(notes, path=handlm.GRADER)
        v = s[np.array([not n.get("nohead") for n in notes])]
        f["placement: bits per note (grader)"] = (float(v.sum()), len(v))
        f["placement: notes above the official 99% line"] = (int((v > handlm.ref("good_p99", 5.7, "grade")).sum()), len(v))
        f["placement: notes above the official 95% line"] = (int((v > handlm.ref("good_p95", 4.3, "grade")).sum()), len(v))
        if held_idx:
            f["placement: bits per note while the other hand holds"] = (float(s[held_idx].sum()), len(held_idx))
        hm = np.array([not n.get("nohead") for n in notes])
        m = np.array([sec(n) - t0 for n in notes])[hm] <= 10
        if m.sum() >= 4:
            f["placement: bits per note, opening 10 s"] = (float(v[m].sum()), int(m.sum()))
        r = handlm.surprise(notes, path=handlm.GRADER, rel=True)[hm]
        f["placement: bits behind the grader's first choice"] = (float(r.sum()), len(r))
        f["placement: notes 4+ bits behind the first choice"] = (int((r > 4).sum()), len(r))
        if m.sum() >= 4:
            f["placement: bits behind first choice, opening 10 s"] = (float(r[m].sum()), int(m.sum()))
            f["placement: notes 4+ bits behind, opening 10 s"] = (int((r[m] > 4).sum()), int(m.sum()))
    return f


COUNT = {}     # (set, row) -> number of cases behind a share


def pool(rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    out = {}
    for k in keys:
        a = sum(r[k][0] for r in rows if k in r)
        b = sum(r[k][1] for r in rows if k in r)
        per = [r[k][0] / r[k][1] for r in rows if k in r and r[k][1] >= (1 if b <= len(rows) else 5)]
        out[k] = (a / b if b else float("nan"), per)
        COUNT[(id(out), k)] = b
    return out


def load_set(path):
    files = sorted(glob.glob(os.path.join(path, "*.pkl"))) if os.path.isdir(path) else [path]
    return [TS.load(f) for f in files]


if __name__ == "__main__":
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        off = pickle.load(open(CACHE, "rb"))
    else:
        halves = json.load(open(os.path.join(corpus.DATA, "handlm_halves.json")))
        lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
        off = []
        for c in corpus.load():
            if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+") and lab.get(str(c["cid"]), {}).get("label") == "good":
                # the grader only speaks for charts it was not trained on
                off.append(per_chart(c["notes"], grade=halves.get(str(c["cid"])) != 2))
        pickle.dump(off, open(CACHE, "wb"))
    sets = [("well-liked DX", pool(off))]
    refs = {}
    for k, (v, per) in sets[0][1].items():
        single = all(p in (0, 1) for p in per)
        refs[k] = [float(v)] + ([None, None] if single or not per else [float(np.percentile(per, 10)), float(np.percentile(per, 90))])
    json.dump(refs, open(os.path.join(corpus.DATA, "flow_ref.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for a in sys.argv[1:]:
        name, path = a.split("=", 1)
        sets.append((name, pool([per_chart(n) for n in load_set(path)])))
    print("%-62s %14s %15s  %s" % ("", "well-liked DX", "(charts 10-90%)", "  ".join("%12s" % n for n, _ in sets[1:])))
    for k in sets[0][1]:
        ref, per = sets[0][1][k]
        single = all(p in (0, 1) for p in per)
        lo, hi = (np.percentile(per, 10), np.percentile(per, 90)) if per and not single else (float("nan"), float("nan"))
        pct = not ("bits" in k or "per 1000" in k or "effort" in k)
        fm = (lambda v: "%.1f%%" % (100 * v)) if pct else (lambda v: "%.2f" % v if ("bits" in k or "effort" in k) else "%.0f" % v)
        cols = []
        for _, s in sets[1:]:
            v = s[k][0] if k in s else float("nan")
            few = pct and not k.endswith("*") and COUNT.get((id(s), k), 99) < 8          # a share of a handful of cases says nothing
            flag = "" if single or few or np.isnan(lo) or lo - 1e-9 <= v <= hi + 1e-9 else "!"
            cols.append("%12s" % (("(%s)" % fm(v) if few and not np.isnan(v) else "-" if few else fm(v)) + flag))
        print("%-62s %14s %15s  %s" % (k, fm(ref), "" if single else "%s - %s" % (fm(lo), fm(hi)), "  ".join(cols)))
    print("\n* average of per-chart shares.   ! = outside the range that 80% of well-liked charts fall in (single charts vary more than sets). (x) = fewer than 8 cases.")

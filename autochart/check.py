"""Playability report for any chart: rule problems, pacing and hand movement, each
next to what official charts of the same level do.

  python -m autochart.check "out/My Song/maidata.txt" [--level 13+]
"""
import json
import os
import sys
from collections import Counter

from . import corpus, handlm, pacing, player, polish, rules, simai

ROWS = [  # key, label, format, lower-is-easier?
    ("rests_per_min", "rests per minute (gaps of 0.6 s+)", "%.1f"),
    ("quiet_share", "share of time with 2 notes/s or fewer", "%.0f%%"),
    ("longest_no_rest_s", "longest stretch without a breather (s)", "%.0f"),
    ("onsets_per_s", "notes per second, average", "%.1f"),
    ("peak_onsets_per_s", "notes per second, busiest second", "%.0f"),
    ("finer_beat_share", "beats containing 32nds or odd subdivisions", "%.1f%%"),
    ("beat_switch_rate", "beats where the subdivision changes", "%.0f%%"),
    ("effort_p90", "hand effort, 90th percentile move", "%.2f"),
    ("effort_max", "hand effort, hardest move", "%.2f"),
    ("big_jumps_per_min", "same-hand leaps of 3+ buttons in under 0.25 s, per minute", "%.1f"),
    ("cross_rate", "share of moments with crossed hands", "%.1f%%"),
    ("far_side_rate", "moves where a hand reaches the far side's middle buttons", "%.1f%%"),
    ("own_side_rate", "moves where a hand stays on its own half", "%.0f%%"),
    ("right_hand_share", "share of notes played by the right hand", "%.1f%%"),
    ("chords_same_side", "two-button chords with both notes on one side", "%.0f%%"),
    ("chords_deep_side", "two-button chords on 2+3 or 6+7", "%.1f%%"),
    ("max_speed_x", "speed-up before the hardest moves hit the hand limit", "%.2fx"),
]
# Transitions (tools/round3_eval.py): key there, label here, format. Reference = well-liked DX charts 13-14+.
FLOW = [
    ("while one hand holds: other hand's move is quick and far", "during a hold, the free hand must jump far within an 8th", "%.1f%%"),
    ("into touches within an 8th", "switches into touch notes within an 8th note", "%.0f%%"),
    ("out of touches within an 8th", "switches out of touch notes within an 8th note", "%.0f%%"),
    ("after a slide: that hand rests a beat+", "slides after which the tracing hand gets a beat or more", "%.0f%%"),
    ("after a slide away from home: that hand needed within an 8th", "slide leaves a hand out of place, needed again within an 8th", "%.1f%%"),
    ("after a side-changing slide: next note at once", "side-changing slides with a note right on their end", "%.0f%%"),
    ("opening 10 s: notes on the right", "opening 10 seconds: notes on the right half", "%.0f%%"),
    ("placement: bits per note (grader)", "how unusual the note positions are (bits per note)", "%.2f"),
    ("placement: notes above the official 99% line", "notes in places official charts almost never use", "%.1f%%"),
    ("placement: bits behind first choice, opening 10 s", "opening 10 seconds: distance from the most natural positions (bits)", "%.2f"),
]


def _lost(missing, part, e):
    """A group of rows that could not be made is named in the report; it used to vanish without a word."""
    if missing is not None:
        missing.append({"part": part, "why": "%s: %s" % (type(e).__name__, e)})


def flow_rows(notes, missing=None):
    """Rows about holds, touches, slides and the opening; empty if the reference data is not there."""
    import json
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        ref = json.load(open(corpus.find("flow_ref.json"), encoding="utf-8"))
        tools = os.path.join(here, "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import round3_eval
        f = round3_eval.per_chart(notes)
    except Exception as e:
        _lost(missing, "holds, touches, slides, opening", e)
        return []
    rows = []
    graded = os.path.exists(handlm.GRADER)              # without it every placement value reads 0
    if not graded:
        _lost(missing, "note placement", FileNotFoundError("data/handlm_g.pkl is not there (tools/train_handlm.py makes it)"))
    for key, label, fmt in FLOW:
        if key.startswith("placement") and not graded:
            continue
        if key not in f or key not in ref or not f[key][1]:
            continue
        pct = "%%" in fmt
        g = lambda v: fmt % (v * 100 if pct else v)
        v = f[key][0] / f[key][1]
        typ, lo, hi = ref[key]
        rows.append({"key": key, "label": label, "value": g(v), "typical": g(typ),
                     "range": "%s to %s" % (g(lo), g(hi)) if lo is not None else "-",
                     "inside": bool(lo is None or lo - 1e-9 <= v <= hi + 1e-9)})
    return rows


def sight_rows(notes, level=None, missing=None):
    """Blind spots and natural-hand rows (tools/blind_spots.py, tools/intuitive.py); empty without their references."""
    import json
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rows = []
    try:
        tools = os.path.join(here, "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import blind_spots
        import intuitive
        b = blind_spots.one(notes)
        g = intuitive.per_chart(notes)
        rb = json.load(open(corpus.find("blind_ref.json"), encoding="utf-8"))
        ri = json.load(open(corpus.find("intuitive_ref.json"), encoding="utf-8"))
    except Exception as e:
        _lost(missing, "blind spots and natural hand", e)
        return rows
    vals = [("notes under an arm, per 1000 notes", "notes that must be read under a pinned arm, per 1000", 1000.0 * b["covered"] / max(1, b["heads"]), rb),
            ("stacked notes of any kind, per 1000", "notes drawn on top of or right behind another, per 1000", 1000.0 * sum(b["stacks"].values()) / max(1, b["heads"]), rb),
            ("natural hand is not the comfortable one, per 100 notes", "notes where the natural hand is not the comfortable one, per 100", 100.0 * g["differ"] / g["n"], ri)]
    # close calls: where either hand could take a note, does the chart still play with the other one?
    try:
        import either_hand
        e = either_hand.per_chart(notes)
        re_ = json.load(open(corpus.find("either_ref.json"), encoding="utf-8"))
        vals += [("close calls where the other hand leads into a move no hand can make, %",
                  "close calls: the other hand leads into an impossible move, %", 100.0 * e["traps"] / max(1, e["calls"]), re_),
                 ("close calls where the other hand makes the next moves hard (effort over 0.8), %",
                  "close calls: the other hand makes the next moves hard, %", 100.0 * e["strain80"] / max(1, e["calls"]), re_)]
    except Exception as e:
        _lost(missing, "close calls between the hands", e)
    # the opening: is it the right hand's? (tools/openings.py)
    try:
        import openings
        o = openings.per_chart(notes)
        ro = json.load(open(corpus.find("openings_ref.json"), encoding="utf-8"))
        for k, label in (("right_hand", "opening 10 s: notes played by the right hand, %"),
                         ("left_run", "opening 10 s: longest run by the left hand alone, % of it")):
            vals.append((k, label, o[k], {k: (ro[k]["median"], ro[k]["p10"], ro[k]["p90"])}))
    except Exception as e:
        _lost(missing, "whose hand the opening is", e)
    # while one hand holds: does the other hand have to play beyond it? (tools/hold_cross.py)
    try:
        import hold_cross
        h = hold_cross.per_chart(notes)
        rh = json.load(open(corpus.find("hold_cross_ref.json"), encoding="utf-8"))
        if h["n"] >= 10:
            vals.append(("hold_cross", "during a hold: notes the free hand plays beyond the holding hand, %", 100.0 * h["crossed"] / h["n"],
                         {"hold_cross": (100.0 * rh["p50"], 100.0 * rh["p10"], 100.0 * rh["p90"])}))
    except Exception as e:
        _lost(missing, "notes beyond a holding hand", e)
    # slides: how many travel a beat or more, and how many notes start while one travels (tools/slide_time_ref.py)
    try:
        import slide_time_ref
        st = slide_time_ref.per_chart(notes)
        rs = json.load(open(corpus.find("slide_time_ref.json"), encoding="utf-8"))
        if st["long"] is not None:
            vals.append(("long", "slides that travel a beat or more, % of slides", 100.0 * st["long"],
                         {"long": tuple(100.0 * rs["long"][k] for k in ("p50", "p10", "p90"))}))
        if st["during"] is not None:
            vals.append(("during", "notes that start while a slide is travelling, %", 100.0 * st["during"],
                         {"during": tuple(100.0 * rs["during"][k] for k in ("p50", "p10", "p90"))}))
        if "centre" in rs:
            vals.append(("centre", "touch holds on the centre line, per 1000 notes", st["centre"],
                         {"centre": tuple(rs["centre"][k] for k in ("p50", "p10", "p90"))}))
    except Exception as e:
        _lost(missing, "slide lengths", e)
    # what a player reported after playing a generated chart (autochart/feel.py, tools/feel.py)
    try:
        from . import feel
        lv = feel.ref().get("levels", {}).get(level if level in feel.ref().get("levels", {}) else "13")
        if lv:
            sim = player.simulate(notes)
            pr = feel.presses(notes, sim)
            on = feel.onsets(notes)
            s2, rp, ch = feel.stats_212(notes), feel.stats_repeats(notes), feel.chain_details(notes)
            rng = lambda k, x=1.0: {k: (x * lv[k]["p50"], 0.0, x * lv[k]["p90"])}        # less of any of these is no fault
            vals.append(("share_212", "chord-single-chord-single runs, % of onsets", 100.0 * s2["share"], rng("share_212", 100.0)))
            vals.append(("longest_212", "longest chord-single-chord-single run, onsets", s2["longest"], rng("longest_212")))
            vals.append(("repeat4", "one button four or more times running, % of onsets", 100.0 * rp["share4"], rng("repeat4", 100.0)))
            rw = rn = 0
            for r in feel.runs_212(notes):
                rw += sum(p["wrong"] for p in pr if r["t0"] - 1e-3 <= p["t"] <= r["t1"] + 1e-3)
                rn += r["n"]
            if rn >= 12:
                vals.append(("run_wrong", "in chord-single runs: presses on the other hand's half, per 100 onsets", 100.0 * rw / rn, rng("run_wrong", 100.0)))
            if ch:
                vals.append(("chain_fastest", "slide chains: fastest trace, screen radii per second", max(c["speed_max"] for c in ch), rng("chain_fastest")))
            tw = feel.tilt_windows(notes, sim)
            if len(tw):
                vals.append(("tilt_over", "5-second stretches that tilt more than nine official ones in ten, %", 100.0 * feel.tilt_over(tw, level), rng("tilt_over", 100.0)))
    except Exception as e:
        _lost(missing, "tilt, repeats, slide chains", e)
    for key, label, v, ref in vals:
        if key in ref:
            typ, lo, hi = ref[key]
            rows.append({"key": key, "label": label, "value": "%.1f" % v, "typical": "%.1f" % typ, "range": "%.1f to %.1f" % (lo, hi),
                         "inside": bool(lo - 1e-9 <= v <= hi + 1e-9)})
    return rows


RULE_TEXT = {"three_hands": "needs a third hand", "three_hands_touch": "more than two things at once including touch notes",
             "stack": "stacked on one button", "deep_pair": "chord on 2+3 or 6+7 (far hand must reach across)", "tail": "tap where a slide star is arriving", "tail_soft": "tap close to a slide path",
             "outer": "tap on a star's button right after the star", "hold_end": "hold on a slide's end button",
             "touch_path": "touch note on a slow slide's path", "shape": "slide shape the game rejects",
             "fast_slide": "slide faster than official charts use", "wait": "slide without the usual one-beat wait"}


def report(notes, level):
    m = pacing.metrics(notes) or {}
    m.update(player.metrics(notes))
    iss = rules.check(notes)
    rows = []
    for key, label, fmt in ROWS:
        pct = "%%" in fmt
        f = lambda v: fmt % (v * 100 if pct else v)
        r = [polish.ref(level, key, q) for q in (0, 2, 4)]
        v = m.get(key)
        rows.append({"key": key, "label": label, "value": f(v), "typical": f(r[1]) if r[1] is not None else "-",
                     "range": "%s to %s" % (f(r[0]), f(r[2])) if r[0] is not None else "-",
                     "inside": bool(r[0] is None or r[0] - 1e-9 <= v <= r[2] + 1e-9)})
    missing = []
    rows += flow_rows(notes, missing)
    rows += sight_rows(notes, level, missing)
    c = Counter(x["rule"] for x in iss)
    # every range holds 80% of official charts, so official charts are outside a few rows themselves: how many?
    op = corpus.find("check_outside_ref.json")
    oref = json.load(open(op)) if os.path.exists(op) else None
    if oref and any(x["part"] == "note placement" for x in missing):       # compare with official charts on the same rows
        less = sum(oref["rows"][label][0] / oref["rows"][label][1] for key, label, _ in FLOW if key.startswith("placement") and label in oref["rows"])
        oref = dict(oref, **{k: max(0.0, oref[k] - less) for k in ("median", "p10", "p90")})
    return {"level": level, "rows": rows, "missing": missing, "outside": sum(1 for x in rows if not x["inside"]),
            "outside_ref": ({"median": oref["median"], "p10": oref["p10"], "p90": oref["p90"], "charts": oref["charts"]} if oref else None),
            "rules": [{"rule": k, "text": RULE_TEXT[k], "count": v, "serious": rules.SEV[k] >= 1} for k, v in c.most_common()],
            "serious": sum(v for k, v in c.items() if rules.SEV[k] >= 1),
            "issues": [{"t": round(x["t"], 2), "rule": x["rule"]} for x in iss if x["sev"] >= 1][:200]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    path = sys.argv[1]
    md = simai.read_maidata(path)
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    notes, _ = simai.parse_chart(md["inote_%d" % k])
    level = sys.argv[sys.argv.index("--level") + 1] if "--level" in sys.argv else md.get("lv_%d" % k, "13+")
    r = report(notes, level)
    print("%s  [%s]  %d notes\n" % (md.get("title", path), level, len(notes)))
    print("%-68s %8s   %8s   %s" % ("", "chart", "typical", "official range"))
    for x in r["rows"]:
        print("%-68s %8s   %8s   %s%s" % (x["label"], x["value"], x["typical"], x["range"], "" if x["inside"] else "   <-- outside"))
    o = r.get("outside_ref")
    print("\nOutside the official range on %d of %d rows%s" % (r["outside"], len(r["rows"]),
          " (official charts themselves: typically %.0f, between %.0f and %.0f)" % (o["median"], o["p10"], o["p90"]) if o else ""))
    print("Rule problems: %d serious" % r["serious"])
    for x in r["rules"]:
        print("  %3d  %s%s" % (x["count"], x["text"], "" if x["serious"] else "  (minor)"))


if __name__ == "__main__":
    main()

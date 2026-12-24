"""Tilt, 2-1-2-1 runs and slide chains: official charts against generated ones (autochart/feel.py).

These are the three things a player named after playing a generated chart, none of which a per-move check
sees.  The reference is every official DX chart of level 13 to 14+, by level.

  python tools/feel.py [name=dir_or_file ...]        table against official charts of level 13 and 13+
  REDO=1 python tools/feel.py                        rebuild data/feel_official.pkl and data/feel_ref.json
  python tools/feel.py show FILE                     list one chart's runs, chains and worst windows
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, feel, player
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
CACHE = os.path.join(corpus.DATA, "feel_official.pkl")
REF = os.path.join(corpus.DATA, "feel_ref.json")
LOADS = [0, 8, 12, 16, 20, 24, 28, 34, 999]


def per_chart(notes):
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    sim = player.simulate(notes)
    tw = feel.tilt_windows(notes, sim)
    ch = feel.chain_details(notes)
    pr = feel.presses(notes, sim)
    rw = rn = rc = rs = 0
    on = feel.onsets(notes)
    for r in feel.runs_212(notes):
        w = [p for p in pr if r["t0"] - 1e-3 <= p["t"] <= r["t1"] + 1e-3]
        rw += sum(p["wrong"] for p in w); rn += r["n"]; rs += 0.5 * sum(p["same_side"] for p in w)
        rc += sum(1 for _, g in on[r["a"]:r["a"] + r["n"]] if len(g) >= 2)
    return {"run_wrong": rw / rn if rn >= 12 else None, "run_same": rs / rc if rn >= 12 and rc else None,
            "rep": feel.stats_repeats(notes), "s212": feel.stats_212(notes), "chains": [{k: c[k] for k in c if k != "idx"} for c in ch],
            "tilt": tw[:, 1:].astype(np.float32), "over": feel.tilt_over(tw), "notes": len(notes),
            "minutes": max(1.0, notes[-1]["sec"] - notes[0]["sec"]) / 60.0}


def official():
    if os.path.exists(CACHE) and not os.environ.get("REDO"):
        return pickle.load(open(CACHE, "rb"))
    from joblib import Parallel, delayed
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+")]
    # the tilt caps come first: per_chart needs them to count windows over the cap
    tws = Parallel(n_jobs=int(os.environ.get("JOBS", 5)))(delayed(_tilt)(c["notes"]) for c in cs)
    ref = {"loads": LOADS, "tilt": {}, "levels": {}}
    for name, lv in (("13", ("13",)), ("13+", ("13+",)), ("14", ("14", "14+"))):
        W = np.concatenate([t for t, c in zip(tws, cs) if c["level"] in lv and len(t)])
        cell = lambda col, q: [float(np.percentile(W[(W[:, 1] >= a) & (W[:, 1] < b)][:, col], q)) if ((W[:, 1] >= a) & (W[:, 1] < b)).sum() > 30 else None
                               for a, b in zip(LOADS[:-1], LOADS[1:])]
        ref["tilt"][name] = {"%s_p%d" % (nm, q): cell(col, q) for nm, col in (("wrong", 2), ("same", 3)) for q in (50, 75, 90)}
    for k in ("14+", "15"):
        ref["tilt"][k] = ref["tilt"]["14"]
    json.dump(ref, open(REF, "w"), indent=1)
    feel._ref.clear()
    rows = Parallel(n_jobs=int(os.environ.get("JOBS", 5)))(delayed(per_chart)(c["notes"]) for c in cs)
    out = [dict(r, cid=c["cid"], title=c["title"], level=c["level"], good=lab.get(str(c["cid"]), {}).get("label") == "good") for r, c in zip(rows, cs)]
    pickle.dump(out, open(CACHE, "wb"))
    pc = lambda v, q: float(np.percentile(v, q)) if len(v) else 0.0
    for name, lv in (("13", ("13",)), ("13+", ("13+",)), ("14", ("14", "14+"))):
        rs = [r for r in out if r["level"] in lv]
        um = [c for r in rs for c in r["chains"] if c["umiyuri"]]
        allc = [c for r in rs for c in r["chains"]]
        ref["levels"][name] = {
            "share_212": {q: pc([r["s212"]["share"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "plain_212": {q: pc([r["s212"]["plain_share"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "longest_212": {q: pc([r["s212"]["longest"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "longest_plain_212": {q: pc([r["s212"]["longest_plain"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "chain_speed": {q: pc([c["speed"] for c in um], int(q[1:])) for q in ("p10", "p25", "p50", "p75", "p90")},
            "chain_speed_all": {q: pc([c["speed"] for c in allc], int(q[1:])) for q in ("p10", "p25", "p50", "p75", "p90")},
            "repeat4": {q: pc([r["rep"]["share4"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "repeat_longest": {q: pc([r["rep"]["longest"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "tilt_over": {q: pc([r["over"] for r in rs], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "run_wrong": {q: pc([r["run_wrong"] for r in rs if r["run_wrong"] is not None], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "run_same": {q: pc([r["run_same"] for r in rs if r["run_same"] is not None], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "chain_fastest": {q: pc([max(c["speed_max"] for c in r["chains"]) for r in rs if r["chains"]], int(q[1:])) for q in ("p10", "p50", "p75", "p90")},
            "charts": len(rs)}
    for k in ("14+", "15"):
        ref["levels"][k] = ref["levels"]["14"]
    json.dump(ref, open(REF, "w"), indent=1)
    feel._ref.clear()
    return out


def _tilt(notes):
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    return feel.tilt_windows(notes)


def load(path):
    if os.path.isdir(path):
        out = []
        for f in sorted(glob.glob(os.path.join(path, "*.pkl"))):
            d = pickle.load(open(f, "rb"))
            out.append(d["notes"] if isinstance(d, dict) else d)
        return out
    if path.endswith(".pkl"):
        d = pickle.load(open(path, "rb"))
        return [d["notes"] if isinstance(d, dict) else d]
    from autochart import simai
    md = simai.read_maidata(path)
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    return [simai.parse_chart(md["inote_%d" % k])[0]]


def show(path):
    notes = sorted(load(path)[0], key=lambda n: (n["sec"], str(n["p"])))
    sim = player.simulate(notes)
    pr = feel.presses(notes, sim)
    print({k: round(v, 3) for k, v in feel.stats_212(notes).items()})
    for r in feel.runs_212(notes):
        w = [p for p in pr if r["t0"] - 1e-3 <= p["t"] <= r["t1"] + 1e-3]
        print("   2-1-2-1 run %6.1f-%6.1f s  %2d onsets  every %.3f s  plain %3.0f%%  presses on the other hand's half %2d  same-side chords %2d" % (
            r["t0"], r["t1"], r["n"], r["gap"], 100 * r["plain"], sum(p["wrong"] for p in w), sum(p["same_side"] for p in w) // 2))
    for c in feel.chain_details(notes):
        print("   slide chain %6.1f-%6.1f s  %2d slides  %.1f onsets/s  travel %.2f s  traces at %.1f radii/s (fastest %.1f)%s" % (
            c["t0"], c["t1"], c["n"], c["rate"], c["travel"], c["speed"], c["speed_max"], "  umiyuri kind" if c["umiyuri"] else ""))
    tw = feel.tilt_windows(notes, sim)
    cap = feel.tilt_caps(tw[:, 1])
    bad = [(r[2] - cw, r) for r, cw in zip(tw, cap[0])]
    for ex, r in sorted(bad, key=lambda x: -x[0])[:6]:
        print("   5 s from %6.1f: %2d onsets, %2d presses on the other hand's half (official 90%% line %d), %d same-side chords" % (r[0], r[1], r[2], r[2] - ex, r[3]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "show":
        show(sys.argv[2])
        sys.exit()
    off = official()
    sets = [("official 13", [r for r in off if r["level"] == "13"]), ("official 13+", [r for r in off if r["level"] == "13+"]),
            ("official 14/14+", [r for r in off if r["level"] in ("14", "14+")])]
    for a in sys.argv[1:]:
        name, path = a.split("=", 1) if "=" in a else (os.path.basename(a), a)
        sets.append((name, [per_chart(n) for n in load(path)]))
    def col(r, f):
        v = [f(x) for x in r]
        v = [x for x in v if x is not None]
        if not v:
            return "-"
        f = "%5.2f (%4.2f-%5.2f)" if np.median(v) < 1 and max(v) <= 1.5 else "%5.1f (%4.1f-%5.1f)"
        return f % (np.median(v), np.percentile(v, 10), np.percentile(v, 90)) if len(v) > 3 else " ".join(("%.2f" if x < 1.5 else "%.1f") % x for x in v)
    um = lambda x: [c for c in x["chains"] if c["umiyuri"]]
    ROWS = [("onsets in 2-1-2-1 runs, %", lambda x: 100 * x["s212"]["share"]),
            ("onsets in plain-tap 2-1-2-1 runs, %", lambda x: 100 * x["s212"]["plain_share"]),
            ("longest 2-1-2-1 run, onsets", lambda x: x["s212"]["longest"]),
            ("longest plain-tap 2-1-2-1 run, onsets", lambda x: x["s212"]["longest_plain"]),
            ("onsets in same-button runs of 4 or more, %", lambda x: 100 * x["rep"]["share4"]),
            ("longest same-button run, onsets", lambda x: x["rep"]["longest"]),
            ("slide chains of the umiyuri kind per minute", lambda x: len(um(x)) / x["minutes"]),
            ("  their traces, radii per second (chart median)", lambda x: float(np.median([c["speed"] for c in um(x)])) if um(x) else None),
            ("  fastest such chain, radii per second", lambda x: max(c["speed"] for c in um(x)) if um(x) else None),
            ("all slide chains: fastest trace, radii per second", lambda x: max(c["speed_max"] for c in x["chains"]) if x["chains"] else None),
            ("in 2-1-2-1 runs: presses on the other hand's half per onset", lambda x: x["run_wrong"]),
            ("in 2-1-2-1 runs: chords with both hands on one half, %", lambda x: None if x["run_same"] is None else 100 * x["run_same"]),
            ("5 s windows over the official 90% line for tilt, %", lambda x: 100 * x["over"]),
            ("worst 5 s: presses on the other hand's half", lambda x: float(x["tilt"][:, 1].max()) if len(x["tilt"]) else 0.0),
            ("worst 5 s: chords with both hands on one half", lambda x: float(x["tilt"][:, 2].max()) if len(x["tilt"]) else 0.0)]
    print("%-52s" % "median (10th-90th percentile of charts)" + "".join("%22s" % n[:20] for n, _ in sets))
    for label, f in ROWS:
        print("%-52s" % label + "".join("%22s" % col(r, f) for _, r in sets))
    print("%-52s" % "charts" + "".join("%22d" % len(r) for _, r in sets))

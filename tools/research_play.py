"""Research: how official charts pace notes, move the hands and respect the rules,
and how generated charts compare.

  python tools/research_play.py official          -> data/play_stats.json (per-level ranges)
  python tools/research_play.py gen N [seed]      -> generate N held-out songs at their official level, cache notes
  python tools/research_play.py compare [files]   -> generated vs official, per metric
"""
import glob, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, pacing, player, rules, simai
sys.stdout.reconfigure(encoding="utf-8")
STATS = os.path.join(corpus.DATA, "play_stats.json")
GEN = os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_eval"))


def measure(notes):
    m = pacing.metrics(notes)
    if m is None:
        return None
    m.update(player.metrics(notes))
    s = rules.summary(notes)
    k = 1000.0 / max(1, len(notes))
    m.update({"rule_never_per_1000": s["never"] * k, "rule_unfair_per_1000": s["unfair"] * k,
              "rule_three_hands": s["three_hands"] * k, "rule_stack": s["stack"] * k, "rule_tail": s["tail"] * k,
              "rule_outer": s["outer"] * k, "rule_hold_end": s["hold_end"] * k, "rule_fast_slide": s["fast_slide"] * k,
              "rule_touch_path": s["touch_path"] * k})
    return m


def official():
    rows = {}
    t = time.time()
    for c in corpus.load():
        if int(c["version"][:2]) < 14:          # DX charts only
            continue
        m = measure(c["notes"])
        if m:
            m["bpm"] = c["notes"][0]["bpm"]
            rows.setdefault(c["level"], []).append(m)
    out = {}
    for lv, rs in rows.items():
        out[lv] = {"n": len(rs)}
        for k in rs[0]:
            v = np.array([r[k] for r in rs])
            out[lv][k] = [float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)]
    json.dump(out, open(STATS, "w"), indent=1)
    print("measured %d charts in %.0f s" % (sum(len(r) for r in rows.values()), time.time() - t))
    show(out)


def show(out, keys=None):
    lv = [l for l in ("13", "13+", "14", "14+") if l in out]
    keys = keys or [k for k in out[lv[0]] if k != "n"]
    print("%-22s" % "official p5/p50/p95" + "".join("%-22s" % l for l in lv))
    for k in keys:
        print("%-22s" % k + "".join("%-22s" % ("%.3g / %.3g / %.3g" % (out[l][k][0], out[l][k][2], out[l][k][4])) for l in lv))


def gen(n, seed=0):
    from autochart import generate, placement
    os.makedirs(GEN, exist_ok=True)
    meta = json.load(open(os.path.join(corpus.DATA, "audio", "index.json"), encoding="utf-8"))
    test = pickle.load(open(placement.MODEL, "rb"))["test_files"][:n]
    charts = {c["cid"]: c for c in corpus.load()}
    g = generate.Generator()
    only = set(os.environ.get("ONLY", "").split(",")) - {""}       # ONLY=1223,225 regenerates just those songs
    for f in test:
        cid = f[:-4]; m = meta[cid]; c = charts[int(cid)]
        if only and cid not in only:
            continue
        t = time.time()
        notes, info = g.generate(os.path.join(corpus.DATA, "audio", m["file"]), level=c["level"], bpm=m["bpm"],
                                 offset=m["first"], heldout=True, seed=seed)
        pickle.dump({"notes": notes, "level": c["level"], "title": m["title"], "cid": int(cid), "info": {k: v for k, v in info.items() if k != "sources"}},
                    open(os.path.join(GEN, "%s.pkl" % cid), "wb"))
        print("%-30s %-3s %4d notes  est %.2f  %.0fs%s" % (m["title"][:30], c["level"], len(notes), info["est_level"] or 0, time.time() - t,
                                                        "  (no 16th-note material: %.3f)" % info["sixteenths"] if info.get("slow_material") else ""), flush=True)


def compare(files):
    ref = json.load(open(STATS))
    charts = {c["cid"]: c for c in corpus.load()}
    rows = []
    for f in files:
        if f.endswith(".pkl"):
            d = pickle.load(open(f, "rb"))
            notes, lv, title, cid = d["notes"], d["level"], d["title"], d["cid"]
        else:
            md = simai.read_maidata(f)
            notes, _ = simai.parse_chart(md["inote_5"])
            lv, title, cid = md.get("lv_5", "13+"), md.get("title", f), None
        m = measure(notes)
        m["_lv"], m["_title"] = lv, title
        m["_own"] = measure(charts[cid]["notes"]) if cid in charts else None
        rows.append(m)
    keys = [k for k in rows[0] if not k.startswith("_")]
    print("%d generated charts.  'in range' = inside the official 5th-95th percentile for the same level;" % len(rows))
    print("'pct' = where the generated value sits among official charts of that level (50 = typical)\n")
    print("%-22s %10s %10s %9s %9s %9s" % ("metric", "generated", "official", "in range", "too low", "too high"))
    for k in keys:
        g = np.array([r[k] for r in rows])
        o = np.array([ref[r["_lv"]][k][2] for r in rows])
        lo = np.array([ref[r["_lv"]][k][0] for r in rows]); hi = np.array([ref[r["_lv"]][k][4] for r in rows])
        print("%-22s %10.3g %10.3g %8.0f%% %8.0f%% %8.0f%%" % (k, np.median(g), np.median(o), 100 * ((g >= lo) & (g <= hi)).mean(),
                                                           100 * (g < lo).mean(), 100 * (g > hi).mean()))
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "official":
        official()
    elif cmd == "gen":
        gen(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif cmd == "show":
        show(json.load(open(STATS)), sys.argv[2:] or None)
    else:
        compare(sys.argv[2:] or sorted(glob.glob(os.path.join(GEN, "*.pkl"))))

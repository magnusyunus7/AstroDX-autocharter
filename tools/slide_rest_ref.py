"""How soon the tracing hand is needed again after a slide, chart by chart: official DX charts of each level.

Share of a chart's traced slides after which that hand is needed within an 8th note, for slides in chains
(feel.slide_chains) and for the others.  Writes data/slide_rest_ref.json.

  python tools/slide_rest_ref.py ["label=chart-or-folder" ...]
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, feel, player, polish, simai
REF = os.path.join(corpus.DATA, "slide_rest_ref.json")


def rests(notes):
    """(slides, needed within an 8th, the same for slides in chains, the same for slides outside them)."""
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    sim = player.simulate(notes)
    chain = {i for c in feel.chain_details(notes) for i in c["idx"]}
    r = [(x["slide"] in chain, x["gap"] <= 0.5001) for x in polish.after_slides(notes, sim)]
    f = lambda w: (len(w), sum(q for _, q in w))
    return f(r), f([x for x in r if x[0]]), f([x for x in r if not x[0]])


def load(p):
    if os.path.isdir(p):
        return [(lambda d: d["notes"] if isinstance(d, dict) else d)(pickle.load(open(q, "rb"))) for q in sorted(glob.glob(p + "/*.pkl"))]
    if p.endswith(".pkl"):
        d = pickle.load(open(p, "rb"))
        return [d["notes"] if isinstance(d, dict) else d]
    md = simai.read_maidata(p)
    return [simai.parse_chart(md[k])[0] for k in md if k.startswith("inote_") and md[k].strip()]


def line(rows):
    out = {}
    for k, name in enumerate(("all", "chain", "alone")):
        n, q = sum(r[k][0] for r in rows), sum(r[k][1] for r in rows)
        per = [100.0 * r[k][1] / r[k][0] for r in rows if r[k][0] >= 8]
        out[name] = {"pooled": 100.0 * q / max(1, n), **({"p%d" % v: float(np.percentile(per, v)) for v in (25, 50, 75, 90)} if per else {}), "slides": n, "quick": q}
    return out


if __name__ == "__main__":
    from joblib import Parallel, delayed
    f = lambda d: "  ".join("%s %4.1f%% (chart p50 %s p75 %s p90 %s; %d of %d)" % (k, v["pooled"], *("%.1f" % v[q] if q in v else "-" for q in ("p50", "p75", "p90")), v["quick"], v["slides"]) for k, v in d.items())
    if not os.path.exists(REF) or os.environ.get("REDO"):
        cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in ("13", "13+", "14", "14+")]
        rows = Parallel(n_jobs=int(os.environ.get("JOBS", 5)))(delayed(rests)(c["notes"]) for c in cs)
        ref = {k: line([r for r, c in zip(rows, cs) if c["level"] in lv]) for k, lv in (("13", ("13",)), ("13+", ("13+",)), ("14", ("14", "14+")))}
        json.dump(ref, open(REF, "w"), indent=1)
    for k, v in json.load(open(REF)).items():
        print("%-14s %s" % ("official " + k, f(v)))
    for a in sys.argv[1:]:
        name, p = a.split("=", 1)
        print("%-14s %s" % (name[:14], f(line([rests(n) for n in load(p)]))))

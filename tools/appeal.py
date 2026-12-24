"""How much players like a CHART, with the song's own popularity taken out.

b50 counts mix two things: people play a chart because they like the song, and because they like the chart.
The easier charts of the same song tell how popular the song is, so
    appeal = log(players of this chart) - what the song's Expert/Advanced plays, the constant, the version
             and how easy the score is (fit - ds) would predict.
    python tools/appeal.py        -> data/appeal.json {cid: {...}}
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from autochart import corpus


def table():
    lab = json.load(open("data/labels.json", encoding="utf-8"))
    st = json.load(open("data/stats/df_chart_stats.json", encoding="utf-8"))["charts"]
    md = {m["id"]: m for m in json.load(open("data/stats/df_music_data.json", encoding="utf-8"))}
    rows = []
    for c in corpus.load():
        l = lab.get(str(c["cid"]))
        if not l or not l.get("df_id") or l["df_id"] not in st: continue
        ch = st[l["df_id"]]; m = md.get(l["df_id"])
        i = min(range(len(ch)), key=lambda j: abs((ch[j].get("cnt") or 0) - l["cnt"]))
        if i < 3 or not ch[2].get("cnt") or not ch[1].get("cnt"): continue
        d = np.array(ch[i]["dist"], float); fc = np.array(ch[i]["fc_dist"], float)
        rows.append(dict(cid=c["cid"], title=c["title"], lev=c["level"], ver=int(c["version"][:2]), ds=l["ds"], fit=l["fit"] or l["ds"], cnt=l["cnt"],
                         ex=ch[2]["cnt"], ad=ch[1]["cnt"], ex_ds=m["ds"][2] if m else 10, re=int(i == 4), b50=l["b50"],
                         sss=d[-2:].sum() / d.sum(), low=d[:8].sum() / d.sum(), fcr=fc[1:].sum() / fc.sum(), genre=m["basic_info"]["genre"] if m else ""))
    return rows


def main():
    R = table(); G = sorted({r["genre"] for r in R})
    X = np.array([[np.log(r["ex"]), np.log(r["ad"]), r["ex_ds"], r["ds"], r["fit"] - r["ds"], r["ver"], r["re"], G.index(r["genre"])] for r in R])
    y = np.log([r["cnt"] for r in R])
    p = np.mean([cross_val_predict(GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.7, random_state=s), X, y,
                                   cv=KFold(10, shuffle=True, random_state=s)) for s in range(4)], 0)
    a = y - p
    print("charts", len(R), "explained by song, level and ease: %.2f" % (1 - a.var() / y.var()), "spread of what is left %.2f" % a.std())
    out = {}
    for lev in ("13", "13+", "14", "14+", "15"):
        ix = [i for i, r in enumerate(R) if r["lev"] == lev]
        rk = np.argsort(np.argsort(a[ix])) / max(1, len(ix) - 1)
        for j, i in enumerate(ix): out[str(R[i]["cid"])] = dict(R[i], appeal=round(float(a[i]), 3), rank=round(float(rk[j]), 3))
    json.dump(out, open("data/appeal.json", "w", encoding="utf-8"), ensure_ascii=False)
    for lev in ("13", "13+", "14"):
        o = sorted((v for v in out.values() if v["lev"] == lev and v["ver"] >= 14), key=lambda v: -v["appeal"])
        print(lev, "top:", "; ".join("%s %.1f" % (v["title"][:18], v["ds"]) for v in o[:22])); print("   bottom:", "; ".join("%s %.1f" % (v["title"][:18], v["ds"]) for v in o[-15:]))
    v = list(out.values()); print("appeal vs b50 rank corr", np.corrcoef([x["rank"] for x in v], [x["b50"] for x in v])[0, 1])


if __name__ == "__main__":
    main()

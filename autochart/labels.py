"""Good / bad chart labels from how many players hold the chart in their best 50.

Nobody publishes b50 membership directly, so it is estimated from diving-fish's
public per-chart statistics (about 1.4k songs, tens of thousands of players each):

  holders = players with a record  x  share of them at SSS or SSS+

A chart only enters a b50 with a high rank on it, so `holders` is the number of
players for whom the chart is rating-worthy.  It is ranked *within the same
displayed level* (13, 13+, 14, 14+, 15) and blended with how much easier the
chart plays than its constant (constant - fitted difficulty).

    python -m autochart.labels   -> data/labels.json  (+ prints a summary)
"""
import json
import os
import sys

import numpy as np

from . import corpus

STATS = os.path.join(corpus.DATA, "stats")
OUT = os.path.join(corpus.DATA, "labels.json")


def match(charts):
    if not os.path.exists(os.path.join(STATS, "df_chart_stats.json")):
        print("no player statistics in data/stats: every chart counts the same")
        return {}
    md = json.load(open(os.path.join(STATS, "df_music_data.json"), encoding="utf-8"))
    st = json.load(open(os.path.join(STATS, "df_chart_stats.json"), encoding="utf-8"))["charts"]
    by = {}
    for s in md:
        by.setdefault(corpus.norm_title(s["title"]), []).append(s)
    rows = {}
    for c in charts:
        i = c["diff"] - 2
        cc = c["counts"]
        best, best_err = None, 1e9
        for s in by.get(corpus.norm_title(c["title"]), []):
            if i >= len(s["charts"]):
                continue
            n = s["charts"][i]["notes"]
            mine = ([cc["tap"], cc["hold"], cc["slide"], cc["touch"], cc["break"]] if len(n) == 5
                    else [cc["tap"], cc["hold"], cc["slide"], cc["break"]])
            err = abs(sum(mine) - sum(n)) + 0.1 * sum(abs(a - b) for a, b in zip(mine, n))
            if len(n) == 4 and cc["touch"]:
                err += 100
            if err < best_err:
                best, best_err = s, err
        if best is None or best_err > 25:
            continue
        cs = st.get(best["id"], [])
        if i >= len(cs) or not cs[i] or not cs[i].get("cnt"):
            continue
        d = cs[i]["dist"]
        tot = float(sum(d)) or 1.0
        rows[c["cid"]] = {
            "df_id": best["id"], "ds": best["ds"][i], "cnt": cs[i]["cnt"], "fit": cs[i]["fit_diff"],
            "avg": cs[i]["avg"], "sss_rate": (d[12] + d[13]) / tot, "sssp_rate": d[13] / tot,
            "charter_df": best["charts"][i].get("charter", ""),
        }
    return rows


def build():
    charts = corpus.load()
    rows = match(charts)
    out = {}
    for lv in corpus.LEVELS:
        ids = [c["cid"] for c in charts if c["level"] == lv and c["cid"] in rows]
        if not ids:
            continue
        holders = np.array([rows[i]["cnt"] * rows[i]["sss_rate"] for i in ids])
        ease = np.array([rows[i]["ds"] - rows[i]["fit"] for i in ids])

        def pct(x):
            r = np.argsort(np.argsort(x)).astype(float)
            return r / max(1, len(x) - 1)
        score = 0.7 * pct(holders) + 0.3 * pct(ease)
        score = pct(score)
        for i, h, e, s in zip(ids, holders, ease, score):
            r = rows[i]
            r.update(holders=float(h), ease=float(e), b50=float(s),
                     label="good" if s >= 0.65 else ("bad" if s < 0.35 else "mid"))
            out[i] = r
    for c in charts:  # not in the statistics (too new / removed): unknown
        if c["cid"] not in out:
            out[c["cid"]] = {"label": "unknown", "b50": 0.5}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    return charts, out


def load():
    return {int(k): v for k, v in json.load(open(OUT, encoding="utf-8")).items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    charts, lab = build()
    from collections import Counter
    print(sorted(Counter((c["level"], lab[c["cid"]]["label"]) for c in charts).items()))
    for lv in corpus.LEVELS:
        cs = sorted((c for c in charts if c["level"] == lv and lab[c["cid"]]["label"] != "unknown"),
                    key=lambda c: -lab[c["cid"]]["b50"])
        if not cs:
            continue

        def fmt(c):
            r = lab[c["cid"]]
            return "%s[%s %.1f] %dk holders, ease %+.2f" % (c["title"], "RE" if c["diff"] == 6 else "MA" if c["diff"] == 5 else "EX",
                                                         r["ds"], r["holders"] / 1000, r["ease"])
        print("\n== level", lv, "(%d charts with stats)" % len(cs))
        print(" most-b50'd :", " | ".join(fmt(c) for c in cs[:12]))
        print(" least-b50'd:", " | ".join(fmt(c) for c in cs[-8:]))
    probe = ["エゴロック", "omakeno stroke", "altale", "きゅうくらりん", "last samurai", "ウミユリ海底譚",
             "internet overdose", "スカーレット警察のゲットーパトロール24時"]
    print("\nexamples:")
    for c in charts:
        if any(corpus.norm_title(p) == corpus.norm_title(c["title"]) for p in probe) and c["diff"] == 5:
            r = lab[c["cid"]]
            print("  %s (%s): b50 percentile %.2f -> %s" % (c["title"], c["level"], r["b50"], r["label"]))


if __name__ == "__main__":
    main()

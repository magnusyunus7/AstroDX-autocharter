"""One score for how much players like a chart, from two independent sources:
  1. appeal (tools/appeal.py): how many people play it beyond what the song's easier charts, its level and its ease predict
  2. the public which-do-you-like-more vote on diving-fish (per song; compared inside one level, song fame taken out)
plus the community's pattern tags (dxrating).      python tools/liked.py  -> data/liked.json"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def main(d):
    A = json.load(open("data/appeal.json", encoding="utf-8")); L = json.load(open("data/labels.json", encoding="utf-8"))
    V = {str(v["music_id"]): (v["total_vote"], v["down_vote"]) for v in json.load(open(glob.glob(d + "/df/*vote*")[0], encoding="utf-8"))}
    T = json.load(open([p for p in glob.glob(d + "/dxr/*") if "tag" in os.path.basename(p).lower()][0], encoding="utf-8"))
    name = {t["id"]: (t["localized_name"].get("en") if isinstance(t["localized_name"], dict) else t["localized_name"]) for t in T["tags"]}; S = {}
    for r in T["tagSongs"]: S.setdefault((r["song_id"], r["sheet_type"], r["sheet_difficulty"]), []).append(name.get(r["tag_id"], str(r["tag_id"])))
    R = []
    for k, a in A.items():
        i = L[k]["df_id"]; v = V.get(i) or V.get(str(int(i) % 10000)); a["like"] = 1 - v[1] / v[0] if v and v[0] >= 150 else None
        a["tags"] = S.get((a["title"], "dx" if int(i) > 10000 else "std", "remaster" if a["re"] else "master"), []); R.append(a)
    I = [a for a in R if a["like"] is not None]
    X = np.array([[1, a["ds"], a["ds"] ** 2, np.log(a["ex"]), a["ver"], a["ver"] ** 2, a["fit"] - a["ds"]] for a in I]); y = np.array([a["like"] for a in I]); r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    for a, e in zip(I, r): a["like_res"] = float(e)
    sa = np.std([a["appeal"] for a in R]); sl = r.std()
    print("votes joined", len(I), "of", len(R), " appeal and vote agree: r = %.2f" % np.corrcoef([a["appeal"] for a in I], r)[0, 1])
    for a in R: a["score"] = a["appeal"] / sa + (a.get("like_res", 0) / sl)
    for lev in sorted({a["lev"] for a in R}):
        o = sorted([a for a in R if a["lev"] == lev], key=lambda a: a["score"])
        for j, a in enumerate(o): a["liked"] = round(j / max(1, len(o) - 1), 3)
        w = [a for a in o[::-1] if a["ver"] >= 14]; print(lev, "|", "; ".join("%s %.1f" % (a["title"][:20], a["ds"]) for a in w[:26]))
    json.dump(A, open("data/liked.json", "w", encoding="utf-8"), ensure_ascii=False)
    for lv in (("13", "13+"), ("14", "14+")):
        Q = [a for a in R if a["lev"] in lv and a["tags"] and len(a["tags"]) < 18]; print(lv, len(Q))
        for t in sorted({t for a in Q for t in a["tags"]}):
            w = [a["liked"] for a in Q if t in a["tags"]]; u = [a["liked"] for a in Q if t not in a["tags"]]
            if len(w) > 14: print("   %-16s n %3d  liked %+.3f (z %+.1f)" % (t, len(w), np.mean(w) - np.mean(u), (np.mean(w) - np.mean(u)) / (.29 * np.sqrt(1 / len(w) + 1 / len(u)))))


if __name__ == "__main__": main(os.environ.get("D", sys.argv[-1]))

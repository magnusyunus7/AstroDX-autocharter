"""How the hands are used in well-liked DX charts, and how generated charts differ.

  python tools/hand_study.py learn            -> data/hand_model.json + data/hand_ref.json, prints findings
  python tools/hand_study.py compare [files]  -> generated charts (pkl or maidata.txt) next to the reference
"""
import glob, json, math, os, pickle, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autochart import corpus, player, simai
sys.stdout.reconfigure(encoding="utf-8")
REF = os.path.join(corpus.DATA, "hand_ref.json")
FAV = ("18", "19", "20", "21")          # UNiVERSE, UNiVERSE PLUS, FESTiVAL, FESTiVAL PLUS


def is_dx(c):
    return int(c["version"][:2]) >= 14


def study(notes):
    """Counters describing hand use in one chart."""
    sim = player.simulate(notes)
    mv = [m for m in sim["moves"] if m["flag"] == 0]
    S = defaultdict(Counter)
    tasks = {}
    for tk in sim["tasks"]:
        tasks.setdefault((tk["i"], tk["kind"]), tk)
    # geometry, no hand assignment needed
    for n in notes:
        if isinstance(n["p"], int):
            S["side_" + n["k"]]["R" if n["p"] <= 4 else "L"] += 1
            if n["k"] == "slide":
                for s in n["slides"]:
                    S["side_slide_end"]["R" if s["segs"][-1][1] <= 4 else "L"] += 1
    last = {}                              # hand -> (move, end position, end time)
    pos = {0: (-0.9, 0.0), 1: (0.9, 0.0)}
    prev_single = None
    times = Counter(round(m["t"], 3) for m in mv)
    for m in mv:
        h, n = m["hand"], notes[m["i"]]
        tk = tasks.get((m["i"], m["kind"])) or tasks.get((m["i"], "tap")) or tasks.get((m["i"], "hold"))
        if tk is None:
            continue
        spb = 60.0 / n["bpm"]
        S["hand"]["R" if h else "L"] += 1
        S["hand_" + m["kind"]]["R" if h else "L"] += 1
        S["zone%d" % h][player.sector(tk["pos"])] += 1
        single = times[round(m["t"], 3)] == 1
        if h in last:
            pm, pend, pt = last[h]
            gap = (m["t"] - pt) / spb                       # beats since this hand finished its last job
            key = "%s>%s" % (pm["kind"], m["kind"])
            S["tr_n"][key] += 1
            S["tr_far"][key] += m["d"] > 1.5                # 3+ buttons away from where the hand was
            S["tr_near"][key] += m["d"] < 0.9               # same or adjacent button
            S["tr_quick"][key] += gap <= 0.51               # an 8th note or less to get there
            S["tr_farquick"][key] += (m["d"] > 1.5 and gap <= 0.51)
        o = 1 - h
        if o in last and last[o][2] > m["t"] + 1e-6:        # the other hand is still holding or sliding
            om = last[o][0]
            ctx = "during_" + om["kind"]
            dd = math.dist(tk["pos"], last[o][1])
            S[ctx]["n"] += 1
            S[ctx]["near_busy_hand"] += dd < 0.9            # right next to where the busy hand is / will be
            S[ctx]["far_from_free_hand"] += m["d"] > 1.5
            S[ctx]["crossed"] += (tk["pos"][0] - last[o][1][0]) * (1 if h else -1) < -0.35
        if single and prev_single is not None and (m["t"] - prev_single[0]) / spb <= 0.51:
            S["stream"]["n"] += 1
            S["stream"]["alternate"] += prev_single[1] != h
        if single and (h not in last or True):
            lt = max([v[2] for v in last.values()], default=-9)
            if m["t"] - lt >= 1.0 * spb and m["kind"] in ("tap", "hold"):
                S["after_rest"]["R" if h else "L"] += 1
        prev_single = (m["t"], h) if single else None
        last[h] = (m, tk["end_pos"], tk["end_t"])
        pos[h] = tk["end_pos"]
        S["pair"][(player.sector(pos[0]), player.sector(pos[1]))] += 1
        S["crossed"]["yes" if pos[0][0] > pos[1][0] + 0.35 else "no"] += 1
    S["third"]["n"] = sum(1 for m in sim["moves"] if m["flag"] == 2)
    S["third"]["notes"] = len(notes)
    return S


def merge(total, S, w=1.0):
    for k, c in S.items():
        for a, b in c.items():
            total[k][a] += b * w


def facts(T):
    """Readable numbers from merged counters."""
    f = {}
    share = lambda c, k: c[k] / max(1e-9, sum(c.values()))
    for k in ("side_tap", "side_hold", "side_slide", "side_slide_end", "hand", "hand_tap", "hand_hold", "hand_slide", "hand_touch", "after_rest"):
        f[k + "_right"] = share(T[k], "R")
    f["crossed"] = share(T["crossed"], "yes")
    f["stream_alternate"] = T["stream"]["alternate"] / max(1e-9, T["stream"]["n"])
    for ctx in ("during_hold", "during_slide"):
        n = max(1e-9, T[ctx]["n"])
        f[ctx + "_per_1000"] = 1000 * T[ctx]["n"] / max(1e-9, sum(T["hand"].values()))
        for a in ("near_busy_hand", "far_from_free_hand", "crossed"):
            f["%s_%s" % (ctx, a)] = T[ctx][a] / n
    tot = max(1e-9, sum(T["tr_n"].values()))
    for key, n in T["tr_n"].items():
        if n / tot < 0.004:
            continue
        f["tr %s share" % key] = n / tot
        f["tr %s far" % key] = T["tr_far"][key] / n
        f["tr %s far+quick" % key] = T["tr_farquick"][key] / n
        f["tr %s near" % key] = T["tr_near"][key] / n
    f["third_hand_per_1000"] = 1000 * T["third"]["n"] / max(1e-9, T["third"]["notes"])
    return f


def learn():
    lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
    T = defaultdict(Counter)
    per = []
    n = 0
    for c in corpus.load():
        l = lab.get(str(c["cid"]), {})
        if not is_dx(c) or l.get("label") != "good" or c["level"] not in ("13", "13+", "14"):
            continue
        w = 1.0 if c["version"][:2] in FAV else 0.5
        S = study(c["notes"])
        merge(T, S, w)
        per.append(facts(S))
        n += 1
    f = facts(T)
    rng = {k: [float(np.percentile([p[k] for p in per if k in p], q)) for q in (10, 50, 90)] for k in f if sum(k in p for p in per) > 20}
    json.dump({"n": n, "facts": f, "range": rng}, open(REF, "w"), indent=1)
    # the model the simulator uses
    zone = []
    for h in (0, 1):
        v = np.array([T["zone%d" % h][s] for s in range(9)], dtype=float) + 1.0
        zone.append(list(0.3 * np.minimum(4.0, -np.log(v / v.max()))))
    P = np.ones((9, 9))
    for (a, b), v in T["pair"].items():
        P[a, b] += v
    pair = 0.3 * np.minimum(5.0, -np.log(P / P.max()))
    json.dump({"zone": zone, "pair": pair.tolist(), "right_bias": 0.03}, open(player.HAND_MODEL, "w"))
    print("learned from %d well-liked DX charts (level 13-14)" % n)
    for k, v in f.items():
        print("  %-34s %.3f" % (k, v))
    print("zone share L:", np.round(np.array([T["zone0"][s] for s in range(9)]) / sum(T["zone0"].values()), 2))
    print("zone share R:", np.round(np.array([T["zone1"][s] for s in range(9)]) / sum(T["zone1"].values()), 2))


def compare(files):
    ref = json.load(open(REF))
    T = defaultdict(Counter)
    per = []
    for fn in files:
        if fn.endswith(".pkl"):
            d = pickle.load(open(fn, "rb"))
            notes = d["notes"] if isinstance(d, dict) else d
        else:
            md = simai.read_maidata(fn)
            notes, _ = simai.parse_chart(md["inote_5"])
        S = study(notes)
        merge(T, S)
        per.append(facts(S))
    f = facts(T)
    print("%-34s %9s %9s   %s" % ("", "generated", "good DX", "good DX 10th-90th pct"))
    for k, v in f.items():
        if k in ref["facts"]:
            r = ref["range"].get(k)
            flag = "" if not r or r[0] - 1e-9 <= v <= r[2] + 1e-9 else "  <--"
            print("%-34s %9.3f %9.3f   %s%s" % (k, v, ref["facts"][k], "%.3f - %.3f" % (r[0], r[2]) if r else "", flag))


if __name__ == "__main__":
    if sys.argv[1] == "learn":
        learn()
    else:
        compare(sys.argv[2:] or sorted(glob.glob(os.path.join(corpus.DATA, os.environ.get("GEN_DIR", "gen_final"), "*.pkl"))))

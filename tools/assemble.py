"""Chart a whole song out of real, well-liked passages, chosen by what the song plays.

    python tools/assemble.py KEY [seed]      reads data/plan/KEY.txt, writes data/new/KEY.txt (chart) and KEY.src.txt (where every part comes from)

PLAN lines:   bar | bars | wish            one phrase each; wish = words: calm mid full peak, slides taps holds, new (never reuse), like=BAR (same music as BAR), fix=CID:BAR+BEAT[m]
              bar | bars | keep FILE [m]   take these bars from one of our own charts
              bar | bars | text SIMAI
              bar | bars | rest
What it optimises, phrase by phrase and over the whole song (beam search):
  the passage's accents on the song's accents, no weight on silent beats, how full it should be for how loud the song is,
  how much players like the chart it comes from, hands that arrive in time at every join, the same music = the same
  passage turned round, different music = a different idea.
"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import defaultdict
from fractions import Fraction as Fr
import numpy as np
import grid
from stitch import flip
from autochart import corpus, player, simai

POOL = {"14+": (14.35, 15.0), "13": (12.7, 13.6), "13+": (13.4, 14.05), "14": (13.8, 14.5), "15": (14.6, 15.1)}
RATE = {"14+": 6.1, "13": 3.7, "13+": 4.6, "14": 5.3, "15": 9.0}            # separate moments a second in the usual full part
DENSER = {"hava": 1.05, "perek": 1.03}
MULT = {"senggol": (1, 2), "chlor": (1, 2)}
BANK = "data/bank.pkl"
EIGHTHS = {"amba", "chlor", "lev14"}              # songs that move in 8ths: no spins faster than 16ths, few 16ths the song does not play
NAMED = {"ent": ("436", "533", "425", "1143", "1149"), "chlor": ("425", "721", "752", "885"), "lev14": ("809", "880", "992")}      # charts the player named for this song, let in whatever their level or version
NOSTACK = {"chlor"}             # "derere" bursts that come back to the same button are hard to read (player, Chlorine round 3)
MODELS = ("Luminescence", "うぇいびー", "きゅびびびびずむ", "Radiance", "モエチャッカファイア", "Lunatic Vibes", "ウルトラトレーラー", "プラネタリウム・レヴュー", "病み垢ステロイド", "人マニア")   # named by the player for KONSPIRASI


# named in player blogs and guides read on 2026-12-23 (Japanese, Taiwanese, Korean, English); sources in RESEARCH.md
PRAISED = """ウミユリ海底譚|Transcend Lights|魔法少女とチョコレゐト|Garden Of The Dragon|ラグトレイン|三妖精SAY YA|フィルビ|Y.Y.Y.計画|劣等上等|群青シグナル|enchanted wanderer|Last Kingdom|エゴロック|迷える音色は恋の唄|れっつ！みらくる|熱異常|DANGEROOOOUS JUNGLE|天狗の落とし文|Ultimate taste|ゆけむり魂温泉|プラネタリウム・レヴュー|Flashback|僕の和風本当上手|GEOMETRIC DANCE|Overjoy|Trick tear|Mutation|Energizing Flame|Trrricksters|SUPER AMBULANCE|最強STRONGER|氷滅の135小節|雷切|待チ人ハ来ズ|ぼくたちいつでもしゅわ|NOIZY BOUNCE|Mystic Parade|Imperishable Night|Infantoon Fantasy|Complex Mind|空威張りビヘイビア|コトバ・カラフル|緋色のDance|ふらふらふら|高気圧ねこロック|ずんだパーリナイ|前衛的Landscape|Jack-the-Ripper|Schwarzschild|Alea jacta est|Synthesis.|Halcyon|狂った民族|神威|Apollo|脳天直撃|雨露霜雪|サイスパ|共感覚おばけ|隠密あんみつ|四次元跳躍機関|Perfection|Define|Round Round|宛城|Merry-Go-Round|HECATONCHEIR|411Ψ|FLUFFY FLASH|Hainuwele|World Vanquisher|System|ULTRA SYNERGY MATRIX|Latent Kingdom|Excalibur|ジングルベル|フタタビ|一か罰""".split("|")
DISLIKED = """病み垢ステロイド|火炎地獄|Fragrance|モエチャッカファイア|Komplexe|キスキツネ|スリップフリップ|CITRUS MONSTER|184億回|千本桜|BAD∞END|Tell Your World|魔法少女になるしかねぇ|チューリングの跡|Baddest|Knight Rider|MAGENTA POTION|Luminaria|きたさいたま|蜘蛛の糸|初音ミクの消失|Destined Marionette|インパアフェクシオン|Party☆People|バグ|メズマライザー|デビルじゃない|The Cursed Doll|Catch Me If You Can|Stardust Memories|Outlaw|Regulus|Yorugao|sølips|In my world|Let Miracle""".split("|")
TAGS = {"Swipe": .05, "Jump": .05, "Swing": .06, "Slide-heavy": .05, "Chain Slide": .05, "Cross-hand": .02, "Spinning": -.04, "Burst": -.05, "Jacks": -.03, "Dense": -.03}      # praised against disliked charts, and the vote


def end_of(x):
    e = float(x["t"]) + float(x.get("dur") or 0)
    for z in x.get("slides") or []: e = max(e, float(x["t"]) + float(z["delay"]) + float(z["dur"]))
    return e


def tracks(c):
    """slot vectors (16ths) of one chart + what each hand does"""
    n = c["notes"]; N = int(float(n[-1]["t"]) * 4) + 80; O, D, S, B, H, X, R, U = (np.zeros(N, np.float32) for _ in range(8)); G = defaultdict(list)
    for x in n: G[float(x["t"])].append(x)
    for t, xs in G.items():
        k = int(round(t * 4)); 
        if abs(t * 4 - k) > .1: X[k] += 1; continue
        U[k] = all(x["k"] in ("touch", "thold") for x in xs); O[k] = 1; D[k] = len(xs) > 1; S[k] = sum(len(x.get("slides") or []) for x in xs); B[k] = any(x.get("br") for x in xs); H[k] = any(x["k"] in ("hold", "thold") for x in xs)
    for x in n:
        a = int(np.ceil(float(x["t"]) * 4 + 1e-6)); b = int(np.floor((end_of(x) - .26) * 4)); R[a:b + 1] = np.maximum(R[a:b + 1], 1)
    bp = np.array([x["bpm"] for x in n]); const = np.zeros(N, np.float32); tt = np.array([float(x["t"]) for x in n])
    for i in range(1, len(n)):
        if abs(bp[i] - bp[i - 1]) > .5: const[int(tt[i] * 4)] = 1
    sim = player.simulate(n); hand = {}
    for m in sim["moves"]: hand[(m["i"], m["kind"] == "slide")] = m["hand"]
    W = np.zeros(N // 4 + 2, np.float32)
    for m in sim["moves"]: b_ = int(float(n[m["i"]]["t"]) + 1e-6); W[b_] = max(W[b_], min(2.0, m["effort"]))
    return dict(W=np.r_[0, np.cumsum(W)], U=U, O=O, D=D, S=S, B=B, H=H, X=X, R=R, C=const, bpm=float(np.median(bp)), t=tt, bp=bp, hand=hand, end=np.array([end_of(x) for x in n]))


def _init():
    global _C
    _C = corpus.load()


def _one(i):
    c = _C[i]
    try: return str(c["cid"]), tracks(c)
    except Exception as e: return str(c["cid"]), None


def bank():
    if os.path.exists(BANK): return pickle.load(open(BANK, "rb"))
    from multiprocessing import Pool
    C = corpus.load(); I = [i for i, c in enumerate(C) if int(c["version"][:2]) >= 14 or c["level"] in ("14+", "15")]
    with Pool(12, _init) as p: r = {k: v for k, v in p.imap_unordered(_one, I, chunksize=8) if v}
    pickle.dump(r, open(BANK, "wb")); return r


def snap(t):
    """a few official charts are written a hair off the beat: put them on it"""
    for d in (1, 2, 4, 3, 8, 6, 16, 12, 24):
        c = Fr(round(float(t) * d), d)
        if abs(float(c) - float(t)) < .021: return c
    return Fr(round(float(t) * 48), 48)


def pos(p): return np.array(player.pos_of(p)[:2], float)


class Maker:
    def __init__(s, key, seed=0, level=None, others=()):
        s.g = grid.load(key); s.key = key; s.level = level or grid.LEVEL[key]; s.rng = np.random.default_rng(seed); s.seed = seed
        s.C = {str(c["cid"]): c for c in corpus.load()}; s.B = bank(); A = json.load(open("data/liked.json", encoding="utf-8")); lab = json.load(open("data/labels.json", encoding="utf-8"))
        lo, hi = POOL[s.level]; s.pool = []
        s.liked = {}
        for k in s.B:
            c = s.C[k]; ds = (A.get(k) or {}).get("ds") or (lab.get(k) or {}).get("ds"); 
            if ds is None: 
                if c["level"] != s.level and not (s.level == "15" and c["level"] == "14+"): continue
                q = .5
            elif not lo <= ds <= hi: continue
            else: q = (A.get(k) or {}).get("liked", .4)
            t = c["title"]; q += .15 * any(w in t for w in PRAISED) - .3 * any(w in t for w in DISLIKED) + sum(TAGS.get(w, 0) for w in ((A.get(k) or {}).get("tags") or []) if len(A[k]["tags"]) < 18)
            s.liked[k] = min(1.15, max(0, q)); s.pool.append(k)
        s.loud = s.g.loud.reshape(-1, 16).mean(1); s.fault, s.cache, s.sigs = {}, {}, {}
        F = pickle.load(open("data/bankfaults.pkl", "rb"))
        for k in s.pool:
            v = np.zeros(len(s.B[k]["O"]) // 4 + 2)
            for t, a, w in F.get(k, []): v[int(t + 1e-6)] += w * (3 if a == "arms cross" and key in ("kon", "amba") else 2.2 if a in ("umiyuri", "arms cross") and key in ("chlor", "jeans14", "lev14") else 1)
            s.fault[k] = np.r_[0, np.cumsum(v)]
        for k in NAMED.get(key, ()):
            if k in s.pool: continue
            import bankfaults
            c = s.C[k]; s.B[k] = tracks(c); s.pool.append(k); s.liked[k] = max(.6, (A.get(k) or {}).get("liked", .6)); v = np.zeros(len(s.B[k]["O"]) // 4 + 2)
            for i, a, w in bankfaults.spots(sorted(c["notes"], key=__import__("autochart.flow", fromlist=["key"]).key)): v[int(float(c["notes"][i]["t"]) + 1e-6)] += w
            s.fault[k] = np.r_[0, np.cumsum(v)]
        s.stack = {}
        s.taken = {}
        for o in others:
            for l in open("data/new/%s.src.txt" % o, encoding="utf-8"):
                bar, L, z = l.split("|")[:3]
                if ":" in z: c, r = z.rstrip("m").split(":"); mu = int(c.split("*")[1]) if "*" in c else 1; a, b_ = map(int, r.split("+")); s.taken.setdefault(c.split("*")[0], []).append((4 * a + b_, 4 * a + b_ + 4 * int(L) * mu))
        s.model = set(NAMED[key]) if key in NAMED else {k for k in s.pool if any(m in s.C[k]["title"] for m in MODELS)}

    def stacked(s, k):
        """running count of quick a-b-a bursts, beat by beat"""
        if k not in s.stack:
            T = defaultdict(list); v = np.zeros(len(s.B[k]["O"]) // 4 + 2)
            for x in s.C[k]["notes"]: T[round(float(x["t"]) * 4)].append(x)
            for t, a in T.items():
                b, c = T.get(t + 1, ()), T.get(t + 2, ())
                if len(b) == 1 and c and any(str(x["p"]) == str(y["p"]) for x in a for y in c) and str(b[0]["p"]) != str(c[0]["p"]): v[t // 4] += 1
            s.stack[k] = np.r_[0, np.cumsum(v)]
        return s.stack[k]

    # ---- all windows for one phrase
    def sig(s, k):
        """what every half bar (from every beat) looks like"""
        if k not in s.sigs:
            D = defaultdict(list)
            for x in s.C[k]["notes"]: D[int(float(x["t"]) + 1e-6)].append((round(float(x["t"]) % 1, 2), str(x["p"]), x["k"], str([z["segs"] for z in x.get("slides") or []])))
            e = max(D) + 60; s.sigs[k] = [str(sorted(D.get(b, []))) + str(sorted(D.get(b + 1, []))) for b in range(0, e, 2)]
        return s.sigs[k]

    def work_ref(s, L):
        if L not in s.cache:
            v = [np.quantile((b["W"][4 * L:] - b["W"][:-4 * L])[2:-10], .6) / 4 / L for b in (s.B[k] for k in s.pool) if len(b["W"]) > 4 * L + 40]; s.cache[L] = float(np.median(v))
        return s.cache[L]

    def windows(s, bar, L, wish):
        g = s.g; T = L * 16; h = g.hit[bar * 16:bar * 16 + T]; h = np.r_[h, np.zeros(T - len(h))]; top = max(.45, np.quantile(h, .92)); u = np.clip(h / top, 0, 1)
        bpm = g.bpm(bar * 4); full = float(np.clip(s.loud[bar:bar + L].mean() / np.quantile(s.loud, .8), .15, 1.1)); hits = (u > .55).sum() / L
        want = RATE[s.level] * (.45 + .55 * full) * DENSER.get(s.key, 1)
        for w, f in (("calm", .62), ("mid", .85), ("full", 1.0), ("peak", 1.28)):
            if w in wish: want = RATE[s.level] * f * DENSER.get(s.key, 1)
        strong = u > .72; out = []
        wr = s.work_ref(L) * {True: 1.25, False: 1.0}["peak" in wish] * (.75 if "calm" in wish else 1)
        for k in s.pool:
            b = s.B[k]
            if "only" in wish and k not in s.model: continue
            for mu in MULT.get(s.key, (1,)):
                r = bpm * mu / b["bpm"]
                if not .84 <= r <= (1.17 if s.key == "lev14" and k in s.model else 1.13) or s.liked[k] < .25 and s.level != "15" and not ("hard" in wish and k in s.model): continue
                n = len(b["O"]); Ts = T * mu; a = np.arange(0, n - Ts - 8, 4)
                if not len(a): continue
                W = lambda v: np.lib.stride_tricks.sliding_window_view(v, Ts)[a]
                O, D, S, Bk, X, C = (W(b[q]) for q in "ODSBXC"); m = O.sum(1) + X.sum(1)
                ok = (b["R"][a] == 0) & (C.sum(1) == 0) & (m >= L * 3) & (X.sum(1) <= (0 if s.key in EIGHTHS else .5 if s.level == "15" else .12) * m)
                if not ok.any(): continue
                a, O, D, S, Bk, X, m = a[ok], O[ok], D[ok], S[ok], Bk[ok], X[ok], m[ok]
                if mu > 1: X = X.sum(1, keepdims=True) + sum(O[:, q::mu].sum(1, keepdims=True) for q in range(1, mu)); O, D, S, Bk = (sum(v[:, q::mu] for q in range(mu)) if v is S else v[:, ::mu] for v in (O, D, S, Bk))
                w = O * (1 + .5 * D + .5 * np.minimum(S, 1) + .35 * Bk); P = (w @ u) / (w.sum(1) + 1e-6); cov = (O @ strong) / max(1, strong.sum())
                wc = w - w.mean(1, keepdims=True); uc = u - u.mean(); cor = (wc @ uc) / (np.linalg.norm(wc, axis=1) * np.linalg.norm(uc) + 1e-6)
                six = O[:, 1::2] @ (h[1::2] < .3) / m; heavy = (np.maximum(D, np.minimum(S, 1)) @ (u < .3)) / np.maximum(1, np.maximum(D, np.minimum(S, 1)).sum(1))
                rate = m / (T / 4 * 60 / bpm); dens = np.abs(np.log(rate / want)); sl = S.sum(1) / L; q4 = a // 4
                wk = (b["W"][q4 + 4 * L * mu] - b["W"][q4]) / (4 * L * mu) * r / wr
                v = .75 * cor + .55 * P + .35 * cov - (.9 if s.key in EIGHTHS else .45) * six - .5 * heavy - .75 * dens + .3 * s.liked[k] - .25 * abs(np.log(r)) - (.3 if s.level != "15" else 0) * X.sum(1) / m
                if s.key in EIGHTHS and mu > 1: v -= 4 * X[:, 0] / m          # no uneven quick taps where the song goes half speed
                v -= .5 * np.maximum(0, np.log(m / L / (1.5 * hits + 1)))                  # not busier than the song
                if s.level == '15': v += .4 * cor
                v -= (.9 if 'peak' in wish else .45) * np.maximum(0, 1 - wk) + .3 * np.maximum(0, wk - 1.5)
                # a bar the song fills must not stand empty
                st = strong.reshape(L, 16); by = (O.reshape(-1, L, 16) * st).sum(2); v -= 1.6 * (((by < .2 * st.sum(1)) & (st.sum(1) >= 2)) | ((O.reshape(-1, L, 16).sum(2) <= 2) & (st.sum(1) >= 4))).mean(1)
                tc = np.array([b["U"][q:q + Ts].sum() for q in a]) / m; v -= (.9 if s.level == "15" else .25) * np.maximum(0, tc - (.05 if s.level == "15" else .3))
                if "finale" in wish: v += .9 * (a / n > .84)
                goal = 6 if "fast" in wish else 3.2 if "slides" in wish else 2.4
                v += .10 * np.minimum(sl, goal) / goal * (0 if "taps" in wish else 1) + ((.45 if "fast" in wish else .18) * np.minimum(sl, goal + 1.8) / (goal + 1.8) if "slides" in wish else 0)
                if s.level != "15": v -= .5 * np.minimum(1.6, (s.fault[k][q4 + 4 * L] - s.fault[k][q4]) / L)
                if "hard" in wish and k in s.model: v += .45
                if "must" in wish: v -= .3 * np.maximum(0, 2.6 - sl)                       # this phrase has to be about slides
                if s.key in NOSTACK: z = s.stacked(k); v -= .22 * np.minimum(4, (z[np.minimum(len(z) - 1, q4 + 4 * L * mu)] - z[q4]) / L)
                if "holds" in wish: v += .25 * np.minimum(1, np.array([b["H"][q:q + Ts].sum() for q in a]) / L / 1.5)
                if "taps" in wish: v -= .1 * np.maximum(0, sl - 2)
                sg = s.sig(k)
                for q in np.argsort(-v)[:10]: h_ = sg[int(a[q]) // 8:int(a[q]) // 8 + 2 * L * mu]; v[q] -= .45 * max(0, .62 - len(set(h_)) / max(1, len(h_)))       # the same half bar again and again is dull
                v -= .12 * (k in s.taken) + .7 * np.array([any(x < q + 4 * L * mu and q < y for x, y in s.taken.get(k, [])) for q in q4])     # another song already has it
                for q in np.argsort(-v)[:4]: out.append((float(v[q]), k, int(a[q]) // 4, float(rate[q]), float(sl[q]), mu))
        out.sort(reverse=True); return out

    def cut(s, k, a, beats, mir=False, room=.5, mu=1):
        """the notes themselves, from beat 0; what would run into the next phrase is left out"""
        n = []; b = s.B[k]; beats, room = beats * mu, room * mu; i0 = np.searchsorted(b["t"], a - .01); i1 = np.searchsorted(b["t"], a + beats - .01)
        for i in range(i0, i1):
            x = s.C[k]["notes"][i]
            if b["end"][i] > a + beats + room + 1e-3: 
                if x["k"] == "slide": x = {q: v for q, v in x.items() if q != "slides"}; x = dict(x, k="tap")
                elif x["k"] in ("hold", "thold"): x = dict(x, dur=max(.5, a + beats - float(x["t"]) - .5)) if a + beats - float(x["t"]) >= 1 else dict({q: v for q, v in x.items() if q != "dur"}, k="tap" if x["k"] == "hold" else "touch")
            x = flip(x) if mir else dict(x); x["t"] = snap(float(x["t"]) - a); x["h"] = b["hand"].get((i, False), 0) ^ int(mir); x["hs"] = b["hand"].get((i, True), x["h"]) ^ int(mir); x["src"] = "%s:%d+%d%s" % (k, a // 4, a % 4, "m" if mir else "")
            if mu > 1:
                x["t"] = x["t"] / mu
                if x.get("dur"): x["dur"] = float(x["dur"]) / mu
                if x.get("slides"): x["slides"] = [dict(z, dur=float(z["dur"]) / mu, delay=float(z["delay"]) / mu) for z in x["slides"]]
            n.append(x)
        return n

    def ends(s, n, beats, bpm):
        """where each hand is, and until when, as the phrase ends; and where it is first needed"""
        last = {0: (np.array([-.7, -.3]), -9.), 1: (np.array([.7, -.3]), -9.)}; first = {0: None, 1: None}
        for x in n:
            for hh, p, t in [(x["h"], pos(x["p"]), end_of(x) if x["k"] in ("hold", "thold") else float(x["t"]))] + [(x["hs"], pos(z["segs"][-1][1]), float(x["t"]) + float(z["delay"]) + float(z["dur"])) for z in x.get("slides") or []]:
                if t >= last[hh][1]: last[hh] = (p, t)
            if first[x["h"]] is None: first[x["h"]] = (pos(x["p"]), float(x["t"]))
        return last, first

    def join(s, A, B, beats, bpm):
        """cost of going from phrase A (ends) to phrase B"""
        c = 0.
        for hh in (0, 1):
            f = B[1][hh]
            if f is None: continue
            p, t = A[0][hh]; gap = (f[1] + beats - t) * 60 / bpm; d = float(np.linalg.norm(p - f[0])); need = .06 + .11 * d
            if gap < need: c += .5
            elif gap < 2.2 * need: c += .22 * (2.2 * need - gap) / (1.2 * need)
            if d < .1 and gap < .2: c += .15
        return c


LEVELLED = {"ell": 14.6, "ln": 14.6, "ent": 14.6, "chlor": 14.0, "jeans14": 14.0, "lev14": 14.0}       # upgrades: every loud passage should itself play like this level


def worth(n, beats, bpm, goal):
    """how hard a whole song of this passage would play (against the goal), and whether its stars keep coming from one button"""
    from autochart import difficulty, feel, flow
    o = []
    for r in range(8):
        for x in n:
            y = flip(x) if r % 2 else x; y = {k: v for k, v in y.items() if k not in ("h", "hs", "src")}; y["t"] = Fr(x["t"]) + beats * r; y["bpm"] = bpm; y["sec"] = float(y["t"]) * 60 / bpm; o.append(y)
    o.sort(key=flow.key)
    try: lv = (feel.plays_like(o) + difficulty.estimate(o)) / 2
    except Exception: return -.5
    st = [str(x["p"]) for x in n if x.get("slides")]; same = max(st.count(p) for p in set(st)) / len(st) if len(st) >= 4 else 0
    q = [str(x["p"]) for x in n if x["k"] in ("tap", "hold")]; one = max([sum(a == b for a, b in zip(q[i:i + 8], q[i + 1:i + 8])) for i in range(max(1, len(q) - 7))] or [0])
    return .6 * max(-1., min(.35, lv - goal)) - 1.0 * max(0, same - .4) - .12 * max(0, one - 3)


def lead(n):
    """fast runs should start with the right hand (and the right hand should not do less than its half)"""
    v = 0.; T = {}
    for x in n: T.setdefault(float(x["t"]), []).append(x)
    ts = sorted(T); i = 0
    while i < len(ts):
        j = i
        while j + 1 < len(ts) and ts[j + 1] - ts[j] <= .26: j += 1
        if j - i >= 4 and len(T[ts[i]]) == 1: v += .07 if T[ts[i]][0]["h"] == 1 else -.07
        i = j + 1
    q = [x["h"] for x in n]; return max(-.21, min(.21, v)) + (.25 * (np.mean(q) - .5) if q else 0)


def readplan(key):
    P = []
    for l in open("data/plan/%s.txt" % key, encoding="utf-8"):
        l = l.split("#")[0].strip()
        if l: q = l.split("|", 2); P.append((int(q[0]), int(q[1]), q[2].strip()))
    return P


def ours(path, a, L, mir, bpm):
    t = open(path, encoding="utf-8").read(); t = t.split("&inote_5=")[1] if "&inote_5=" in t else t
    n = simai.parse_chart(t if t.lstrip().startswith("(") else "(%g)" % bpm + t)[0]; out = []
    for x in n:
        if a * 4 - .01 <= float(x["t"]) < (a + L) * 4 - .01: x = flip(x) if mir else dict(x); x["t"] = Fr(x["t"]).limit_denominator(96) - 4 * a; x["src"] = "own"; out.append(x)
    sim = player.simulate(sorted(out, key=lambda x: float(x["t"]))) if out else {"moves": []}; out.sort(key=lambda x: float(x["t"]))
    for x in out: x["h"] = x["hs"] = 0 if (isinstance(x["p"], int) and x["p"] > 4) else 1
    for m in sim["moves"]: out[m["i"]]["hs" if m["kind"] == "slide" else "h"] = m["hand"]
    return out


WIN = {}


def make(key, seed=0, beam=60, top=70, level=None, M=None):
    M = M or Maker(key, seed, level); M.rng = np.random.default_rng(seed); P = readplan(key); g = M.g; states = [(0., [], None)]; music = {}
    for i, (bar, L, wish) in enumerate(P):
        beats = 4 * L; bpm = g.bpm(bar * 4); W = wish.split(); cand = []
        like = [int(w[5:]) for w in W if w.startswith("like=")]
        if W[0] == "rest": cand = [(0., None, 0, False, [])]
        elif W[0] == "keep": cand = [(0., "own", 0, False, ours(W[1], int(W[2]) if len(W) > 2 and W[2].isdigit() else bar, L, "m" in W, bpm))]
        elif W[0] == "text":
            n = simai.parse_chart("(%g)" % bpm + wish[5:], strict=True)[0]
            for x in n: x["h"] = x["hs"] = 0 if (isinstance(x["p"], int) and x["p"] > 4) else 1; x["src"] = "own"; x["t"] = Fr(x["t"])
            cand = [(0., "own", 0, False, n)]
        else:
            fix = [w[4:] for w in W if w.startswith("fix=")]
            if fix:
                q = fix[0].rstrip("m"); k, r = q.split(":"); b, o = r.split("+"); a = int(b) * 4 + int(o); cand = [(1., k, a, fix[0].endswith("m"), M.cut(k, a, beats, fix[0].endswith("m")))]
            else:
                if (bar, L, wish) not in WIN:
                    WIN[bar, L, wish] = [(v + lead(c), kk, a, m, c) for v, kk, a, m, c in ((v, k if mu == 1 else k + "*%d" % mu, a, m, M.cut(k, a, beats, m, mu=mu)) for v, k, a, _, _, mu in M.windows(bar, L, W)[:top] for m in (False, True))]
                    if key in LEVELLED and "calm" not in W: WIN[bar, L, wish] = sorted([(v + worth(c, beats, bpm, LEVELLED[key] - (.3 if "mid" in W else 0)), kk, a, m, c) for v, kk, a, m, c in WIN[bar, L, wish]], key=lambda q: -q[0])
                cand = WIN[bar, L, wish]
        E = [(c, M.ends(c[4], beats, bpm)) for c in cand]; new = []
        for sc, path, last in states:
            pbar, pL = (P[i - 1][0], P[i - 1][1]) if i else (0, 0); used = defaultdict(int); fam = {}
            for (bb, ll, *_), (k, a, m) in zip(P, path): used[k] += ll; fam[bb] = (k, a, m)
            EE = list(E)
            for lb in like:                      # the same music again: the same passage, turned round
                if lb in fam and fam[lb][0] not in (None, "own"):
                    k, a, m = fam[lb]
                    for mm, bonus in ((not m, .55), (m, .30)): c = (1.4 + bonus, k, a, mm, M.cut(k.split('*')[0], a, beats, mm, mu=int(k.split('*')[1]) if '*' in k else 1)); EE.append((c, M.ends(c[4], beats, bpm)))
            for c, e in EE:
                v, k, a, m, n = c; add = v
                if i and last is not None: add -= M.join(last, e, 4 * pL if pbar + pL == bar else 99, bpm)
                if k not in (None, "own"):
                    pk = path[-1] if path else (None, 0, False)
                    if pk[0] == k and pk[1] + 4 * pL == a and pk[2] == m: add += .22
                    elif used[k] and not any(fam.get(lb, (0,))[0] == k for lb in like): add -= .28 + .05 * used[k]
                new.append((sc + add + M.rng.normal(0, .004 if seed == 0 else .06), path + [(k, a, m)], e))
        new.sort(key=lambda q: -q[0]); seen = set(); states = []
        for q in new:
            z = tuple((k, a) for k, a, _ in q[1][-3:])
            if z in seen and len(states) > beam // 2: continue
            seen.add(z); states.append(q)
            if len(states) >= beam: break
    best = states[0]; out = []; src = []
    for (bar, L, wish), (k, a, m) in zip(P, best[1]):
        beats = 4 * L; W = wish.split()
        if k is None: src.append((bar, L, "rest", 0)); continue
        n = [c for c in ([ours(W[1], int(W[2]) if len(W) > 2 and W[2].isdigit() else bar, L, "m" in W, g.bpm(bar * 4))] if W[0] == "keep" else [simai.parse_chart("(%g)" % g.bpm(bar * 4) + wish[5:], strict=True)[0]] if W[0] == "text" else [M.cut(k.split('*')[0], a, beats, m, mu=int(k.split('*')[1]) if '*' in k else 1)])][0]
        for x in n: x = dict(x); x["t"] = Fr(x["t"]) + 4 * bar; x.setdefault("src", "own"); out.append(x)
        src.append((bar, L, "own" if k == "own" else "%s:%d+%d%s" % (k, a // 4, a % 4, "m" if m else ""), 0))
    return finish(out, g), src, M, best[0]


def finish(n, g):
    for x in n:
        x["bpm"] = g.bpm(x["t"]); x["sec"] = g.sec(x["t"])
    return sorted(n, key=lambda x: (float(x["t"]), str(x["p"])))


def write(n, g):
    """simai text; tempo changes are written at the bar where they happen"""
    last = int(float(n[-1]["t"]) // 4) + 2; o = []; bp = {round(a, 3): v for a, v in g.bp}; clean = [{k: v for k, v in x.items() if k not in ("h", "hs", "src")} for x in n]
    for b in range(last):
        z = [dict(x, t=Fr(x["t"]) - 4 * b) for x in clean if 4 * b <= x["t"] < 4 * b + 4]; l = simai.write_chart(z, g.bpm(4 * b)).split("\n")[0] if z else "{1},"
        l = l[l.index("{"):]; o.append(("(%g)" % bp[4.0 * b] if 4.0 * b in bp else "") + l)
    return "\n".join(o) + "\n{1},\nE"


if __name__ == "__main__":
    key = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0; n, src, M, sc = make(key, seed); os.makedirs("data/new", exist_ok=True)
    open("data/new/%s.txt" % key, "w", encoding="utf-8").write(write(n, M.g))
    with open("data/new/%s.src.txt" % key, "w", encoding="utf-8") as f:
        for bar, L, s, _ in src: k = s.split(":")[0].split("*")[0]; f.write("%d|%d|%s|%s\n" % (bar, L, s, "%s %s" % (M.C[k]["title"], M.C[k]["level"]) if k in M.C else ""))
    print(key, "score %.2f" % (sc / len(src)), "notes", len(n), simai.count_notes(n)); print(open("data/new/%s.src.txt" % key, encoding="utf-8").read())

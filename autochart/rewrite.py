"""Write some bars of a chart again, out of whole two-bar phrases of well-liked official DX charts.

The player praised one part, disliked others and found the first minute too easy.  Fixing notes one by one had made
the chart easier without making it clearer, so here the bars are replaced by phrases somebody wrote as a whole:

  bank()     the two-bar (and one-bar) phrases that lie on the 8ths, end inside their bars and show no fault of
             clear.py at this song's tempo
  write()    for every pair of bars the phrases whose accents fit the music, at the wanted density, the right hand
             slightly ahead; a beam search joins them so that the hands arrive where the next phrase starts.
             Where the music comes back (`echo`), the phrase comes back turned over.
"""
import json
import os
import pickle
from fractions import Fraction

import numpy as np

from . import clear, compact, corpus, ease, flow, player
from . import feel as fl
from .patterns import TRANSFORMS, tf_note

FLIPS = {"as is": (0, 0), "top-bottom": (4, 1), "left-right": (0, 1), "half turn": (4, 0)}
BUSY = float(os.environ.get("BUSY", 1.8))      # how much slides with the other hand still playing are looked for
AWAY = float(os.environ.get("AWAY", 1.8))      # how much presses on the other hand's half are avoided
WORK = float(os.environ.get("WORK", 8.0))      # how much phrases that leave the hands idle are avoided (the liked part: 0.46)
ONE = float(os.environ.get("ONE", 4.0))        # how much stretches played by one hand, then the other, are avoided
FLICK = float(os.environ.get("FLICK", 1.6))    # how much a 16th the music plays is looked for (and one it does not play avoided)
SHORT = float(os.environ.get("SHORT", 1.0))    # how much one short 16th a bar is looked for, when `flick` is given
PLAIN = float(os.environ.get("PLAIN", 1.2))    # how much plain chord-single-chord-single is avoided, per moment after the 4th
CACHE = os.path.join(corpus.DATA, "phrases.pkl")


def _place(ns, beat, bpm):
    """Notes whose t is relative to their phrase, put at `beat` of the song."""
    sp = 60.0 / bpm
    return [dict(n, t=Fraction(n["t"]).limit_denominator(96) + beat, bpm=bpm, sec=float(Fraction(n["t"]).limit_denominator(96) + beat) * sp) for n in ns]


def cut(notes, beat, beats, bpm, least, fine=False):
    """A phrase out of a chart, or None when it is not closed, not on the 8ths or not readable.  `fine`: 16ths are
    allowed in runs of three notes at most, when the chart they come from plays them about as fast."""
    sp = 60.0 / bpm
    w = [n for n in notes if beat - 1e-3 <= float(n["t"]) < beat + beats - 1e-3]
    if len(w) < least or sum(n["k"] in ("touch", "thold") for n in w) > 2:
        return None
    out, at, g = [], {}, 4 if fine else 2
    for n in w:
        u = float(n["t"]) - beat
        if not 110 <= n["bpm"] <= 205 or n.get("nohead") or abs(u * g - round(u * g)) > 1e-3:
            return None
        e = u + (float(n["dur"]) if n["k"] in ("hold", "thold") else 0.0)
        if n["k"] == "slide":
            z = n["slides"][0]
            if len(n["slides"]) > 1 or float(z["dur"]) * sp < 0.19 or abs(float(z["delay"]) - 1) > 0.01:
                return None
            e = u + float(z["delay"]) + float(z["dur"])
        if e > beats + 0.01:
            return None
        m = {k: v for k, v in n.items() if k not in ("_fix",)}
        m.update(t=Fraction(round(u * g), g), bpm=bpm, sec=round(u * g) / g * sp)
        out.append(m)
        at[round(u * g)] = at.get(round(u * g), 0) + 1
    if max(at.values()) > 2:
        return None
    if fine:
        run = best = 1
        for a, b in zip(sorted(at), sorted(at)[1:]):
            run = run + 1 if b - a == 1 else 1
            best = max(best, run)
        if best > 3 or (best > 1 and w[0]["bpm"] < bpm * 0.92):
            return None
    sim = player.simulate(out)
    f = clear.faults(out, sim)
    if any(m["flag"] for m in sim["moves"]) or len(f) > 1 or any(k != "crowded end" for _, k, _ in f):
        return None
    return out


def _of_chart(c, bpm, fine=False):
    ns = sorted(c["notes"], key=flow.key)
    end, out = float(ns[-1]["t"]), []
    for beats, least in ((8, 12), (4, 6)):
        for b in np.arange(0, end - beats + 0.01, 4):
            p = cut(ns, float(b), beats, bpm, least, fine)
            if p:
                out.append(dict(src=(c["cid"], float(b)), title=c.get("title") or "", beats=beats, notes=p, level=c["level"]))
    return out


def bank(bpm, levels=("13", "13+", "14"), fine=False):
    from joblib import Parallel, delayed
    key = (round(bpm), tuple(levels)) + (("fine",) if fine else ())
    old = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    if key not in old:
        lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
        cs = [c for c in corpus.load() if int(c["version"][:2]) >= 14 and c["level"] in levels and lab.get(str(c["cid"]), {}).get("label") == "good"]
        old[key] = [p for r in Parallel(n_jobs=-2)(delayed(_of_chart)(c, bpm, fine) for c in cs) for p in r]
        pickle.dump(old, open(CACHE, "wb"))
    return old[key]


def between(ns):
    """Beats of the phrase that lie on a 16th between two 8ths."""
    return sorted({float(n["t"]) for n in ns if abs(float(n["t"]) * 2 - round(float(n["t"]) * 2)) > 0.1})


def rhythm(ns, slots):
    """What a phrase plays on every 8th: 0, 1 for a note, more for a chord, a break or a star."""
    v = np.zeros(slots)
    for n in ns:
        k = int(round(float(n["t"]) * 2))
        if 0 <= k < slots:
            v[k] += (1.0 if v[k] == 0 else 0.7) + (0.3 if n.get("br") else 0.0) + (0.15 if n["k"] == "slide" else 0.0)
    return v


def _under(ns):
    """Notes the free hand plays while a slide waits or is traced: what makes the liked part hard without being fast."""
    S = [(float(n["t"]), max(float(n["t"]) + float(z["delay"]) + float(z["dur"]) for z in n["slides"])) for n in ns if n["k"] == "slide"]
    return sum(any(a + 1e-3 < float(n["t"]) < b + 1e-3 for a, b in S) for n in ns)


def plain(ns):
    """Longest stretch of chord, single, chord, single in 8ths ("less plain 2-1-2-1"), in moments."""
    g = flow._moments(ns)
    best = run = 1
    for a, b in zip(g, g[1:]):
        run = run + 1 if (len(a) > 1) != (len(b) > 1) and ns[b[0]]["sec"] - ns[a[0]]["sec"] < 0.3 else 1
        best = max(best, run)
    return best


def chords(ns):
    """Longest run of chords an 8th apart."""
    g, best, run = flow._moments(ns), 0, 0
    for a, b in zip([None] + g, g):
        run = (run + 1 if a and len(a) > 1 and ns[b[0]]["sec"] - ns[a[0]]["sec"] < 0.3 else 1) if len(b) > 1 else 0
        best = max(best, run)
    return best


def crossed(ns, sim):
    """Chords that put the right hand left of the left hand; half as bad, both hands on one half."""
    H = {m["i"]: m["hand"] for m in sim["moves"] if m["kind"] != "slide"}
    out = 0
    for g in flow._moments(ns):
        if len(g) == 2 and {H.get(i) for i in g} == {0, 1}:
            x = {H[i]: player.pos_of(ns[i]["p"])[0] for i in g}
            out += 1.0 if x[1] < x[0] - 0.1 else 0.5 if x[0] * x[1] > 0 else 0.0
    return out


def traded(ns, sim):
    """Slides whose star one hand taps and the other has to trace: [seconds]."""
    H, T = {}, {}
    for m in sim["moves"]:
        (T if m["kind"] == "slide" else H).setdefault(m["i"], m["hand"])
    return [ns[i]["sec"] for i, h in T.items() if i in H and H[i] != h and len(ns[i]["slides"]) == 1]


def unbreak(ns):
    """Borrowed breaks mark the accents of another song: only those of a closing chord stay."""
    end = max(n["sec"] for n in ns)
    return [n if not n.get("br") or (n["sec"] > end - 0.01 and float(n["t"]) % 1 == 0) else dict(n, br=False) for n in ns]


def _static(p, want, music, level, wl):
    """How well a phrase suits these bars by itself (higher is better)."""
    r = rhythm(p["notes"], len(music))
    c = float(np.corrcoef(r, music)[0, 1]) if r.std() > 0 and music.std() > 0 else 0.0
    n, at = len(p["notes"]), int((r > 0).sum())
    want, beats = want if isinstance(want, tuple) else (want, None)
    if beats:
        c -= 0.25 * max(0.0, abs(at - beats) - 1.0)
    stars = sum(m["k"] == "slide" for m in p["notes"])
    holds = sum(m["k"] == "hold" for m in p["notes"])
    k = p["beats"] / 8.0
    return (3.0 * c - 0.45 * max(0.0, abs(n - want) - 1.0) - 0.5 * max(0, stars - 2 * k - 0.5) + BUSY * (0.55 * min(2 * k, stars) + 0.16 * min(5 * k, _under(p["notes"])))
            - 0.4 * max(0, holds - 2 * k) + wl * p.get("liked", 0))


def _inner(q):
    """Hand feel of a turned phrase played alone: effort, longest block of one hand, share and lead of the right."""
    sim = player.simulate(q)
    H, eff = {}, []
    for m in sim["moves"]:
        eff.append(m["effort"])
        if m["kind"] != "slide":
            H.setdefault(m["i"], m["hand"])
    run = best = 0
    last = None
    for g in flow._moments(q):
        hs = {H.get(i) for i in g}
        run = run + 1 if len(hs) == 1 and hs == last else 1
        best = max(best, run)
        last = hs if len(hs) == 1 else None
    share = float(np.mean([h == 1 for h in H.values()]))
    g0 = flow._moments(q)[0]
    return dict(mean=float(np.mean(eff)), high=float(np.percentile(eff, 90)), plain=plain(q), jack=max([r[1] for r in fl.repeats(q)] or [0]), chords=chords(q), crossed=crossed(q, sim), traded=len(traded(q, sim)), fan=any(g[0] == "w" for n in q if n["k"] == "slide" for z in n["slides"] for g in z["segs"]), top=float(np.max(eff)), run=best, share=share, lead=int(any(H.get(i) == 1 for i in g0)),
                far=len(flow.far_switches(q, sim)), hits=len(flow.hits(q)),
                away=sum(isinstance(q[i]["p"], int) and (q[i]["p"] <= 4) != (h == 1) for i, h in H.items()),
                faults=len(clear.faults(q, sim)) + 2 * len(compact.early_cues(q)) + len(compact.hops(q, sim)), figs=compact.same(q)[0], twice=len(compact.twice(q, sim)), flag=any(m["flag"] for m in sim["moves"]), blocks=flow.blocks(q, sim)[0] / max(1, len(q)))


def first_of(prior, ch, back):
    """The choice made for the bars this music was heard in first."""
    return next((c for c in (prior or []) + ch if c["bar"] == back), None) if back is not None else None


def write(notes, bars, want, weight, bpm, pool, level="13", echo=None, width=14, short=70, right=0.55, prior=None, say=None, flick=None, effort=0.21):
    """`bars`: [(first bar, how many: 1 or 2)]; want: notes, or (notes, separate moments), per entry; echo: {first bar: first bar it repeats}.
    flick: how strongly the music plays on a beat between the 8ths, for phrases with 16ths; effort: the mean to aim for.
    prior: the choices of an earlier call, for `echo`.  Returns (notes, choices: dicts of bar, p (the phrase), flip, score)."""
    sp = 60.0 / bpm
    new = {b * 4 for b, _ in bars}
    inside = lambda t: any(b * 4 - 1e-3 <= t < (b + k) * 4 - 1e-3 for b, k in bars)
    rest = sorted((dict(n) for n in notes if not inside(float(n["t"]))), key=flow.key)
    beams = [(0.0, [], [])]                                       # score, notes written, choices
    feel = {}
    for (b, k), w in zip(bars, want):
        music = np.array([weight(b * 4 + i / 2.0) for i in range(k * 8)])
        cs = [p for p in pool if p["beats"] == 4 * k]
        own = lambda p: _static(p, w, music, level, 1.0) + (sum(FLICK * (min(1.3, flick(b * 4 + u)) - 0.62) for u in between(p["notes"])) + SHORT * min(k, len(between(p["notes"]))) if flick else 0.0)
        base = sorted(((own(p), i) for i, p in enumerate(cs)), reverse=True)
        cand = [(s, cs[i]) for s, i in base[:short]]
        out = []
        back = echo.get(b) if echo else None
        after = [n for n in rest if (b + k) * 4 - 1e-3 <= float(n["t"]) < (b + k) * 4 + 4] if (b + k) * 4 not in new else []
        for score, ns, ch in beams:
            mine = list(cand)
            first = first_of(prior, ch, back)
            if first:
                mine = [(own(first["p"]) + 3.0, first["p"])] + mine[:short // 2]
            head = [n for n in rest if b * 4 - 6 <= float(n["t"]) < b * 4 - 1e-3] + [n for n in ns if float(n["t"]) >= b * 4 - 6]
            head = sorted(head, key=flow.key)
            used = {(c["p"]["src"][0], c["p"]["src"][1] + 4 * j) for c in (prior or []) + ch for j in range(c["p"]["beats"] // 4)}
            titles = [c["p"]["title"] for c in (prior or []) + ch if not c.get("again")]
            for s, p in mine:
                if any((p["src"][0], p["src"][1] + 4 * j) in used for j in range(k)) and not (first and p is first["p"]):
                    continue
                for nm, (r, m) in FLIPS.items():
                    if first and p is first["p"] and nm == first["flip"]:
                        continue
                    fk = (p["src"], p["beats"], nm)
                    if fk not in feel:
                        feel[fk] = _inner([tf_note(n, r, m) for n in p["notes"]])
                    f = feel[fk]
                    if f["flag"] or f["twice"] or f["fan"] or f["faults"] > 1 or f["top"] > 0.95:
                        continue
                    v = s - 2.2 * max(0.0, f["top"] - 0.6) - 4.0 * abs(f["mean"] - effort) - 1.2 * max(0, f["figs"] - 2) - 0.45 * max(0, f["run"] - 4) - ONE * f["blocks"] - PLAIN * max(0, f["plain"] - 4) - 0.7 * max(0, f["chords"] - 4) - 0.5 * max(0, f["jack"] - 3) - 1.5 * f["crossed"] - 1.2 * f["traded"] - WORK * max(0.0, 0.42 - f["high"]) - 6.0 * abs(f["share"] - right) + 0.35 * f["lead"] - 0.7 * f["faults"] - AWAY * (0.5 * f["far"] + 0.2 * max(0, f["away"] - 1)) - 0.45 * f["hits"] - 0.9 * titles.count(p["title"]) * (not (first and p is first["p"]))
                    out.append((score + v, v, score, ns, ch, head, p, nm))
        out.sort(key=lambda x: -x[0])
        nxt, seen = [], {}
        for tot, v, score, ns, ch, head, p, nm in out[:width * 14]:
            q = _place([tf_note(n, *FLIPS[nm]) for n in unbreak(p["notes"])], b * 4, bpm)
            seam = sorted(head + q + after, key=flow.key)
            sim = player.simulate(seam)
            lo, hi = b * 4 * sp - 0.02, (b * 4 + 2) * sp
            mv = [m for m in sim["moves"] if lo <= m["t"] <= hi or (after and m["t"] >= (b + k) * 4 * sp - 0.02)]
            if any(m["flag"] for m in mv):
                continue
            top = max([m["effort"] for m in mv] or [0.0])
            if top > 0.75:
                continue
            fs = [x for x in clear.faults(seam, sim) if lo - 0.02 <= x[0] <= hi + 0.4 or (after and x[0] >= (b + k) * 4 * sp - 0.5)]
            c = PLAIN * 0.5 * max(0, plain([n for n in seam if n["sec"] < hi + 0.5]) - 6) + 2.5 * max(0.0, top - 0.45) + 0.8 * len(fs) + 3.0 * len(compact.twice(seam, sim)) + 1.2 * max(0, compact.same(seam)[0] - 2) + 0.8 * len([1 for t, _ in compact.hops(seam, sim) if lo <= t <= hi]) + 1.5 * len(ease.rushed(seam, sim)) + 1.5 * crossed(seam, sim) + 2.0 * len(traded(seam, sim)) + AWAY * 0.5 * sum(m["t"] <= hi and m["d"] > 1.0 and m["avail"] < 0.45 for m in mv)
            nxt.append((tot - c, ns + q, ch + [dict(bar=b, p=p, flip=nm, score=v - c, again=bool(first_of(prior, ch, back) and p is first_of(prior, ch, back)["p"]))]))
        nxt.sort(key=lambda x: -x[0])
        beams = []
        for x in nxt:
            sig = x[2][-1]["p"]["src"]
            if seen.get(sig, 0) < 3:
                seen[sig] = seen.get(sig, 0) + 1
                beams.append(x)
            if len(beams) >= width:
                break
        if say:
            say("bar %d: %s" % (b, "%s, its bar %d, %s (%.2f), %d notes" % (beams[0][2][-1]["p"]["title"], beams[0][2][-1]["p"]["src"][1] // 4, beams[0][2][-1]["flip"], beams[0][2][-1]["score"], len(beams[0][2][-1]["p"]["notes"])) if beams else "nothing fits"))
    _, ns, ch = beams[0]
    return sorted(rest + ns, key=flow.key), ch

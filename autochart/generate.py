"""Chart generator.

1. analyse the audio (BPM, bar lines, per-slot note-class probabilities)
2. for every half-measure of the song, score every borrowed half-measure of the
   corpus (same tempo range and level) by how well its rhythm and note kinds
   match what the placement model hears
3. beam-search a sequence: keep borrowed phrases running while they still fit,
   switch source when the music changes, rotate/mirror each phrase so the hand
   movement across the join is one charters actually use, reuse the same
   phrase when the music repeats
4. repair collisions and write simai
"""
import math
import random
from collections import Counter
from fractions import Fraction

import numpy as np

from . import audio, beat, clear, compact, flow, patterns, placement, polish, simai, tempo
from .patterns import SLOTS, CELL_BEATS, TRANSFORMS, tf_note, tf_pos, ioi_bucket, fold

LEVELS = ["13", "13+", "14", "14+", "15"]
LEVEL_NUM = {"13": 13.25, "13+": 13.75, "14": 14.25, "14+": 14.75, "15": 15.0}
TFP = np.array([[0] + [tf_pos(p, r, m) for p in range(1, 9)] for (r, m) in TRANSFORMS])   # (16, 9)

# search weights (in nats of the placement model's log-likelihood)
W_CONT = float(__import__("os").environ.get("W_CONT", 2.5))       # bonus for continuing the phrase we are already borrowing
W_SEAM = 1.0       # weight of movement cost where two phrases are joined
W_B50 = 1.6        # preference for phrases from charts many players keep in their b50
W_LEVEL = 0.7      # penalty for borrowing from a neighbouring level
W_REPEAT = 2.5     # bonus for reusing a phrase when the music repeats
W_REUSE = 1.2      # penalty for reusing a phrase when it does not
W_JUMP = 1.2       # penalty per same-hand leap across the ring the phrase had in its own chart, at this song's tempo
W_EFFORT = 3.0     # penalty for phrases whose hardest hand movement would exceed the level's usual ceiling
# per-class bias (tap, chord, hold, slide, touch), calibrated so the mix of note kinds matches official charts
CLASS_BIAS = np.array([float(x) for x in __import__("os").environ.get("CLASS_BIAS", "-0.15,0.6,1.40,0.60,2.2").split(",")])
# per-grid bias (on the beat, 8th, 16th, triplet, 32nd/other)
GRID_BIAS = np.array([float(x) for x in __import__("os").environ.get("GRID_BIAS", "-0.8,0.0,1.1,1.6,0.0").split(",")])
_ib = np.arange(SLOTS) % 24
GRID_OF_SLOT = np.where(_ib == 0, 0, np.where(_ib % 12 == 0, 1, np.where(_ib % 6 == 0, 2, np.where(_ib % 4 == 0, 3, 4))))
TOPK = 40
BEAM = 8
W_TEDGE = float(__import__("os").environ.get("W_TEDGE", 0.5))   # cost of switching between touches and other notes within an 8th at a join
W_LM = 1.0         # weight of the placement model (bits) when choosing how to flip a phrase
W_PHYS = 1.0       # weight of the simulated hand effort in the same choice
W_LEAD = float(__import__("os").environ.get("W_LEAD", 1.2))          # bits in favour of opening a phrase on the right
W_BAL = float(__import__("os").environ.get("W_BAL", 25.0))          # keeps the whole chart near 51% right while phrases lead right
W_FRESH = float(__import__("os").environ.get("W_FRESH", 0.3))        # share of W_LEAD applied to a phrase that follows a breather
# Weight of the handedness model (autochart/orient.py): bits by which a phrase reads better this way round
# than mirrored, as official charts do.  1 is its weight as a likelihood; the opening counts more.
W_ORIENT = float(__import__("os").environ.get("W_ORIENT", 1.0))
W_ORIENT_INTRO = float(__import__("os").environ.get("W_ORIENT_INTRO", 2.0))
DEBUG_OPEN = bool(__import__("os").environ.get("STITCH_DEBUG"))
# Slides that travel a beat or more are 27% of the slides in the phrase library and 26% in an official chart
# (80% of charts between 12% and 43%, the same at every level), but came out at 14% in stitched charts and 5%
# for a song without fast runs: a slide still travelling when the source changes costs the next phrase, so the
# search avoided phrases that end in one.  A preference for phrases that contain one, raised or lowered song by
# song until the share is inside the range the middle of official charts fall in.  LONG_SLIDES=0 turns it off.
LONG_ON = __import__("os").environ.get("LONG_SLIDES", "1") != "0"
LONG_LO, LONG_HI = 0.20, 0.34          # 30th and 75th percentile of official charts
W_LONG0, W_LONG_STEP, W_LONG_MAX = 0.3, 0.3, 1.2
# Touch holds on the centre line pin a hand in the middle of the screen, and whatever the other hand plays on the
# far side of it has to cross that arm.  Official DX charts 13-14+ have 1.6 of them per 1000 notes (none in 44%
# of charts, under 2.7 in 80%); stitched charts had 3 to 5, because a centre hold fits after anything.  Phrases
# that contain one are marked down, more strongly while a chart is over the limit (polish.centre_cap settles
# what is left).
CENTRE_ON = __import__("os").environ.get("CENTRE_HOLDS", "1") != "0"
CENTRE_HI = 2.7
W_CENTRE0, W_CENTRE_STEP, W_CENTRE_MAX = 0.6, 0.6, 2.4
OPEN_FLIP = float(__import__("os").environ.get("OPEN_FLIP", 0.5))   # bits by which the mirrored opening must read better to be taken
# A song has "no 16th-note material" when the placement model gives the 16ths between its 8th notes less than
# this chance of a note on average (official songs: median 0.08; three quarters of the charts written for songs
# under 0.06 have no 16th-note runs).  If its 8th notes are also 0.17 s or more apart, it is charted the way
# charters chart such songs: see tools/slow_ref.py.  SLOW_P16=0 turns this off.
SLOW_P16 = float(__import__("os").environ.get("SLOW_P16", 0.06))
W_RIGHT_BITS = float(__import__("os").environ.get("W_RIGHT_BITS", 0.0))   # bits per note of right-side surplus
W_STREAM = float(__import__("os").environ.get("W_STREAM", 0.6))        # bits in favour of starting a stream on the right
W_RIGHT_INTRO = float(__import__("os").environ.get("W_RIGHT_INTRO", 0.06))  # the same during the opening seconds
INTRO_S = 10.0
W_RIGHT = 0.025    # per note of right-hand surplus in a phrase (well-liked DX charts are only ~51% right)
W_CLEAR = float(__import__("os").environ.get("W_CLEAR", 0.8))        # penalty per readability fault (clear.py) inside a borrowed half-measure, at 13 and 13+
W_FAV = 0.8        # preference for phrases from UNiVERSE .. FESTiVAL PLUS charts
W_STD = 1.0        # penalty for the few pre-DX charts still allowed (very popular ones only)


def _keeps():
    """Transforms that respect how a player stands: left/right mirror, top/bottom flip, half turn.
    Other rotations turn a phrase written for 'left hand here, right hand there' into one with
    both hands on one side (well-liked DX charts almost never put a chord on 2+3 or 6+7)."""
    out = []
    for t, (r, m) in enumerate(TRANSFORMS):
        f = lambda p: tf_pos(p, r, m)
        if {frozenset((f(2), f(3))), frozenset((f(6), f(7)))} == {frozenset((2, 3)), frozenset((6, 7))}:
            out.append(t)
    return out


KEEP = _keeps()


class Generator:
    def __init__(self):
        lib = patterns.load()
        self.cells = lib["cells"]
        self.trans = lib["trans"]
        self.meta = lib["meta"]
        self.profiles = lib["profiles"]
        c = self.cells
        self.K = np.frombuffer(b"".join(x["K"] for x in c), dtype=np.int8).reshape(len(c), SLOTS)
        self.bpm = np.array([x["bpm"] for x in c])
        self.lv = np.array([LEVELS.index(x["level"]) for x in c])
        self.b50 = np.array([self.meta[x["cid"]]["b50"] for x in c])
        self.onsets = (self.K > 0).sum(1)
        nz = self.K > 0
        ar = np.arange(len(c))
        self.first_slot = np.where(nz.any(1), nz.argmax(1), SLOTS)
        self.last_slot = np.where(nz.any(1), SLOTS - 1 - nz[:, ::-1].argmax(1), -1)
        self.first_touch = self.K[ar, np.minimum(self.first_slot, SLOTS - 1)] == 5
        self.last_touch = self.K[ar, np.maximum(self.last_slot, 0)] == 5
        from . import corpus
        ver = {x["cid"]: int(x["version"][:2]) for x in corpus.load()}
        self.ver = np.array([ver.get(x["cid"], 0) for x in c])
        # DX charts only; pre-DX charts are borrowed from only if they are among the most kept in b50
        self.allowed = (self.ver >= 14) | (self.b50 >= 0.8)
        self.long_slide = np.array([any(n["k"] == "slide" and max(float(z["dur"]) for z in n["slides"]) >= 1.0 for n in x["notes"]) for x in c])
        self.centre_hold = np.array([any(polish.centre_hold(n) for n in x["notes"]) for x in c])
        self.vprior = W_FAV * ((self.ver >= 18) & (self.ver <= 21)) - W_STD * (self.ver < 14)
        key = {(x["cid"], x["h"]): i for i, x in enumerate(c)}
        self.nxt = np.array([key.get((x["cid"], x["h"] + 1), -1) for x in c])
        # density ceilings per level, from official charts (so tuning never turns into note spam)
        self.caps = {}
        for i, lv in enumerate(LEVELS):
            fs = [lib["feats"][cid] for cid, mm in self.meta.items() if cid in lib["feats"] and
                  (mm["level"] == lv or (lv == "15" and mm["level"] == "14+"))]
            k = 1.08 if lv == "15" else 1.0
            self.caps[lv] = (k * float(np.percentile([f["nps"] for f in fs], 88)),
                             k * float(np.percentile([f["peak_nps"] for f in fs], 93)))
        # notes played while a slide is travelling: what 70% of official DX charts of the level stay under
        # (3.3 to 3.6% of onsets; 5.0% for songs without fast runs), the same share the mix guard uses
        self.during_cap = {}
        for lv in LEVELS:
            fs = [lib["feats"][cid]["during_slide"] for cid, mm in self.meta.items() if cid in lib["feats"] and
                  (mm["level"] == lv or (lv == "15" and mm["level"] == "14+")) and int(str(mm.get("version", "14"))[:2]) >= 14]
            self.during_cap[lv] = float(np.percentile(fs, 70)) if fs else 0.035
        self.feats = lib["feats"]
        self.unclear = np.minimum(3.0, clear.cell_faults(c)) if clear.ON else np.zeros(len(c))
        # share of holds, slides and touch notes: the range 70% of official DX charts of the level fall in
        self.mix = {}
        for lv in LEVELS:
            fs = [lib["feats"][cid] for cid, mm in self.meta.items() if cid in lib["feats"] and
                  (mm["level"] == lv or (lv == "15" and mm["level"] == "14+")) and int(str(mm.get("version", "14"))[:2]) >= 14]
            self.mix[lv] = {k: (float(np.percentile([f[k] for f in fs], 15)), float(np.percentile([f[k] for f in fs], 80)))
                            for k in ("r_hold", "r_slide", "r_touch")}
        hp = __import__("os").path.join(__import__("os").path.dirname(patterns.LIB), "cell_hands.npz")
        self.hands = np.load(hp) if __import__("os").path.exists(hp) else None
        sp = corpus.find("slow_ref.json")
        self.slow = __import__("json").load(open(sp)) if __import__("os").path.exists(sp) else None
        self.nll_uni = -np.log(self.trans["uni"])
        self.nll_e2s = -np.log(self.trans["e2s"])
        self.oh = {}

    def hand_pen(self, idx, spb, level):
        """Penalty for phrases that would be jumpy or too fast for the hands at this tempo."""
        if self.hands is None:
            return np.zeros(len(idx))
        h = self.hands
        # a leap counts when the hand has under 0.25 s: 16ths always, 8ths above 120 BPM, quarters above 240
        j = h["j4"][idx] if spb < 0.25 else h["j8"][idx] if spb < 0.5 else h["j16"][idx]
        cap = polish.ref(level, "effort_max", 2, 1.5)
        return W_JUMP * j + W_EFFORT * np.maximum(0.0, h["x"][idx] / spb - cap)

    # ------------------------------------------------------------ pieces --
    def onehot_idx(self, ci):
        v = self.oh.get(ci)
        if v is None:
            k = self.K[ci]
            s = np.nonzero(k)[0]
            v = self.oh[ci] = s * 5 + (k[s] - 1)
        return v

    def seam(self, pa, pb, gap):
        pa = [p for p in pa if p]
        pb = [p for p in pb if p]
        if not pa or not pb:
            return 0.4
        b = ioi_bucket(gap)
        if len(pa) == 1 and len(pb) == 1:
            return self.nll_uni[b][fold(pb[0] - pa[0])]
        if len(pb) == 1:
            return self.nll_e2s[b][min(fold(pb[0] - x) for x in pa)]
        if len(pa) == 1:
            return self.nll_e2s[b][min(fold(x - pa[0]) for x in pb)]
        if gap < 0.2:
            return 2.5 if set(pa) == set(pb) else 0.9
        return 0.5

    def best_transform(self, st, ci, m, spb, rng):
        """Rotation/mirror for cell ci placed at song cell m after beam state st -> (tf, cost)."""
        cell = self.cells[ci]
        head_r, head_p = cell["head"]
        t0 = CELL_BEATS * m
        act = [s for s in st["sus"] if s[1] > t0 + 1e-3]
        slide_pen = 0.0
        for p, e, kind in act:
            if kind == "s":
                slide_pen += 0.6 * sum(1 for r, _ in cell["rel"] if t0 + r < e - 1e-3)
        costs = np.full(16, 1e6)
        has_last = st["last_t"] is not None
        gap = ((t0 + head_r) - st["last_t"]) * spb if has_last else 9.0
        for t in KEEP:
            tp = TFP[t]
            c = self.seam(st["last_p"], [tp[p] for p in head_p], gap) if has_last else 0.0
            for p, e, kind in act:
                if kind == "h":
                    for r, q in cell["rel"]:
                        if q and t0 + r < e + 0.01 and tp[q] == p:
                            c += 4.0
                else:
                    for r, q in cell["rel"]:
                        if q and abs(t0 + r - e) < 0.26 and tp[q] == p:
                            c += 1.5
            costs[t] = c
        costs += rng.random(16) * 0.15
        t = int(np.argmin(costs))
        return t, float(costs[t]) + slide_pen

    # ------------------------------------------------------------ search --
    def generate(self, path, level="13+", density=None, seed=0, bpm=None, offset=None, heldout=False,
                 analysis=None, progress=None, tune=True, mix=None):
        """Chart a song. With tune=True (default) the note density is adjusted until the
        chart's estimated difficulty matches the requested level; pass density to add a
        manual offset on top (0 = neutral)."""
        from . import difficulty
        say = progress or (lambda *_: None)
        say("Analysing audio")
        an = analysis or audio.analyze(path, bpm=bpm, offset=offset)
        song = path
        if analysis is None and bpm is None and tempo.FOLLOW:
            eighths, moving = tempo.follow(an["env"], an["bpm"])
            if eighths is not None:
                say("Following the tempo, which moves")
                an = tempo.steady(an["y"], round(30.0 / float(np.median(np.diff(eighths)))), eighths)
                song = tempo.wav(an["y"])
        spb = 60.0 / an["bpm"]
        say("Listening for note placement")
        P = placement.predict(an, LEVEL_NUM[level], heldout=heldout)
        n = P.shape[0]
        eps = 1e-4
        G0 = np.log(P[:, :, 1:] + eps) - np.log(P[:, :, :1] + eps)                   # (n, 48, 5)
        G0 += CLASS_BIAS                # rarer note kinds lose every argmax otherwise
        G0 += GRID_BIAS[GRID_OF_SLOT][None, :, None]   # fast runs are under-called slot by slot
        # nothing in the first ~0.7 s and the last second of audio
        slot_t = an["offset"] + (np.arange(n * SLOTS) * (CELL_BEATS * spb / SLOTS)).reshape(n, SLOTS)
        # ... and none after the music itself has stopped, where the file runs on in silence
        loud = np.sqrt(np.convolve(an["y"] ** 2, np.ones(audio.SR // 10) / (audio.SR // 10), "same")[::audio.SR // 20])
        over = np.nonzero(loud > 0.02 * np.percentile(loud, 90))[0]
        stop = over[-1] / 20.0 if len(over) else an["duration"]
        dead = (slot_t < 0.7) | (slot_t > min(an["duration"] - 1.0, stop))

        # candidate pool: tempo within range, level within one step
        li = LEVELS.index(level)
        lo, hi = 0.86, 1.18
        rng0 = np.random.default_rng(seed)
        while True:
            pool = np.nonzero(self.allowed & (np.abs(self.lv - li) <= 1) & (self.bpm >= an["bpm"] * lo) & (self.bpm <= an["bpm"] * hi))[0]
            if len(pool) >= 15000 or lo < 0.5:
                break
            lo, hi = lo - 0.06, hi + 0.08
        if len(pool) > 70000:
            pool = np.sort(rng0.choice(pool, 70000, replace=False))
        prior = W_B50 * (self.b50[pool] - 0.5) - W_LEVEL * np.abs(self.lv[pool] - li) - self.hand_pen(pool, spb, level) + self.vprior[pool] - W_CLEAR * clear.TASTE.get(level, 0.6) * self.unclear[pool]
        prior0, w_long, w_centre = prior, (W_LONG0 if LONG_ON else 0.0), (W_CENTRE0 if CENTRE_ON else 0.0)
        mk_prior = lambda wl, wc: prior0 + wl * self.long_slide[pool] - wc * self.centre_hold[pool]
        prior = mk_prior(w_long, w_centre)
        say("Matching %d borrowed phrases to the song" % len(pool))
        O = np.zeros((len(pool), SLOTS * 5), dtype=np.float32)
        r, s = np.nonzero(self.K[pool])
        O[r, s * 5 + self.K[pool][r, s] - 1] = 1.0
        # audio support per slot; fast subdivisions without it are not charted (see polish.SUPPORT)
        pn = (1.0 - P[:, :, 0]).ravel()
        S3 = pn.copy()
        S3[1:] += pn[:-1]
        S3[:-1] += pn[1:]
        S3 = S3.reshape(n, SLOTS)
        ghost = S3 < np.array(polish.SUPPORT)[GRID_OF_SLOT][None, :]
        rep = self._repeats(an, P)
        ctx = {"an": an, "spb": spb, "n": n, "G0": G0, "dead": dead, "pool": pool, "prior": prior, "O": O,
               "rep": rep, "li": li, "seed": seed, "S3": S3, "ghost": ghost, "level": level, "w_long": w_long, "w_centre": w_centre}

        manual = 0.0 if density is None else float(density) - 0.45
        lam, passes, natural, capped = 0.45, 0, None, False
        target = difficulty.TARGET[level]
        cap_nps, cap_peak = self.caps[level]

        hi0 = lambda k: 0.5 * (polish.ref(level, k, 3, 99.0) + polish.ref(level, k, 4, 99.0))
        lo0 = lambda k: 0.5 * (polish.ref(level, k, 0, 0.0) + polish.ref(level, k, 1, 0.0))
        # A song without 16th-note material: charters give such songs more slides and holds and fewer notes
        # (and level 13 far more often than 13+).  Use what official charts of that kind have as the limits.
        live = ~dead[:, 6::12]
        p16 = float((1.0 - P[:, 6::12, 0])[live].mean()) if live.any() else 1.0
        fastest = (30.0 if p16 < SLOW_P16 else 15.0) / an["bpm"]
        slow = self.slow if (self.slow and mix is None and tune and fastest >= self.slow["slow_ioi"]) else None
        if slow:
            mix = {k: tuple(v) for k, v in slow["mix"].items()}
            cap_nps, cap_peak = min(cap_nps, slow["cap_nps"]), min(cap_peak, slow["cap_peak"])
        cap_during = self.during_cap[level]
        if slow and slow.get("cids"):
            fs = [self.feats[c]["during_slide"] for c in slow["cids"] if c in self.feats]
            cap_during = float(np.percentile(fs, 70)) if fs else cap_during
        hi_ = lambda k: min(hi0(k), slow["hi"][k]) if slow and k in slow["hi"] else hi0(k)
        lo_ = lambda k: max(lo0(k), slow["lo"][k]) if slow and k in slow["lo"] else lo0(k)
        cap_p90 = hi_("p90_onsets_per_s")
        cap_eff = hi_("effort_p90")

        def measure(nts):
            f = patterns.chart_features({"notes": nts}) if len(nts) > 60 else None
            if f is None:
                return 10.0, False
            from . import pacing, player
            pm = pacing.metrics(nts)
            hm = player.metrics(nts)
            # never denser, busier or with less breathing room than about 85% of official DX charts of the level
            over = (f["nps"] > cap_nps or f["peak_nps"] > cap_peak or pm["p90_onsets_per_s"] > cap_p90 or hm["effort_p90"] > cap_eff or
                    pm["onsets_per_s"] > hi_("onsets_per_s") or
                    pm["quiet_share"] < lo_("quiet_share") or
                    pm["rest_time_share"] < lo_("rest_time_share"))
            return difficulty.from_features(f), over
        # Mix guard. Songs differ a lot in which kinds of notes they attract: the same settings give one song
        # 8% holds and another 30%. If holds, slides or touches come out as a larger or smaller share than
        # 70% of official DX charts of the level have, lean against it before tuning the level.
        info_mix = {}
        adj = np.zeros(5)

        def lean(nts):
            """Shift the per-kind bias against any share outside the official range.

            Returns 0.0 if nothing moved, otherwise how far outside the chart was: the log ratio to the
            edge of the range for holds, slides and touches, and a smaller amount for long slides, notes
            during slides and centre holds, which later stages can still put right on the finished chart."""
            f = patterns.chart_features({"notes": nts}) if len(nts) > 60 else None
            if f is None:
                return 0.0
            moved, off = False, 0.0
            for key, col in (("r_hold", 2), ("r_slide", 3), ("r_touch", 4)):
                lo, hi = (mix or {}).get(key) or self.mix[level][key]
                edge = hi if f[key] > hi else lo if f[key] < lo else None
                if edge is not None and (f[key] > 0.005 or edge == lo):
                    adj[col] += float(np.clip(np.log(max(edge, 0.01) / max(f[key], 0.01)) / 1.5, -0.6, 0.6)) - (0.05 if edge == hi else -0.05)
                    moved = True
                    off += min(1.0, abs(float(np.log(max(edge, 0.01) / max(f[key], 0.01)))))
            # slides that travel a beat or more, as a share of all slides
            sl = [max(float(z["dur"]) for z in x["slides"]) >= 1.0 for x in nts if x["k"] == "slide" and x.get("slides")]
            share = sum(sl) / len(sl) if sl else 0.0
            if LONG_ON and len(sl) >= 12:
                w = ctx["w_long"]
                if (share > LONG_HI or f["during_slide"] > cap_during) and w > 1e-6:
                    w = max(0.0, w - W_LONG_STEP)           # long slides bring notes played during them
                elif share < LONG_LO and f["during_slide"] <= cap_during and w < W_LONG_MAX - 1e-6:
                    w = min(W_LONG_MAX, w + W_LONG_STEP)
                if w != ctx["w_long"]:
                    ctx["w_long"] = w
                    ctx["prior"] = mk_prior(w, ctx["w_centre"])
                    moved = True
                    off += 2.0 * max(share - LONG_HI, LONG_LO - share, 0.0) + 0.3 * min(1.0, max(0.0, f["during_slide"] / max(cap_during, 1e-3) - 1.0))
            # touch holds on the centre line, per 1000 notes
            centre = 1000.0 * sum(1 for x in nts if polish.centre_hold(x)) / max(1, len(nts))
            if CENTRE_ON and centre > CENTRE_HI and ctx["w_centre"] < W_CENTRE_MAX - 1e-6:
                ctx["w_centre"] = min(W_CENTRE_MAX, ctx["w_centre"] + W_CENTRE_STEP)
                ctx["prior"] = mk_prior(ctx["w_long"], ctx["w_centre"])
                moved = True
                off += 0.1
            info_mix.update({"shares": {k: round(float(f[k]), 3) for k in ("r_hold", "r_slide", "r_touch")}, "bias": [round(float(x), 2) for x in adj[2:]],
                             "long_slides": round(share, 3), "long_bias": round(ctx["w_long"], 2), "during_slides": round(float(f["during_slide"]), 3),
                             "centre_holds_per_1000": round(centre, 1), "centre_bias": round(ctx["w_centre"], 2)})
            ctx["G0"] = G0 + adj
            return max(off, 0.02) if moved else 0.0

        if tune:
            for it in range(4):
                trial, _ = self._stitch(ctx, lam, beam=4, topk=24)
                if not lean(trial):
                    break
                say("Balancing holds, slides and touches (%d)" % (it + 1))
        if tune:
            tried = []
            lo_b, hi_b = -1.5, 2.2
            for it in range(6):
                say("Tuning difficulty to %s (pass %d)" % (level, it + 1))
                notes, _ = self._stitch(ctx, lam, beam=4, topk=24)
                est, over = measure(notes)
                if natural is None:
                    natural = est
                tried.append((lam, est, over))
                passes += 1
                if abs(est - target) < 0.12 and not over:
                    break
                if est < target and not over:
                    lo_b = max(lo_b, lam)
                else:
                    hi_b = min(hi_b, lam)
                if over:
                    nxt = (lo_b + lam) / 2.0 if lo_b > -1.5 else lam - 0.6
                else:
                    if len(tried) >= 2 and abs(tried[-1][1] - tried[-2][1]) > 0.03 and tried[-1][0] != tried[-2][0]:
                        slope = (tried[-1][1] - tried[-2][1]) / (tried[-1][0] - tried[-2][0])
                        slope = min(max(slope, 0.3), 3.0)
                    else:
                        slope = 0.9
                    nxt = lam + (target - est) / slope
                    if hi_b < 2.2 and nxt >= hi_b:
                        nxt = (lam + hi_b) / 2.0
                nxt = min(max(nxt, lo_b + 0.03), hi_b - 0.03)
                if abs(nxt - lam) < 0.04:
                    break
                lam = nxt
            ok = [x for x in tried if not x[2]] or tried
            lam, _, capped = min(ok, key=lambda x: abs(x[1] - target))
            capped = any(x[2] for x in tried) and abs(min(ok, key=lambda x: abs(x[1] - target))[1] - target) > 0.2
        if flow.FLOW and song and __import__("os").path.isfile(str(song)):
            # which 8ths the music plays: long runs of taps are broken where it plays least
            w = flow.pulse(song, an["offset"], an["bpm"], n * CELL_BEATS)
            ctx["pulse"] = lambda t: float(w[min(len(w) - 1, max(0, int(round(float(t) * 2))))])
        say("Stitching the chart")
        # The final pass does more than the tuning passes (placement, breathers after slides, touch gaps),
        # which usually takes a few notes out: check the level once more and correct the density if needed.
        best = None
        dens = []                                   # (density, level, over) of the passes whose mix was settled
        for k in range(7):
            notes, st = self._stitch(ctx, lam + manual, beam=BEAM, topk=TOPK, final=True)
            est_k, over_k = measure(notes) if tune else (0.0, False)
            before, w_before, wc_before = adj.copy(), ctx["w_long"], ctx["w_centre"]
            off_mix = tune and lean(notes)          # the full search borrows other phrases than the tuning passes did
            # a mix outside the official range counts like a miss in level: by as much as it is outside, half a
            # level at most (it used to count half a level however little it was off, which could keep a chart
            # 0.4 under its level in place of one on it with 5.7% holds where 6% is the edge)
            miss = abs(est_k - target) + (1.0 if over_k else 0.0) + (min(0.5, 1.5 * off_mix) if off_mix else 0.0) if tune else 0.0
            if best is None or miss < best[0]:
                best = (miss, notes, st, lam)
            if not tune or k == 6 or (k == 4 and best[0] < 0.2):
                break                               # passes six and seven are only for a chart still off its level
            if off_mix and k < 3:
                say("Balancing holds, slides and touches after the final pass (%d)" % (k + 1))
                passes += 1
                continue
            adj[:] = before
            ctx["G0"] = G0 + adj
            ctx["w_long"], ctx["w_centre"], ctx["prior"] = w_before, wc_before, mk_prior(w_before, wc_before)
            if abs(est_k - target) < 0.15 and not over_k:
                break
            dens.append((lam, est_k, over_k))
            under = [x[0] for x in dens if x[1] < target and not x[2]]
            above = [x[0] for x in dens if x[1] >= target or x[2]]
            # a pass over one of the pacing limits is not used, however near its level: look between it and the
            # densest pass inside the limits (stopping here left a song at 12.8 that can be 13.0)
            if over_k and not under and est_k < target:
                break
            say("Adjusting density after the final pass (%d)" % (k + 1))
            if (k >= 4 or over_k) and under and above:          # one side each: halfway between the nearest two
                nxt = (max(under) + min(above)) / 2.0
            else:
                nxt = min(max(lam + (target - est_k) / 0.9, -1.5), 2.2)
            if abs(nxt - lam) < 0.04:
                break
            lam = nxt
            passes += 1
        _, notes, st, lam = best
        if flow.FLOW and tune:
            say("Settling the taps")
            notes, k = flow.natural(flow.unsplash(notes, (), flow.line(level, "splash: tap on the end button before the slide gets there, % of slides", "p25", 5.0) / 100.0)[0], (), level)
            notes, home_k = flow.stay_home(notes, (), flow.SWITCHES)
            notes, lead_k = flow.lead_right(notes)
            notes, lean_k = flow.open_lean(notes)
            notes, clear_k = clear.settle(notes, level)
            if compact.ON:
                notes, cue_k = compact.recue(notes)
                notes, jump_k = compact.settle(notes, load=compact.LOAD.get(level, 9.0), level=level)
                notes, splash_k = flow.unsplash(notes, (), 0.02)
                under = target - (difficulty.estimate(notes) if len(notes) > 60 else target)
                fill_k = 0
                if compact.LOAD.get(level, 99.0) < 9.0 and under > 0.1 and ctx.get("pulse"):
                    # moving notes for the eyes and hands makes a chart easier: give the loud bars a note or two back
                    notes, fill_k = compact.fuller(notes, ctx["pulse"], an["bpm"], 1 if under < 0.25 else 2)
                back_home = 0
                if compact.LOAD.get(level, 99.0) < 9.0:
                    notes, back_home = compact.stay_home(notes)
                notes, line_k = compact.apart(notes)
                if beat.ON and song and __import__("os").path.isfile(str(song)):
                    # doubles and slides on the beats the song hits, not on the silent ones beside them
                    hit = beat.Song(song, an["offset"], an["bpm"]).hit
                    was = notes
                    notes, beat_k, _ = beat.fix(notes, hit, an["bpm"])
                    notes, back_k = beat.refill(notes, was, hit, an["bpm"])
                    notes, _ = compact.recue(notes)
                    st.setdefault("polish", {}).update(beat=beat_k, beat_refilled=back_k)
                notes, side_k = compact.touch_side(notes)
                notes, eyes_k = compact.eyes_free(notes)
                pace_k = 0
                if beat.ON and song and __import__("os").path.isfile(str(song)):
                    notes, pace_k = compact.level_pace(notes, hit)
                notes, right_k = compact.right_first(notes)
                st.setdefault("polish", {}).update(stars_after_twin_slides=eyes_k, lone_16ths_out=pace_k, runs_right_first=right_k)
                notes, usual_k = flow.natural(notes, (), level, last=True)
                st.setdefault("polish", {}).update(slides_apart=line_k, touches_to_free_side=side_k, slides_kept_on_side=back_home, taps_to_usual_buttons=usual_k)
                st.setdefault("polish", {}).update(cues_moved=cue_k, jumps_settled=jump_k, ends_cleared=splash_k, filled=fill_k)
            notes, _ = polish.legalize(notes, ctx["S3"])
            st.setdefault("polish", {}).update(cleared=clear_k, settled=k, opening_leaned=lean_k, runs_mirrored=lead_k, kept_home=home_k)
        if CENTRE_ON and tune:
            notes, k = polish.centre_cap(notes, ctx["S3"], CENTRE_HI)
            st.setdefault("polish", {})["centre_cap"] = k
            info_mix["centre_holds_per_1000"] = round(1000.0 * sum(1 for x in notes if polish.centre_hold(x)) / max(1, len(notes)), 1)
        if LONG_ON and tune:
            # the version kept is the one nearest the level; if that one has more notes played during slides
            # than the cap, the least supported of them go
            notes, k = polish.slide_quiet(notes, ctx["S3"], cap_during)
            st.setdefault("polish", {})["slide_quiet"] = k
            # and if it has few long slides, short ones run on into the rest that follows them
            notes, k = polish.slide_stretch(notes, spb, LONG_LO)
            st["polish"]["slide_stretch"] = k
            f = patterns.chart_features({"notes": notes}) if len(notes) > 60 else None
            if f is not None:
                sl = [max(float(z["dur"]) for z in x["slides"]) >= 1.0 for x in notes if x["k"] == "slide" and x.get("slides")]
                info_mix.update({"shares": {k_: round(float(f[k_]), 3) for k_ in ("r_hold", "r_slide", "r_touch")},
                                 "long_slides": round(sum(sl) / len(sl), 3) if sl else 0.0, "during_slides": round(float(f["during_slide"]), 3)})
        for o in notes:
            o["sec"] = float(o["t"]) * spb
        est = difficulty.estimate(notes) if len(notes) > 60 else None
        info = {
            "natural_level": natural, "hit_density_ceiling": bool(capped),
            "bpm": an["bpm"], "offset": an["offset"], "duration": an["duration"], "level": level,
            "notes": len(notes), "cells": n, "density": lam + manual, "tune_passes": passes,
            "est_level": est, "target_level": target,
            "sixteenths": p16, "slow_material": ({"charts": slow["charts"], "levels": {k: slow["levels"][k] for k in ("13", "13+", "14") if k in slow["levels"]}} if slow else None),
            "counts": simai.count_notes(notes), "tempo_candidates": an.get("candidates", []),
        }
        info.update(st)
        info["mix"] = info_mix
        info["shown_level"] = shown_level(info)
        if an.get("map") is not None:
            # back to the recording's own time, with the tempo of every bar
            bars = an["map"].bars(an["offset"], max([float(o["t"]) for o in notes] or [0.0]) + 8)
            tempo.place(notes, bars)
            info.update(offset=float(bars[0]), bars=[float(b) for b in bars], duration=float(an["map"].to_real(an["duration"])),
                        tempo_range=[float(240.0 / np.diff(bars).max()), float(240.0 / np.diff(bars).min())])
            __import__("os").remove(song)
        return notes, info

    def _stitch(self, ctx, lam, beam=BEAM, topk=TOPK, final=False):
        """Beam-search the phrase sequence for density offset `lam`. Returns (notes, stats)."""
        an, spb, n, pool, prior, O, rep, li = (ctx[k] for k in ("an", "spb", "n", "pool", "prior", "O", "rep", "li"))
        rng = np.random.default_rng(ctx["seed"])
        G = ctx["G0"] + lam
        G[ctx["ghost"]] = np.minimum(G[ctx["ghost"]], -4.0)
        G[ctx["dead"]] = -12.0
        Gf = G.reshape(n, SLOTS * 5)
        ideal = np.maximum(G.max(2), 0).sum(1)
        tops = []
        for a in range(0, n, 48):
            sc = O @ Gf[a:a + 48].T.astype(np.float32) + prior[:, None]
            if ctx["seed"]:                       # rerolls: shuffle near-ties between equally fitting phrases
                sc += rng.gumbel(0.0, 0.35, size=sc.shape).astype(np.float32)
            k = min(topk, len(pool) - 1)
            idx = np.argpartition(-sc, k, axis=0)[:k]
            for j in range(sc.shape[1]):
                tops.append([(int(pool[i]), float(sc[i, j])) for i in idx[:, j]])
        prior_of = {}

        def static(ci, m):
            p = prior_of.get(ci)
            if p is None:
                p = prior_of[ci] = W_B50 * (self.b50[ci] - 0.5) - W_LEVEL * abs(int(self.lv[ci]) - li) - \
                    float(self.hand_pen(np.array([ci]), spb, ctx["level"])[0]) + float(self.vprior[ci]) + ctx["w_long"] * float(self.long_slide[ci]) - ctx["w_centre"] * float(self.centre_hold[ci])
            return float(Gf[m][self.onehot_idx(ci)].sum()) + p

        beams = [{"score": 0.0, "pick": None, "prev": None, "last_t": None, "last_p": (), "sus": [], "last_touch": False,
                  "used": Counter(), "ci": -1, "tf": 0}]
        for m in range(n):
            exp = []
            base = tops[m]
            for bi, st in enumerate(beams):
                cands = dict(base)
                cont = int(self.nxt[st["ci"]]) if st["ci"] >= 0 else -1
                if cont >= 0 and self.allowed[cont] and abs(self.bpm[cont] - self.bpm[st["ci"]]) < 1e-6:
                    cands[cont] = static(cont, m)
                else:
                    cont = -1
                rci = -1
                if rep[m] >= 0:
                    q = st
                    for _ in range(m - rep[m] - 1):
                        q = q["prev"]
                    rci = q["ci"]
                    if rci >= 0:
                        cands[rci] = static(rci, m)
                # the empty cell
                exp.append((st["score"] + (W_REPEAT * 0.5 if rep[m] >= 0 and rci == -1 else 0.0), bi, -1, 0))
                for ci, sc in cands.items():
                    if sc <= 0 and ci != cont:
                        continue
                    if ci == cont:
                        tf, cost = st["tf"], -W_CONT
                    else:
                        tf, cost = self.best_transform(st, ci, m, spb, rng)
                        cost *= W_SEAM
                        # Going from taps/holds/slides into touches (or back) within an 8th note is the
                        # exception in well-liked charts (1 in 4 / 1 in 5): the eye needs the time.
                        if st["last_t"] is not None and bool(self.first_touch[ci]) != st["last_touch"] and \
                                CELL_BEATS * m + self.first_slot[ci] * CELL_BEATS / SLOTS - st["last_t"] <= 0.5001:
                            cost += W_TEDGE
                    if ci == rci:
                        sc += W_REPEAT
                    else:
                        sc -= W_REUSE * st["used"][ci]
                    exp.append((st["score"] + sc - cost, bi, ci, tf))
            exp.sort(key=lambda x: -x[0])
            seen, new = set(), []
            for score, bi, ci, tf in exp:
                if (ci, tf) in seen:
                    continue
                seen.add((ci, tf))
                st = beams[bi]
                ns = {"score": score, "prev": st, "ci": ci, "tf": tf}
                t0 = CELL_BEATS * m
                if ci >= 0:
                    cell = self.cells[ci]
                    tp = TFP[tf]
                    lr, lp = cell["tailg"]
                    ns["last_t"], ns["last_p"] = t0 + lr, tuple(int(tp[p]) for p in lp)
                    ns["last_touch"] = bool(self.last_touch[ci])
                    ns["sus"] = [s for s in st["sus"] if s[1] > t0 + CELL_BEATS] + \
                                [(int(tp[p]), t0 + e, k) for p, e, k in cell["sus"] if e > CELL_BEATS - 0.25]
                    u = st["used"].copy()
                    u[ci] += 1
                    ns["used"] = u
                else:
                    ns["last_t"], ns["last_p"] = st["last_t"], st["last_p"]
                    ns["last_touch"] = st["last_touch"]
                    ns["sus"] = [s for s in st["sus"] if s[1] > t0 + CELL_BEATS]
                    ns["used"] = st["used"]
                new.append(ns)
                if len(new) >= beam:
                    break
            beams = new
        # unwind
        picks, st = [], beams[0]
        while st["prev"] is not None:
            picks.append((st["ci"], st["tf"]))
            st = st["prev"]
        picks.reverse()

        notes, sources = [], Counter()
        achieved = 0.0
        run, runs, run_id = 0, [], 0
        phrases = []                       # [beam transform, [(source note, song cell, source cell)]] per borrowed run
        for m, (ci, tf) in enumerate(picks):
            if ci < 0:
                run = 0
                continue
            cell = self.cells[ci]
            achieved += float(Gf[m][self.onehot_idx(ci)].sum())
            sources[cell["cid"]] += 1
            prev = picks[m - 1] if m else (-1, 0)
            if prev[0] >= 0 and self.nxt[prev[0]] == ci and prev[1] == tf:
                run += 1
            else:
                if run:
                    runs.append(run)
                run = 1
                run_id += 1
                phrases.append([tf, []])
            phrases[-1][1] += [(nt, m, cell) for nt in cell["notes"]]
        if run:
            runs.append(run)

        def place(nt, m, cell, tf, rid):
            r_, mir = TRANSFORMS[tf]
            o = dict(tf_note(nt, r_, mir))
            o["t"] = Fraction(CELL_BEATS * m) + (nt["t"] - CELL_BEATS * cell["h"])
            o["bpm"] = an["bpm"]
            o["sec"] = float(o["t"]) * spb
            o["cell"] = m
            o["run"] = rid
            return o
        # Rotate/mirror every phrase so the hands arrive where the phrase expects them: play the
        # phrase with the two-handed simulator from wherever the hands are and keep the easiest fit.
        from . import player, handlm, orient
        use_lm = final and handlm.model() is not None
        def lay(force_flip):
            """Flip every phrase into place and polish.  force_flip turns the decision about the opening
            as a whole around (mirror it where the first pass did not, and the reverse)."""
            notes = []
            hands, held = None, []             # held: (button, end time) of long notes still down
            prev_end = -9.0
            n_right = n_left = 0               # sided notes placed so far
            placed, opened, flipped = [], False, False    # phrases as placed; opening looked at as a whole? mirrored?
            prev_ph, hands_prev = None, None   # the phrase before this one and the hands it started from
            for rid, (tf0, items) in enumerate(phrases):
                best = None
                t_first = float(Fraction(CELL_BEATS * items[0][1]) + (items[0][0]["t"] - CELL_BEATS * items[0][2]["h"])) * spb
                if use_lm and W_ORIENT and not opened and notes and t_first - notes[0]["sec"] >= INTRO_S:
                    # The opening as a whole.  Phrases are flipped one at a time, each fitted to the hands the one
                    # before left behind, so a first phrase that parks the right hand (on a hold in the middle, say)
                    # can leave the left hand playing the whole opening.  If the opening reads better mirrored by
                    # more than OPEN_FLIP bits, everything so far is mirrored and the chart goes on from there.
                    opened = True
                    if (orient.opening(notes, INTRO_S) < -OPEN_FLIP) != bool(force_flip):
                        placed = [[tf_note(o, 0, True) for o in ph_] for ph_ in placed]
                        notes = [o for ph_ in placed for o in ph_]
                        hands = None
                        for ph_ in placed:
                            hands_prev = hands
                            hands = player.simulate(ph_, beam=min(5, player.BEAM), start=hands)["hands"]
                        prev_ph = placed[-1]
                        held = [(tf_pos(b_, 0, True), e_) for b_, e_ in held]
                        n_right, n_left = n_left, n_right
                        flipped = True
                live = [(b_, e_) for b_, e_ in held if e_ > t_first]
                cands = []
                for tf in KEEP:
                    ph = [place(nt, m, cell, tf, rid) for nt, m, cell in items]
                    ph.sort(key=lambda x: x["sec"])
                    cands.append((tf, ph))
                # how usual is each note's place, given what was just played? (learned from well-liked DX charts)
                bits = handlm.surprise_many([ph for _, ph in cands], prefix=notes[-60:]) if use_lm else None
                # ... and does it read the right way round? (the placement model cannot tell left from right)
                way = orient.bits([ph for _, ph in cands], prefix=notes[-60:]) if use_lm and W_ORIENT else None
                fresh = t_first - prev_end >= 1.0 * spb             # the phrase opens the chart or follows a breather
                # A hold in the middle of the screen that the phrase before left down can be on either hand, and
                # which one depends on what this phrase asks for: play the two phrases together, so that the
                # simulator can give that hold to the hand this phrase does not need.
                joint = bool(prev_ph) and any(o["k"] in ("hold", "thold") and abs(player.pos_of(o["p"])[0]) < 0.05
                                              and o["sec"] + float(o.get("dur", 0)) * spb > t_first + 0.1 for o in prev_ph)
                base_cost = player.simulate(prev_ph, beam=min(5, player.BEAM), start=hands_prev)["cost"] if joint else 0.0
                for k, (tf, ph) in enumerate(cands):
                    if joint:
                        sim = player.simulate(prev_ph + ph, beam=min(5, player.BEAM), start=hands_prev)
                        cost = sim["cost"] - base_cost - (0.4 if tf == tf0 else 0.0)
                    else:
                        sim = player.simulate(ph, beam=min(5, player.BEAM), start=hands)
                        cost = sim["cost"] - (0.4 if tf == tf0 else 0.0)
                    cost += 6.0 * sum(1 for o in ph for b_, e_ in live if o["p"] == b_ and o["sec"] < e_ + 0.05)
                    xs = [player.pos_of(o["p"])[0] for o in ph if not o.get("nohead")]
                    surplus = sum(1 for x in xs if x > 0.05) - sum(1 for x in xs if x < -0.05)
                    if use_lm:
                        cost = W_PHYS * cost + W_LM * float(bits[k].sum())
                        if way is not None:
                            cost -= W_ORIENT * (W_ORIENT_INTRO if t_first < INTRO_S else 1.0) * float(way[k].sum())
                        # Right-hand lead. Well-liked DX charts open on the right two times in three and start
                        # phrases and streams there more often than not, while staying balanced overall.
                        first = [player.pos_of(o["p"])[0] for o in ph if abs(o["sec"] - ph[0]["sec"]) < 1e-4]
                        lead = 1 if all(x > 0.05 for x in first) else -1 if all(x < -0.05 for x in first) else 0
                        cost -= W_LEAD * lead * (2.0 if not notes else W_FRESH if fresh else 0.2) + W_RIGHT_BITS * surplus
                        # streams (4+ single taps a 16th apart) begin on the right 58% of the time
                        run, st_lead = [], 0
                        for o in ph + [None]:
                            if o is not None and o["k"] == "tap" and run and o["sec"] - run[-1]["sec"] <= 0.2501 * spb + 1e-4 \
                                    and o["sec"] - run[-1]["sec"] > 1e-4:
                                run.append(o)
                                continue
                            if len(run) >= 4:
                                x0 = player.pos_of(run[0]["p"])[0]
                                st_lead += 1 if x0 > 0.05 else -1 if x0 < -0.05 else 0
                            run = [o] if o is not None and o["k"] == "tap" else []
                        cost -= W_STREAM * st_lead
                        # Leading right must not add up to a right-heavy chart: official charts are 50.3% right overall.
                        # The opening may lean further (about 55% right), but not without limit.
                        # (The opening is decided by its first phrase, which is flipped as a whole before this term
                        # applies: a chart opens right-led or left-led, there is no half-way.)
                        if n_right + n_left >= 8:
                            nr = sum(1 for x in xs if x > 0.05)
                            nl = sum(1 for x in xs if x < -0.05)
                            dev = (n_right + nr - n_left - nl) / float(n_right + n_left + nr + nl) - (0.10 if t_first < INTRO_S else 0.01)
                            cost += W_BAL * (nr + nl) * dev * dev
                        if t_first < INTRO_S:
                            # Openings: the first note is on the right in 71% of well-liked charts, the first hold or
                            # slide in 66%, and right-heavier openings outnumber left-heavier ones 1.6 to 1.
                            lng = [player.pos_of(o["p"])[0] for o in ph if o["k"] in ("hold", "slide")]
                            cost -= W_RIGHT_INTRO * surplus + (0.5 * W_LEAD * (1 if lng[0] > 0.05 else -1 if lng[0] < -0.05 else 0) if lng else 0.0)
                    else:
                        cost -= W_RIGHT * surplus
                    if DEBUG_OPEN and final and t_first < 12.0:
                        print("   phrase %d cand %s joint %s cost %.2f sim %.2f lm %.2f way %.2f: %s" % (
                            rid, tf, joint, cost, sim["cost"] - base_cost, float(bits[k].sum()) if bits is not None else 0, float(way[k].sum()) if way is not None else 0,
                            " ".join("%s%s" % (o["k"][0] if o["k"] != "tap" else "", o["p"]) for o in ph[:12])), flush=True)
                    if best is None or cost < best[0]:
                        best = (cost, ph, sim["hands"])
                hands_prev = hands
                _, ph, hands = best
                prev_ph = ph
                for o in ph:
                    if not o.get("nohead"):
                        x_ = player.pos_of(o["p"])[0]
                        n_right += x_ > 0.05
                        n_left += x_ < -0.05
                notes += ph
                placed.append(ph)
                prev_end = max([prev_end] + [o["sec"] + (float(o.get("dur", 0)) * spb if o["k"] != "slide" else
                                             max(float(s_["delay"] + s_["dur"]) for s_ in o["slides"]) * spb) for o in ph])
                held = [(b_, e_) for b_, e_ in held if e_ > ph[-1]["sec"]] + \
                       [(o["p"], o["sec"] + float(o.get("dur", 0)) * spb) for o in ph if o["k"] == "hold"]
            notes = repair(notes)
            notes, pol = polish.run(notes, ctx["S3"], spb, ctx["level"], final=final, pulse=ctx.get("pulse"))
            return notes, pol, flipped

        notes, pol, flipped = lay(False)
        if use_lm and W_ORIENT:
            # The opening of the finished chart, looked at once more.  The check inside lay() sees the opening
            # before the polish stages have moved its notes, and only over ten seconds.  Here: who plays it
            # (left-led: the right hand under 40% of its notes, which 6% of well-liked charts do, or more than
            # 40% of them in one run by the left hand alone; lopsided the other way: over 62%), and whether its
            # first five or ten seconds would read better mirrored (polish.opening_bits; the polish stage open_way
            # has already mirrored the opening as a block where that was enough).  If any of that is so, lay the
            # chart out again with the opening mirrored and keep the better one.
            def opening_grade(nts):
                m = polish.opening_hands(nts, INTRO_S)
                return (2 if polish.left_led(m) else 1 if polish.lopsided(m) else 0), polish.opening_bits(nts, m), m
            g0 = opening_grade(notes)
            pol["opening_bits"] = round(g0[1], 2)
            if g0[0] or g0[1] < 0.0:
                alt = lay(True)
                g1 = opening_grade(alt[0])
                if alt[2] != flipped and (g1[0] < g0[0] or (g1[0] == g0[0] and g1[1] > g0[1] + polish.OPEN_GAIN) or
                                          (g0[0] == 2 and g1[0] == 2 and g1[2][0] > g0[2][0] + 0.05)):
                    notes, pol, flipped = alt
                    pol["opening_bits"] = round(g1[1], 2)
        if final:
            pol["opening_flipped"] = int(flipped)
        stats = {
            "polish": pol,
            "fit": achieved / max(1e-6, float(ideal.sum())),
            "mean_phrase_cells": float(np.mean(runs)) if runs else 0.0,
            "sources": [(self.meta[c]["title"], k) for c, k in sources.most_common(8)],
            "n_sources": len(sources), "repeated_cells": int((rep >= 0).sum()),
        }
        return notes, stats

    def _repeats(self, an, P):
        """For each song cell: an earlier cell holding the same music (or -1)."""
        import librosa
        n = P.shape[0]
        spb = 60.0 / an["bpm"]
        chroma = librosa.feature.chroma_stft(y=an["y"], sr=audio.SR, n_fft=2048, hop_length=512)
        fps = audio.SR / 512
        edges = np.clip(((an["offset"] + np.arange(n + 1) * CELL_BEATS * spb) * fps).astype(int), 0, chroma.shape[1] - 1)
        ch = np.stack([chroma[:, a:max(b, a + 1)].mean(1) for a, b in zip(edges[:-1], edges[1:])])
        ch = ch - ch.mean(1, keepdims=True)
        ch /= np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9
        pn = 1 - P[:, :, 0]
        z = pn - pn.mean(1, keepdims=True)
        z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
        C = 0.5 * (ch @ ch.T) + 0.5 * (z @ z.T)
        B = C.copy()                       # block similarity over 4 consecutive cells
        for j in (1, 2, 3):
            B[j:, j:] += C[:-j, :-j]
        B /= 4.0
        rep = np.full(n, -1)
        busy = pn.sum(1) > 1.0
        for m in range(11, n):
            if not busy[m]:
                continue
            cand = [mp for mp in range(3 + (m % 2), m - 7, 2) if B[m, mp] > 0.80]
            if cand:
                rep[m] = cand[0]
        return rep


def repair(notes):
    """Remove physical conflicts created where phrases from different charts meet."""
    notes = sorted(notes, key=lambda x: (x["t"], x["k"] != "slide", x["k"] != "hold"))
    out, holds = [], {}          # holds: button -> (end, note)
    i = 0
    while i < len(notes):
        j = i
        while j < len(notes) and notes[j]["t"] == notes[i]["t"]:
            j += 1
        t = float(notes[i]["t"])
        grp, seen = [], set()
        for nt in notes[i:j]:
            p = nt["p"]
            if p in seen:
                continue
            if isinstance(p, int) and p in holds and holds[p][0] > t - 0.01:
                end, h = holds[p]
                if h.get("cell") == nt.get("cell"):
                    pass                                  # authored that way
                elif t - 0.25 - float(h["t"]) >= 0.5:
                    h["dur"] = t - 0.25 - float(h["t"])   # let go a 16th early
                    holds.pop(p)
                else:
                    continue                              # no room: drop the new note
            seen.add(p)
            grp.append(nt)
        btn = [x for x in grp if isinstance(x["p"], int)]
        if len(btn) > 2:                                  # two hands
            keep = sorted(btn, key=lambda x: (x["k"] == "tap", x.get("cell", 0)))[:2]
            grp = [x for x in grp if not isinstance(x["p"], int) or any(x is k for k in keep)]
        for nt in grp:
            if nt["k"] == "hold" and isinstance(nt["p"], int):
                holds[nt["p"]] = (t + nt.get("dur", 0.0), nt)
        out.extend(grp)
        i = j
    return out


def shown_level(info):
    """The level written into the chart file: the one asked for, unless the song could not carry it (no
    16th-note runs, or the density ceiling was hit).  Then it is the level at or under it that the chart
    reads nearest to, so the label says what the chart plays like.  The estimator reads official charts of
    songs without fast runs about 0.3 under their level, which is allowed for."""
    from . import difficulty
    lv, est = info.get("level"), info.get("est_level")
    order = ["13", "13+", "14", "14+", "15"]
    if est is None or lv not in order or not (info.get("slow_material") or info.get("hit_density_ceiling")):
        return lv
    est = float(est) + (0.3 if info.get("slow_material") else 0.0)
    return min(order[:order.index(lv) + 1], key=lambda k: abs(difficulty.TARGET[k] - est))


def to_maidata(notes, info, title="Untitled", artist="", designer="autochart"):
    body = tempo.write_chart(notes, info["bars"]) if info.get("bars") else simai.write_chart(notes, info["bpm"])
    lv = info.get("shown_level") or info["level"]
    return ("&title=%s\n&artist=%s\n&wholebpm=%g\n&first=%.4f\n&des=%s\n"
            "&lv_5=%s\n&des_5=%s\n&inote_5=%s\n" % (title, artist, info["bpm"], info["offset"], designer, lv, designer, body))

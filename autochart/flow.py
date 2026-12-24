"""What a player reported with their second recording (2026-12-15), one stage per complaint.

  hold_runs     single holds back to back ("intro hold spin", "multiple holds going up"): every second one becomes a
                tap for the other hand, and holds of an 8th become taps.  Official level 13: longest run 3, 4% of holds.
  second_star   a star that lands while another slide is being traced and has to be traced the moment that one ends
                ("the second slider caught me off guard"): it becomes a tap.  Official charts: almost never.
  breathe       long unbroken runs of 8ths ("too many taps, the song does not need that many"): the offbeats the
                music plays least go, so that no run is longer than a few notes.
  on_beat       slides that travel half a beat in under a quarter of a second ("a bit too fast", "the tap that ends
                the slide should come on the beat"): they get a full beat, and the hand that traces them is left alone
                until half a beat after the end.  Official charts have as many fast ones; this is the player's taste.
  share_out     one hand playing three or more single notes in a row, then the other ("left hand for everything, then
                right hand for everything"), taps on or beside the button a slide ends on ("might cause splash"):
                the taps are laid out again, changing as few as possible.  Official: 20% of singles in such blocks.

Every stage leaves alone what lies in `keep`, a list of (from, to) in seconds: parts the player praised.  In `calm`,
a list of the same kind, the stages go further than official charts ask for: parts where the player said there is too
much, or that it is too fast.
  stay_home     taps and holds that pull a hand quickly and far onto the other hand's half ("hand switches feel awkward"): they
                move to where the hands are.  Official charts have more; this is the player's taste.

FLOW=0 switches them all off.  tools/video2_ref.py measures all of it against official charts.
"""
import math
import os
from fractions import Fraction

from . import feel, player, rules

FLOW = bool(int(os.environ.get("FLOW", 1)))
FAST = 0.26                # seconds: an 8th at 115 BPM or quicker counts as quick
SHORT = 0.25               # seconds: a slide or hold shorter than this is a short one
key = lambda n: (n["sec"], str(n["p"]))


def _spb(n):
    return 60.0 / n.get("bpm", 120.0)


def _kept(t, keep):
    return any(a - 1e-3 <= t <= b + 1e-3 for a, b in keep or ())


def _btn(p):
    return p if isinstance(p, int) else None


def _near(a, b):
    return a is not None and b is not None and (a - b) % 8 in (0, 1, 7)


def _tap(n, p=None):
    o = {k: v for k, v in n.items() if k not in ("dur", "slides")}
    o["k"] = "tap"
    if p is not None:
        o["p"] = p
    return o


def _moments(notes):
    out = []
    for i, n in enumerate(notes):
        if out and abs(notes[out[-1][0]]["sec"] - n["sec"]) < 0.004:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _end(n):
    """When the hand that plays a note is free again."""
    if n["k"] in ("hold", "thold"):
        return n["sec"] + float(n["dur"]) * _spb(n)
    if n["k"] == "slide":
        return max(n["sec"] + (float(z["delay"]) + float(z["dur"])) * _spb(n) for z in n["slides"])
    return n["sec"]


def _trace(n):
    """(start, end) of the time a slide is traced."""
    s = _spb(n)
    return (min(n["sec"] + float(z["delay"]) * s for z in n["slides"]), max(n["sec"] + (float(z["delay"]) + float(z["dur"])) * s for z in n["slides"]))


# -------------------------------------------------------------------------------------------- hold runs

RUN_HOLDS = 3


def _hold_runs(notes):
    runs, cur, prev = [], [], None
    for g in _moments(notes):
        n = notes[g[0]]
        if len(g) == 1 and n["k"] == "hold" and isinstance(n["p"], int):
            if prev is not None and abs(n["sec"] - prev) < 0.12:
                cur.append(g[0])
            else:
                runs.append(cur)
                cur = [g[0]]
            prev = _end(n)
        else:
            runs.append(cur)
            cur, prev = [], None
    runs.append(cur)
    return [r for r in runs if len(r) >= RUN_HOLDS]


WALKS = ((1, 2, 3, 4, 3, 2), (4, 3, 2, 1, 2, 3), (3, 2), (2, 3), (3, 4), (4, 3), (3, 3, 2, 2), (2, 2, 3, 3), (3,))


def hold_runs(notes, keep=()):
    """Runs of three or more single holds: hold (right), tap (left), hold, tap, on facing or neighbouring buttons, or
    the same buttons as taps if they are slow; whichever official charts would most likely use there (handlm.py)."""
    from . import handlm
    notes = sorted((dict(n) for n in notes), key=key)
    done = 0
    for r in _hold_runs(notes):
        if any(_kept(notes[i]["sec"], keep) for i in r):
            continue
        short = float(notes[r[0]]["dur"]) * _spb(notes[r[0]]) < SHORT

        def lay(walk, shift):
            out = []
            for j, i in enumerate(r):
                q = walk[(j // 2) % len(walk)]
                p = q if j % 2 == 0 else min(8, max(5, 9 - q + shift))
                out.append(_tap(notes[i], p) if short or j % 2 else dict(notes[i], p=p))
            return out
        ways = [lay(w, d) for w in WALKS for d in (0, -1, 1)]
        if min(notes[b]["sec"] - notes[a]["sec"] for a, b in zip(r, r[1:])) >= 0.3:
            ways.append([_tap(notes[i]) for i in r])           # slow enough for one hand: the same way round, as taps
        pre = [n for n in notes[max(0, r[0] - 60):r[0]]]
        post = notes[r[-1] + 1:r[-1] + 6]
        free = [w for w in ways if not any(n["p"] == m["p"] and _end(n) > m["sec"] - 0.05 for n in pre for m in w)
                and not (pre and w[0]["sec"] - pre[-1]["sec"] < 0.5 and w[0]["p"] == pre[-1]["p"])] or ways
        if handlm.model() is not None:
            bits = [float(b.sum()) for b in handlm.surprise_many([w + post for w in free], prefix=pre)]
            # one pair of buttons for the whole run is the least unusual of all and the dullest: at least two steps
            rank = lambda k: bits[k] + (4.0 if len({n["p"] for n in free[k]}) < 4 and len(r) > 4 else 0.0)
            best = free[min(range(len(free)), key=rank)]
        else:
            best = free[0]
        for n, i in zip(best, r):
            notes[i] = dict(n, _fix=len(r) > 4)
            done += 1
    return notes, done


def short_holds(notes, keep=(), share=0.217, calm=()):
    """Holds under a quarter of a second, above the share official charts have: taps, the shortest first, those that
    touch another hold before the rest."""
    notes = sorted((dict(n) for n in notes), key=key)
    H = [i for i, n in enumerate(notes) if n["k"] == "hold"]
    sh = [i for i in H if _end(notes[i]) - notes[i]["sec"] < SHORT]
    room = [i for i in sh if not _kept(notes[i]["sec"], keep)]
    ends = {round(_end(notes[i]), 2) for i in H}
    room.sort(key=lambda i: (round(notes[i]["sec"], 2) not in ends, _end(notes[i]) - notes[i]["sec"], i))
    done, n_h, n_s = 0, len(H), len(sh)
    for i in sorted(room, key=lambda i: not _kept(notes[i]["sec"], calm)):
        if n_s <= share * max(1, n_h) and not _kept(notes[i]["sec"], calm):
            break
        notes[i] = _tap(notes[i])
        done, n_h, n_s = done + 1, n_h - 1, n_s - 1
    return notes, done


# -------------------------------------------------------------------------------------------- second star


def second_star(notes, keep=()):
    """A star landing during another slide's trace, to be traced as that one ends or before: a tap instead."""
    notes = sorted((dict(n) for n in notes), key=key)
    done = 0
    S = [i for i, n in enumerate(notes) if n["k"] == "slide"]
    for a in S:
        if notes[a]["k"] != "slide":
            continue
        a0, a1 = _trace(notes[a])
        for b in S:
            n = notes[b]
            if b == a or n["k"] != "slide" or _kept(n["sec"], keep) or not a0 + 0.01 < n["sec"] < a1 - 0.01:
                continue
            notes[b] = _tap(n)
            done += 1
    return notes, done


def lone_slides(notes, spans):
    """In `spans`: of two slides where the second star lands before the first is traced to its end, the first becomes a
    tap; so does a slide that is still fast (it had no room for a full beat) with another star within two beats."""
    notes = sorted((dict(n) for n in notes), key=key)
    done = 0
    for i, n in enumerate(notes):
        if n["k"] != "slide" or not _kept(n["sec"], spans):
            continue
        a, b = _trace(n)
        S = [m["sec"] for j, m in enumerate(notes) if m["k"] == "slide" and j != i]
        if any(n["sec"] + 0.01 < t < b - 0.01 for t in S) or (b - a < SHORT and any(0.01 < abs(t - n["sec"]) <= 2.05 * _spb(n) for t in S)):
            notes[i] = _tap(n)
            done += 1
    return notes, done


def own_side(notes, spans):
    """In `spans`: a tap or hold the simulator gives to the hand from the other half goes to the mirrored button."""
    notes = sorted((dict(n) for n in notes), key=key)
    sim = player.simulate(notes)
    done = 0
    for m in sim["moves"]:
        n = notes[m["i"]]
        if m["kind"] == "slide" or n["k"] not in ("tap", "hold") or not isinstance(n["p"], int) or not _kept(n["sec"], spans):
            continue
        if (n["p"] <= 4) == (m["hand"] == 1):
            continue
        q = 9 - n["p"]
        a, b = n["sec"] - 0.05, _end(n) + 0.05
        if any(o is not n and _btn(o["p"]) == q and o["sec"] < b and _end(o) > a for o in notes):
            continue
        n["p"] = q
        done += 1
    return notes, done


HOME = {1: 4, 4: 1, 5: 8, 8: 5, 2: 4, 3: 1, 6: 8, 7: 5}


def home_slides(notes, spans):
    """In `spans`: a straight slide that ends on the other half, when the hand that traces it has to play again within
    a beat: it ends on the hand's own half instead."""
    notes = sorted((dict(n) for n in notes), key=key)
    done = 0
    for i, n in enumerate(notes):
        if n["k"] != "slide" or not _kept(n["sec"], spans) or len(n["slides"]) != 1 or len(n["slides"][0]["segs"]) != 1 or n["slides"][0]["segs"][0][0] != "L":
            continue
        p, q = n["p"], n["slides"][0]["segs"][0][-1]
        if not isinstance(p, int) or not isinstance(q, int) or (p <= 4) == (q <= 4):
            continue
        b = _trace(n)[1]
        if any(m["k"] == "slide" and j != i and abs(m["sec"] - n["sec"]) < 0.004 for j, m in enumerate(notes)):
            continue                                           # a pair of slides is a figure of its own
        if not any(b - 0.01 < m["sec"] <= b + 1.01 * _spb(n) for m in notes):
            continue
        z = dict(n["slides"][0], segs=[("L", HOME[p])])
        if any(m["sec"] > n["sec"] + 0.01 and m["sec"] < b + 0.02 and m["p"] == HOME[p] for m in notes):
            continue
        notes[i] = dict(n, slides=[z])
        done += 1
    return notes, done


# -------------------------------------------------------------------------------------------- breathe


def pulse(path, offset, bpm, beats):
    """How strongly the music plays each 8th of the song: the attack there and, as much again, the average attack at the
    same place in the four bars before and after (a groove repeats; a single hit may be a stray)."""
    import librosa
    import numpy as np
    y, sr = librosa.load(path, sr=22050, mono=True)
    harm, perc = librosa.effects.hpss(y)
    env = []
    for x, lo, hi in ((perc, 30, 200), (perc, 200, 2000), (perc, 4000, 10000), (harm, 150, 3000)):
        m = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024, hop_length=128, n_mels=48, fmin=lo, fmax=hi)
        m = librosa.power_to_db(m, ref=np.max, top_db=60)
        e = np.maximum(0.0, np.diff(m, axis=1, prepend=m[:, :1])).mean(0)
        env.append(e / max(1e-6, np.percentile(e, 99)))
    e = np.mean(env, 0)
    fr = sr / 128.0
    n = int(beats * 2) + 2
    at = np.zeros(n)
    for q in range(n):
        c = int((offset + q * 30.0 / bpm) * fr)
        at[q] = e[max(0, c - 5):c + 6].max() if 0 <= c < len(e) else 0.0
    out = np.zeros(n)
    for q in range(n):
        same = [at[k] for k in range(q - 32, q + 33, 8) if 0 <= k < n]
        out[q] = 0.5 * at[q] + 0.5 * float(np.mean(same))
    return out


def _streams(notes):
    """Unbroken runs of moments under FAST apart, as lists of moments."""
    out, cur = [], []
    for g in _moments(notes):
        if cur and notes[g[0]]["sec"] - notes[cur[-1][0]]["sec"] >= FAST:
            out.append(cur)
            cur = []
        cur.append(g)
    if cur:
        out.append(cur)
    return out


def stream_share(notes, least=8):
    s = [len(r) for r in _streams(notes)]
    return sum(x for x in s if x >= least) / max(1, sum(s))


def pickups(notes, spans):
    """In `spans`: a lone plain tap off the 8ths, less than 0.15 s before the next note, goes."""
    notes = sorted((dict(n) for n in notes), key=key)
    G = _moments(notes)
    dead = set()
    for k, g in enumerate(G[:-1]):
        n = notes[g[0]]
        f = float(n["t"]) * 2
        back = n["sec"] - notes[G[k - 1][0]]["sec"] if k else 9.0
        if len(g) == 1 and n["k"] == "tap" and not n.get("br") and _kept(n["sec"], spans) and abs(f - round(f)) > 0.01 and notes[G[k + 1][0]]["sec"] - n["sec"] < 0.15 < back:
            dead.add(g[0])
    return [n for i, n in enumerate(notes) if i not in dead], len(dead)


def breathe(notes, weight, keep=(), longest=5, share=None, span=None):
    """Break long runs of 8ths by taking out the offbeat single tap the music supports least.

    weight(t in beats) says how strongly the music plays there.  No run stays longer than `longest` moments where that
    can be had from plain taps; with `share`, only until no more than that part of the chart lies in runs of eight
    or more, longest runs first."""
    notes = sorted((dict(n) for n in notes), key=key)
    done = 0
    dead = set()
    runs = sorted(_streams(notes), key=len, reverse=True)
    for r in runs:
        if len(r) <= longest:
            break
        if span is not None:
            r = [g for g in r if span[0] <= notes[g[0]]["sec"] <= span[1]]
        if share is not None and stream_share([n for i, n in enumerate(notes) if i not in dead]) <= share:
            break

        def can(g):
            n = notes[g[0]]
            f = (float(n["t"]) * 2) % 2
            return len(g) == 1 and n["k"] == "tap" and not n.get("br") and not n.get("_fix") and abs(f - round(f)) < 1e-3 and round(f) % 2 == 1 and not _kept(n["sec"], keep)
        a = 0
        while len(r) - a > longest:
            # the note to go: among the third to the (longest + 1)-th of what is left, not the very last
            win = [k for k in range(a + 1, min(a + longest + 1, len(r) - 1)) if can(r[k])]
            if not win:
                later = [k for k in range(a + longest + 1, len(r) - 1) if can(r[k])]
                if not later:
                    break
                win = later[:1]

            def right(k):
                """Does the run set off again on the right?  (Where the music is about as quiet, cut there.)"""
                g = r[k + 1]
                return len(g) > 1 or (isinstance(notes[g[0]]["p"], int) and notes[g[0]]["p"] <= 4)
            k = min(win, key=lambda k: (weight(float(notes[r[k][0]]["t"])) - 0.03 * (k - a) - 0.2 * right(k), k))
            dead.add(r[k][0])
            done += 1
            a = k + 1
    return [n for i, n in enumerate(notes) if i not in dead], done


# -------------------------------------------------------------------------------------------- slides on the beat


def _chain(notes, i):
    """Is this star one of three or more that follow each other a beat or less apart?"""
    S = [n["sec"] for n in notes if n["k"] == "slide"]
    b = _spb(notes[i]) * 1.05
    t = notes[i]["sec"]
    up = [s for s in S if 1e-3 < s - t <= 2 * b]
    down = [s for s in S if 1e-3 < t - s <= 2 * b]
    link = lambda xs: 0 if not xs or min(xs, key=lambda s: abs(s - t)) is None or abs(min(xs, key=lambda s: abs(s - t)) - t) > b else len(set(round(x, 3) for x in xs))
    return link(up) + link(down) >= 2


def on_beat(notes, keep=(), share=0.0, speed=9.0, calm=()):
    """Fast slides that end between beats end on the next beat instead.  The hand that traces them plays nothing from
    the start of the trace until half a beat after its end: its plain taps there go (two at most).  Slides in a chain
    (umiyuri) are left to ease.chain_ease.  Stops when at most `share` of the slides are fast.

    In `calm` also slides of any length faster than `speed` radii a second, offbeat taps of the other hand during the
    trace go too, and a star that would start as this one ends becomes its partner's single note."""
    notes = sorted((dict(n) for n in notes), key=key)
    done = cut = 0

    def fast(n):
        a, b = _trace(n)
        return b - a < SHORT or (_kept(n["sec"], calm) and b - a < 0.9 and feel.slide_speed(n) > speed + 1.0)
    todo = [(n["sec"], n["p"]) for n in notes if n["k"] == "slide" and fast(n) and not _kept(n["sec"], keep)]
    total = max(1, sum(n["k"] == "slide" for n in notes))
    left = sum(n["k"] == "slide" and fast(n) for n in notes)

    def urgent(x):
        """Those with a note right at their end come first."""
        n = next(m for m in notes if m["sec"] == x[0] and m["p"] == x[1])
        e = _trace(n)[1]
        g = min([m["sec"] - e for m in notes if m["sec"] > e - 0.02] or [9.0])
        return (g > 0.05, g > 0.3, x[0])
    for t, p in sorted(todo, key=lambda x: (not _kept(x[0], calm), urgent(x))):
        easy = _kept(t, calm)
        if left <= share * total and not easy:
            break
        i = next((j for j, n in enumerate(notes) if n["sec"] == t and n["p"] == p and n["k"] == "slide"), None)
        if i is None or (_chain(notes, i) and not easy):
            continue
        n, s = notes[i], _spb(notes[i])
        lo = [j for j, m in enumerate(notes) if m["sec"] >= t - 5.0][0]
        hi = len([m for m in notes if m["sec"] <= t + 6.0])
        sl = notes[lo:hi]
        sim = player.simulate(sl)
        hands = {m["hand"] for m in sim["moves"] if m["kind"] == "slide" and m["i"] == i - lo}
        if easy and len(n["slides"]) == 1 and isinstance(n["p"], int):
            hands = {int(n["p"] <= 4)}                         # the hand that taps the star traces it
        if not hands:
            continue
        e0 = float(n["t"]) + max(float(z["delay"]) + float(z["dur"]) for z in n["slides"])
        best = None
        for e in (int(e0 + 1e-3) + 1, int(e0 + 1e-3) + 2):
            if abs(e0 - round(e0)) < 1e-3 and e == round(e0):
                continue
            new = dict(n, slides=[dict(z, dur=Fraction(e - float(n["t"]) - float(z["delay"])).limit_denominator(96)) for z in n["slides"]])
            a, b = _trace(new)
            if not 0 < b - a <= 1.01 or b - a < SHORT - 1e-3:
                continue
            if feel.slide_speed(new) > speed and e == int(e0 + 1e-3) + 1 and len(n["slides"]) == 1:
                continue
            by = {}
            for m in sim["moves"]:
                if m["kind"] != "slide":
                    by.setdefault(m["i"], m["hand"])
            gone, ok, aside = set(), True, {}
            for j, m in enumerate(sl):
                if j == i - lo or not a - 0.01 < m["sec"] < b + 0.45 * s:
                    continue
                if easy and m["k"] == "tap" and not m.get("br") and m["sec"] < b - 0.01 and abs(float(m["t"]) - round(float(m["t"]))) > 0.01 and not any(
                        abs(x["sec"] - m["sec"]) < 0.004 and x is not m for x in sl):
                    gone.add(j)
                    continue
                q = _btn(n["slides"][0]["segs"][-1][-1])
                if by.get(j) not in hands and len(n["slides"]) == 1 and m["k"] == "tap" and abs(m["sec"] - b) < 0.02 and m["p"] != q and _near(m["p"], q) and (m["p"] <= 4) != (q <= 4):
                    aside[j] = dict(m, p=2 if m["p"] <= 4 else 7)  # the other hand's note as the slide arrives: further off
                    continue
                if by.get(j) in hands or (_btn(m["p"]) is not None and m["sec"] < b + 0.02 and any(_near(m["p"], _btn(z["segs"][-1][-1])) for z in n["slides"])):
                    pair = any(abs(x["sec"] - m["sec"]) < 0.004 and x is not m for x in sl)
                    if not (m["k"] == "tap" or (easy and pair and m["k"] == "slide" and _trace(m)[1] - _trace(m)[0] < SHORT)) or (m.get("br") and not (easy and pair)) or m.get("_fix") or _kept(m["sec"], keep):
                        ok = False
                        break
                    gone.add(j)
            on = {round(float(sl[j]["t"]), 3) for j in gone if abs(float(sl[j]["t"]) - round(float(sl[j]["t"]))) < 0.01}
            if ok and any(not any(round(float(m["t"]), 3) == x and j not in gone for j, m in enumerate(sl)) for x in on if x >= e - 0.01 or x % 2 < 0.01):
                ok = False                                     # a strong beat would be left empty
            if not ok or len(gone) > (4 if easy else 2):
                continue
            trial = [new if j == i - lo else aside.get(j, m) for j, m in enumerate(sl) if j not in gone]
            if _bad(trial) > _bad(sl):
                continue
            from . import ease
            if len(ease.rushed(trial, player.simulate(trial))) > len(ease.rushed(sl, sim)):
                continue
            best = (trial, len(gone))
            break
        if best is None:
            continue
        notes[lo:hi] = best[0]
        done, cut, left = done + 1, cut + best[1], left - 1
    return notes, done, cut


def _bad(ns):
    return sum(1 for x in rules.check(ns) if x["sev"] >= 1)


# -------------------------------------------------------------------------------------------- share out

KEEP_COST = float(os.environ.get("FLOW_KEEP", 0.8))        # what moving one tap costs
WIDTH = 160


def blocks(notes, sim=None):
    """(single notes in one-hand blocks of three or more, all single notes), 8ths or faster; chords do not end a block."""
    notes = sorted(notes, key=key)
    sim = sim or player.simulate(notes)
    seq = {}
    for m in sim["moves"]:
        if m["kind"] != "slide":
            seq.setdefault(round(m["t"], 3), set()).add(m["hand"])
    out, cur, hand, last = [], 0, None, None
    for t in sorted(seq):
        if last is not None and t - last > FAST:
            out.append(cur)
            cur, hand = 0, None
        if len(seq[t]) == 1:
            h = next(iter(seq[t]))
            if h == hand:
                cur += 1
            else:
                out.append(cur)
                cur, hand = 1, h
        last = t
    out.append(cur)
    return sum(b for b in out if b >= 3), sum(out)


LEAD = float(os.environ.get("FLOW_LEAD", "1.2"))


def left_starts(notes):
    """Streams (four or more single ring notes under 0.17 s apart) that start on the left half; official: 42%."""
    out, run = 0, []
    for g in _moments(notes) + [None]:
        n = notes[g[0]] if g is not None and len(g) == 1 and isinstance(notes[g[0]]["p"], int) else None
        if n is not None and run and n["sec"] - run[-1]["sec"] < 0.17:
            run.append(n)
            continue
        out += len(run) >= 4 and run[0]["p"] > 4
        run = [n] if n is not None else []
    return out


def share_out(notes, keep=(), span=None):
    """Lay the taps out again, each hand on its own half, so that single notes alternate; the fewest changes that do it.

    A beam search over the moments of the chart.  Holds, slides and touch notes stay where they are and keep the hand
    the simulator gives them; breaks may move like taps."""
    notes = sorted((dict(n) for n in notes), key=key)
    sim = player.simulate(notes)
    hand = {}
    for m in sim["moves"]:
        if m["kind"] != "slide":
            hand.setdefault(m["i"], m["hand"])
    for g in _moments(notes):
        s = [i for i in g if notes[i]["k"] == "slide" and isinstance(notes[i]["p"], int)]
        if len(s) == 1 and all(notes[i]["k"] == "tap" for i in g if i != s[0]) and (span is None or span[0] <= notes[s[0]]["sec"] <= span[1]):
            h, t = int(notes[s[0]]["p"] <= 4), notes[s[0]]["sec"]
            if not any(m["hand"] == h and m["kind"] != "tap" and m["i"] != s[0] and notes[m["i"]]["sec"] < t < _end(notes[m["i"]]) + 0.1 for m in sim["moves"]):
                was = hand.get(s[0], h)
                hand[s[0]] = h
                if was != h:
                    for m in sim["moves"]:
                        if m["kind"] == "slide" and m["i"] == s[0] and len(notes[s[0]]["slides"]) == 1:
                            m["hand"] = h
    trace = [(m["hand"],) + _trace(notes[m["i"]]) + (notes[m["i"]],) for m in sim["moves"] if m["kind"] == "slide"]
    held = [(hand.get(i, 1), n["sec"], _end(n)) for i, n in enumerate(notes) if n["k"] in ("hold", "thold")]
    ends = [(n["sec"], _trace(n)[0], _trace(n)[1], _btn(z["segs"][-1][-1])) for n in notes if n["k"] == "slide" for z in n["slides"]]
    for g in _moments(notes):
        # a tap on the star's own button as the trace sets off belongs to the slide, and so does its partner
        if any(notes[i]["k"] == "tap" and abs(notes[i]["sec"] - _trace(n)[0]) < 0.02 and notes[i]["p"] == n["p"] for i in g for n in notes if n["k"] == "slide" and abs(n["sec"] - notes[i]["sec"]) < 3.0):
            for i in g:
                notes[i]["_fix"] = notes[i].get("_fix", 2)
    wait = [(m["hand"], notes[m["i"]]["sec"], _trace(notes[m["i"]])[0]) for m in sim["moves"] if m["kind"] == "slide"]
    G = _moments(notes)
    lone = [len(g) == 1 and isinstance(notes[g[0]]["p"], int) for g in G]
    gaps = [notes[b[0]]["sec"] - notes[a[0]]["sec"] for a, b in zip(G, G[1:])]
    lead = {G[i][0] for i in range(len(G) - 3) if all(lone[i:i + 4]) and max(gaps[i:i + 3]) < 0.17 and (i == 0 or gaps[i - 1] >= 0.17 or not lone[i - 1])}
    HALF = {1: (1, 2, 3, 4), 0: (5, 6, 7, 8)}
    # state: (cost, last button (left, right), last time, presses in a row per hand, last single's hand, length of its block, plan)
    states = [(0.0, (7, 2), (-9.0, -9.0), (0, 0), None, 0, None)]
    T0 = -9.0
    for g in G:
        t = notes[g[0]]["sec"]
        quick = t - T0 < FAST
        T0 = t
        free = [i for i in g if notes[i]["k"] == "tap" and isinstance(notes[i]["p"], int) and not notes[i].get("_fix") and not _kept(t, keep) and
                (span is None or span[0] <= t <= span[1])]
        fixed = [i for i in g if i not in free]
        busy = [0.0, 0.0]
        for h, a, b in held:
            if a + 1e-3 < t < b - 1e-3:
                busy[h] += 30.0
        here = {}
        for h, a, b in wait:
            if a + 0.01 < t < b - 0.01:
                busy[h] += 1.5                                 # away from the star and back before it sets off
        for h, a, b, n in trace:
            q = _btn(n["slides"][0]["segs"][-1][-1])
            if a - 0.01 < t < b - 0.01:
                busy[h] += 12.0
            elif b - 0.01 <= t < b + 0.45 * _spb(n):
                busy[h] += 5.0
            elif b <= t < b + 0.95 * _spb(n) and q is not None and (q <= 4) != (h == 1):
                busy[h] += 2.5                                 # it has to come back from the other half first
            if a - 0.01 < t < b + 2.0 * _spb(n) and _btn(n["slides"][0]["segs"][-1][-1]) is not None:
                here[h] = (_btn(n["slides"][0]["segs"][-1][-1]), b)

        def where(p):
            c = 0.0
            for a, s0, e, q in ends:
                if q is None or not a + 0.01 < t < e + 0.02:
                    continue
                if p == q:
                    c += 4.0
                elif t > e - 0.02 and _near(p, q):
                    c += 2.5
            return c
        fh = {}
        for i in fixed:
            h = hand.get(i, 1 if player.pos_of(notes[i]["p"])[0] > 0 else 0)
            fh.setdefault(h, i)
        if len(free) == 0:
            opts = [()]
        elif len(free) == 1:
            side = [h for h in (1, 0) if h not in fh] or [0, 1]
            opts = [((h, p),) for h in side for p in HALF[h]]
        else:
            i, j = free[:2]
            right_first = notes[i]["p"] in HALF[1]
            opts = [((1, a), (0, b)) if right_first else ((0, b), (1, a)) for a in HALF[1] for b in HALF[0]]
        new = []
        for cost, pos, tm, row_, lh, bl, plan in states:
            pos2 = list(pos)
            for h, (q, b) in here.items():
                if tm[h] < b <= t:
                    pos2[h] = q
            for o in opts:
                c = cost
                P, T, R = list(pos2), list(tm), list(row_)
                plays = set(fh)
                for h, i in fh.items():
                    q = _btn(notes[i]["p"])
                    if q is not None:
                        d = abs(q - pos2[h])
                        d = min(d, 8 - d)
                        dt = t - tm[h]
                        if d == 0:
                            c += 1.3 if dt < FAST else 0.35 if dt < 0.45 else 0.0
                        elif d >= 2 and dt < 1.0:
                            c += (0.35 if d == 2 else 1.5) * min(2.0, 0.4 / max(dt, 0.1))
                        P[h] = q
                    T[h] = t
                for (h, p), i in zip(o, free):
                    plays.add(h)
                    if p != notes[i]["p"]:
                        c += 0.5 * KEEP_COST if span is not None else KEEP_COST
                    c += busy[h] + where(p)
                    dt = t - tm[h]
                    d = abs(p - pos2[h])
                    d = min(d, 8 - d)
                    if d == 0:
                        c += 1.3 if dt < FAST else 0.35 if dt < 0.45 else 0.0
                    elif d >= 2 and dt < 1.0:
                        c += (0.35 if d == 2 else 1.5) * min(2.0, 0.4 / max(dt, 0.1))
                    if len(o) == 1 and not fh and quick:
                        x = abs(p - pos2[1 - h])
                        if min(x, 8 - x) <= 1 and t - tm[1 - h] < FAST:
                            c += 0.5                           # fingers of both hands side by side
                    P[h], T[h] = p, t
                if len(o) == 2:
                    a, b = o[0][1], o[1][1]
                    x = abs(a - b)
                    c += 0.0 if a + b == 9 else 0.15
                    if min(x, 8 - x) == 1:
                        c += 0.35
                for h in (0, 1):
                    R[h] = (R[h] + 1 if quick else 1) if h in plays else 0
                    if h in plays and free:
                        c += 0.0 if R[h] <= 2 else 0.8 * (R[h] - 2)
                L, B = lh, bl
                if not quick:
                    L, B = None, 0
                if len(plays) == 1:
                    h = next(iter(plays))
                    if not quick and free and h == 0:
                        c += 0.6                               # a run of notes sets off on the right
                    if free and h == 0 and g[0] in lead:
                        c += LEAD                              # and so does a fast one, also out of plain 8ths
                    B = B + 1 if h == L else 1
                    L = h
                    if free:
                        c += 0.0 if B == 1 else 0.5 if B == 2 else 3.0 if B == 3 else 5.0
                new.append((c, tuple(P), tuple(T), tuple(R), L, B, (plan, o)))
        new.sort(key=lambda s: s[0])
        seen, states = set(), []
        for s in new:
            k = (s[1], s[3], s[4], s[5])
            if k in seen:
                continue
            seen.add(k)
            states.append(s)
            if len(states) >= WIDTH:
                break
    plan = states[0][6]
    picks = []
    while plan is not None:
        plan, o = plan
        picks.append(o)
    picks.reverse()
    out = [dict(n) for n in notes]
    moved = 0
    for g, o in zip(G, picks):
        t = notes[g[0]]["sec"]
        free = [i for i in g if notes[i]["k"] == "tap" and isinstance(notes[i]["p"], int) and not notes[i].get("_fix") and not _kept(t, keep) and
                (span is None or span[0] <= t <= span[1])]
        for (h, p), i in zip(o, free):
            if out[i]["p"] != p:
                out[i]["p"] = p
                moved += 1
    for n in out:
        if n.get("_fix") == 2:
            n.pop("_fix")
    return sorted(out, key=key), moved


def share_spots(notes, keep=(), share=0.21, least=3, reach=1.6):
    """share_out only around one-hand blocks, the longest first, until no more than `share` of the single notes are in
    blocks of three or more (official level 13: 20%).  A spot that breaks a rule or rushes a hand is put back."""
    from . import ease
    notes = sorted((dict(n) for n in notes), key=key)
    moved, tried = 0, set()
    for _ in range(80):
        sim = player.simulate(notes)
        a, b = blocks(notes, sim)
        if a <= share * max(1, b):
            break
        seq = {}
        for m in sim["moves"]:
            if m["kind"] != "slide":
                seq.setdefault(round(m["t"], 3), set()).add(m["hand"])
        B, cur, hand, last = [], [], None, None
        for t in sorted(seq):
            if last is not None and t - last > FAST:
                B.append(cur)
                cur, hand = [], None
            if len(seq[t]) == 1:
                h = next(iter(seq[t]))
                if h != hand:
                    B.append(cur)
                    cur, hand = [], h
                cur.append(t)
            last = t
        B.append(cur)
        B = [x for x in B if len(x) >= least and (x[0], x[-1]) not in tried and not any(_kept(t, keep) for t in x)]
        if not B:
            break
        x = max(B, key=lambda x: (len(x), -x[0]))
        tried.add((x[0], x[-1]))
        lo = next(i for i, n in enumerate(notes) if n["sec"] >= x[0] - 5.0)
        hi = sum(n["sec"] <= x[-1] + 5.0 for n in notes)
        sl = notes[lo:hi]
        s0 = player.simulate(sl)
        new, k = share_out(sl, keep, span=(x[0] - reach, x[-1] + reach))
        s1 = player.simulate(new)
        if x[0] - notes[0]["sec"] <= 10.0:
            # the opening keeps its lean to the right hand
            from . import polish
            was, now = polish.opening_hands(notes)[0], polish.opening_hands(notes[:lo] + new + notes[hi:])[0]
            if now < was - 1e-6 and now < OPEN_RIGHT:
                continue
        if not k or left_starts(new) > left_starts(sl) or blocks(new, s1)[0] >= blocks(sl, s0)[0] or _bad(new) > _bad(sl) or len(ease.rushed(new, s1)) > len(ease.rushed(sl, s0)):
            continue
        notes[lo:hi] = new
        moved += k
    return notes, moved


def hits(ns):
    """Plain taps on the button a slide ends on between its star and the arrival, or beside it as it arrives."""
    E = [(i, n["sec"], _trace(n)[1], _btn(z["segs"][-1][-1])) for i, n in enumerate(ns) if n["k"] == "slide" for z in n["slides"]]
    out = []
    for i, a, b, q in E:
        if q is None:
            continue
        for j, m in enumerate(ns):
            if m["sec"] > b + 0.02:
                break
            if j != i and m["k"] == "tap" and isinstance(m["p"], int) and m["sec"] > a + 0.02 and (m["p"] == q or (abs(m["sec"] - b) < 0.02 and _near(m["p"], q))):
                out.append(j)
    return out


ODD = float(os.environ.get("FLOW_ODD", 3.0))               # bits: a note less usual than this is looked at
CROWD = (4, 5)                                             # where the model would otherwise send every other note


def natural(notes, keep=(), level=None, rounds=3, gain=0.8, last=False):
    """Taps settle on the button of their own half that official charts would most likely use there (handlm.py).

    The stages above pick places by reach alone, which leaves shapes charters rarely write.  Only notes over ODD bits
    are looked at: with a lower line everything drifts to the two bottom buttons, the commonest there are.  Hands stay
    as they are: no tap changes halves or hands.  A move has to make the note and what follows it at least `gain` bits less unusual, and may
    not repeat a button within an 8th, land on a slide's end, rush a hand, lengthen a one-hand block or break a rule.
    last: the second time, after the steps that add and move notes; a button that comes back within 0.25 s is a trill and stays."""
    from . import ease, handlm
    if handlm.model() is None:
        return notes, 0
    notes = sorted((dict(n) for n in notes), key=key)
    moved = 0
    for _ in range(rounds):
        s = handlm.surprise(notes)
        did = 0
        for i in sorted(range(len(notes)), key=lambda i: -s[i]):
            n = notes[i]
            if s[i] < ODD:
                break
            if n["k"] != "tap" or not isinstance(n["p"], int) or n.get("_fix") or _kept(n["sec"], keep):
                continue
            t = n["sec"]
            if any(m["k"] == "slide" and m["p"] == n["p"] and abs(_trace(m)[0] - t) < 0.02 for m in notes[max(0, i - 25):i]):
                continue
            lo = max(0, i - 60)
            pre = [m for m in notes[lo:i + 8] if m["sec"] < t - 1e-4]
            now = [m for m in notes[max(0, i - 4):i + 5] if abs(m["sec"] - t) < 1e-4 and m is not n]
            post = [m for m in notes[i:i + 12] if t + 1e-4 < m["sec"] <= t + 1.6][:7]
            half = (1, 2, 3, 4) if n["p"] <= 4 else (5, 6, 7, 8)
            near_t = {m["p"] for m in notes[max(0, i - 8):i + 9] if m is not n and abs(m["sec"] - t) < 0.45}
            held = {m["p"] for m in pre if _end(m) > t - 0.05}
            if last and any(m["p"] == n["p"] and 0.01 < abs(m["sec"] - t) < 0.25 for m in notes[max(0, i - 8):i + 9]):
                continue
            opts = [q for q in half if q != n["p"] and q not in near_t and q not in held]
            if not opts:
                continue
            order = lambda p: sorted(now + [dict(n, p=p)], key=key) + post
            bits = [float(b.sum()) for b in handlm.surprise_many([order(q) for q in [n["p"]] + opts], prefix=pre)]
            k = min(range(1, len(bits)), key=lambda k: bits[k] + (0.7 if opts[k - 1] in CROWD else 0.0))
            if bits[k] > bits[0] - gain:
                continue
            a = next(j for j, m in enumerate(notes) if m["sec"] >= t - 4.0)
            b = sum(m["sec"] <= t + 4.0 for m in notes)
            sl = notes[a:b]
            tr = [dict(m, p=opts[k - 1]) if j == i - a else m for j, m in enumerate(sl)]
            s0, s1 = player.simulate(sl), player.simulate(tr)
            who = lambda sim: next((m["hand"] for m in sim["moves"] if m["i"] == i - a), None)
            if who(s1) != who(s0):
                continue
            if last:                                               # nothing the steps in between have settled may come back
                from .compact import _judge
                (j0, e0), (j1, e1) = _judge(sl, s0, t), _judge(tr, s1, t)
                if any(y > x for x, y in zip(j0, j1)) or e1 > max(0.3, e0) + 1e-6:
                    continue
            if len(hits(tr)) > len(hits(sl)) or _bad(tr) > _bad(sl) or len(ease.rushed(tr, s1)) > len(ease.rushed(sl, s0)) or blocks(tr, s1)[0] > blocks(sl, s0)[0]:
                continue
            from . import blind
            if len(blind.stacks(tr)) > len(blind.stacks(sl)) or len(blind.arm_cover(tr, s1)) > len(blind.arm_cover(sl, s0)):
                continue
            notes[i] = dict(n, p=opts[k - 1])
            did += 1
        moved += did
        notes = sorted(notes, key=key)
        if not did:
            break
    return notes, moved


OPEN_RIGHT = 0.52


def open_lean(notes, seconds=10.0, most=4):
    """The first ten seconds lean a little to the right hand (the player's wish; official median 50%): single taps of
    the left hand cross over, the least unusual ones first, while it plays more than its share."""
    from . import ease, handlm, polish
    notes = sorted((dict(n) for n in notes), key=key)
    moved = 0
    for _ in range(most):
        m0 = polish.opening_hands(notes, seconds)
        if m0[0] >= OPEN_RIGHT - 0.02 or m0[2] < 6:
            break
        t0 = notes[0]["sec"]
        hi = sum(n["sec"] <= t0 + seconds + 4.0 for n in notes)
        sl = notes[:hi]
        s0 = player.simulate(sl)
        left = {m["i"] for m in s0["moves"] if m["kind"] != "slide" and m["hand"] == 0}
        base = (_bad(sl), len(ease.rushed(sl, s0)), blocks(sl, s0)[0], len(hits(sl)), max([m["effort"] for m in s0["moves"] if not m["flag"]] or [0.0]))
        b0 = float(handlm.surprise(sl).sum()) if handlm.model() is not None else 0.0
        best = None
        for i, n in enumerate(sl):
            alone = not any(j != i and abs(m["sec"] - n["sec"]) < 0.004 for j, m in enumerate(sl))
            if i == 0 or i not in left or n["k"] != "tap" or not isinstance(n["p"], int) or not alone or n["sec"] > t0 + seconds:
                continue
            for p in (1, 2, 3, 4):
                if any(m["p"] == p and j != i and m["sec"] - 0.21 < n["sec"] < _end(m) + 0.21 for j, m in enumerate(sl)):
                    continue
                tr = [dict(n, p=p) if j == i else m for j, m in enumerate(sl)]
                m1 = polish.opening_hands(tr, seconds)
                if m1[0] <= m0[0] + 1e-6 or _bad(tr) > base[0] or len(hits(tr)) > base[3]:
                    continue
                s1 = player.simulate(tr)
                if len(ease.rushed(tr, s1)) > base[1] or blocks(tr, s1)[0] > base[2] + 1 or max([m["effort"] for m in s1["moves"] if not m["flag"]] or [0.0]) > max(base[4], 0.5) + 0.05:
                    continue
                c = float(handlm.surprise(tr).sum()) - b0 if handlm.model() is not None else 0.0
                if best is None or c < best[0]:
                    best = (c, tr)
        if best is None or best[0] > 3.0:
            break
        notes[:hi] = best[1]
        moved += 1
    return sorted(notes, key=key), moved


SWITCHES = 0.012           # quick far presses on the other hand's half, per press (official 10th percentile: 0.027)


def far_switches(notes, sim=None):
    """Presses that send a hand quickly (under 0.45 s) and far (over the radius) onto the other hand's half, as
    [(note index, hand)].  Official level 13: 27 to 88 per 1000 presses, median 56."""
    sim = sim or player.simulate(notes)
    out = []
    for m in sim["moves"]:
        x = player.pos_of(notes[m["i"]]["p"])[0]
        if m["kind"] != "slide" and abs(x) > 0.3 and (x > 0) != (m["hand"] == 1) and m["avail"] < 0.45 and m["d"] > 1.0:
            out.append((m["i"], m["hand"]))
    return out


def stay_home(notes, keep=(), share=0.0):
    """The player's "hand switches feel awkward", over the whole song: a tap or hold that pulls a hand quickly and far
    onto the other half moves to where the hands are, together with its partner or the tap before it, the least unusual
    way that makes nothing else worse.  Stops at `share` of the presses."""
    from itertools import product
    from . import ease, handlm
    notes = sorted((dict(n) for n in notes), key=key)
    moved, tried = 0, set()
    free = lambda n: n["k"] in ("tap", "hold") and isinstance(n["p"], int) and not _kept(n["sec"], keep)
    while True:
        F = [(i, h) for i, h in far_switches(notes) if not _kept(notes[i]["sec"], keep)]
        if len(F) <= share * len(notes):
            break
        todo = [i for i, h in F if round(notes[i]["sec"], 3) not in tried]
        if not todo:
            break
        t = notes[todo[0]]["sec"]
        tried.add(round(t, 3))
        lo = next(i for i, n in enumerate(notes) if n["sec"] > t - 5.0)
        hi = next((i for i, n in enumerate(notes) if n["sec"] > t + 4.0), len(notes))
        was = notes[lo:hi]
        here = [i for i, n in enumerate(was) if abs(n["sec"] - t) < 0.004]
        prev = max([n["sec"] for n in was if n["sec"] < t - 0.004] or [-9.0])
        before = [i for i, n in enumerate(was) if abs(n["sec"] - prev) < 0.004]
        A, B = [i for i in here if free(was[i])], [i for i in before if free(was[i])]
        s0 = player.simulate(was)

        def judge(ns, s):
            e = [m["effort"] for m in s["moves"] if not m["flag"]]
            return (_bad(ns), len(ease.rushed(ns, s)), len(hits(ns)), sum(x > 0.5 for x in e), blocks(ns, s)[0])
        j0, f0 = judge(was, s0), len(far_switches(was, s0))
        b0 = float(handlm.surprise(was).sum()) if handlm.model() is not None else 0.0
        best = None
        for idx in ([A] if A else []) + ([A + B] if B and len(A + B) <= 3 else []):
            for ps in product(range(1, 9), repeat=len(idx)):
                new = list(was)
                for i, q in zip(idx, ps):
                    new[i] = dict(was[i], p=q)
                if any(a is not b and a["p"] == b["p"] and (abs(a["sec"] - b["sec"]) < 0.004 or
                                                            (a["sec"] < b["sec"] < _end(a) + 0.1 and a["k"] != "tap") or (b["sec"] < a["sec"] < _end(b) + 0.1 and b["k"] != "tap"))
                       for b in (new[i] for i in idx if new[i]["p"] != was[i]["p"]) for a in new):
                    continue
                s1 = player.simulate(new)
                if len(far_switches(new, s1)) >= f0 or any(x > y for x, y in zip(judge(new, s1), j0)):
                    continue
                c = (float(handlm.surprise(new).sum()) - b0 if handlm.model() is not None else 0.0) + 0.5 * sum(q != was[i]["p"] for i, q in zip(idx, ps))
                c += 1.5 * sum(m["i"] in idx and (player.pos_of(new[m["i"]]["p"])[0] > 0) != (m["hand"] == 1) for m in s1["moves"] if m["kind"] != "slide")
                if best is None or c < best[0]:
                    best = (c, new)
            if best is not None and best[0] < 2.0:
                break
        if best is not None and best[0] < 6.0:
            moved += sum(a["p"] != b["p"] for a, b in zip(was, best[1]))
            notes[lo:hi] = best[1]
            notes.sort(key=key)
    return notes, moved


def lead_right(notes, keep=(), share=0.58):
    """Fast runs (four or more single taps under 0.17 s apart) set off on the right as often as in official charts
    (58%): a run that starts on the left is mirrored whole where that makes nothing harder, least unusual first."""
    from . import ease, handlm, polish
    notes = sorted((dict(n) for n in notes), key=key)

    def runs(ns):
        out, run = [], []
        for g in _moments(ns) + [None]:
            i = g[0] if g is not None and len(g) == 1 and isinstance(ns[g[0]]["p"], int) else None
            if i is not None and run and ns[i]["sec"] - ns[run[-1]]["sec"] < 0.17:
                run.append(i)
                continue
            if len(run) >= 4:
                out.append(run)
            run = [i] if i is not None else []
        return out
    R = runs(notes)
    need = math.ceil(share * len(R)) - sum(notes[r[0]]["p"] <= 4 for r in R)
    if need <= 0:
        return notes, 0
    cand = []
    for r in R:
        if notes[r[0]]["p"] <= 4 or any(notes[i]["k"] != "tap" or _kept(notes[i]["sec"], keep) for i in r):
            continue
        lo = next(i for i, n in enumerate(notes) if n["sec"] > notes[r[0]]["sec"] - 5.0)
        hi = next((i for i, n in enumerate(notes) if n["sec"] > notes[r[-1]]["sec"] + 4.0), len(notes))
        was = notes[lo:hi]
        inside = set(r)
        new = [dict(n, p=9 - n["p"]) if i + lo in inside else n for i, n in enumerate(was)]
        if any(a["p"] == b["p"] and a is not b and a["sec"] - 0.1 < b["sec"] < _end(a) + 0.1 for a in new for b in new if b["k"] == "tap" and (a["k"] != "tap")):
            continue
        s0, s1 = player.simulate(was), player.simulate(new)
        top = lambda s: max([m["effort"] for m in s["moves"] if not m["flag"]] or [0.0])
        hard = lambda s: sum(m["effort"] > 0.6 for m in s["moves"])
        if _bad(new) > _bad(was) or top(s1) > max(top(s0), 0.6) + 0.02 or hard(s1) > hard(s0) or len(ease.rushed(new, s1)) > len(ease.rushed(was, s0)) or \
                blocks(new, s1)[0] > blocks(was, s0)[0] + 1 or len(hits(new)) > len(hits(was)):
            continue
        c = float(handlm.surprise(new).sum() - handlm.surprise(was).sum()) / len(r) if handlm.model() is not None else 0.0
        if c < 1.0:
            cand.append((c, r))
    done = 0
    for c, r in sorted(cand, key=lambda x: x[0])[:need]:
        for i in r:
            notes[i] = dict(notes[i], p=9 - notes[i]["p"])
        done += 1
    return sorted(notes, key=key), done


def unsplash(notes, keep=(), share=0.0):
    """A plain tap on the button a slide ends on, between the star and the arrival, or right beside it as the slide
    arrives, moves along its own half, until no more than `share` of the slides have one."""
    from . import ease
    notes = sorted((dict(n) for n in notes), key=key)
    moved, tried = 0, set()
    n_sl = max(1, sum(len(n["slides"]) for n in notes if n["k"] == "slide"))

    for _ in range(200):
        H = hits(notes)
        if len(H) <= share * n_sl:
            break
        H = [j for j in H if (round(notes[j]["sec"], 3), notes[j]["p"]) not in tried and not _kept(notes[j]["sec"], keep)]
        if not H:
            break
        j = H[0]
        m = notes[j]
        tried.add((round(m["sec"], 3), m["p"]))
        if any(n["k"] == "slide" and n["p"] == m["p"] and abs(_trace(n)[0] - m["sec"]) < 0.02 for n in notes):
            continue                                           # the tap that sets a slide off
        lo = next(i for i, n in enumerate(notes) if n["sec"] >= m["sec"] - 5.0)
        hi = sum(n["sec"] <= m["sec"] + 5.0 for n in notes)
        sl = notes[lo:hi]
        s0 = player.simulate(sl)
        base = (_bad(sl), len(ease.rushed(sl, s0)), blocks(sl, s0)[0], len(hits(sl)))
        half = (1, 2, 3, 4) if m["p"] <= 4 else (5, 6, 7, 8)
        best = None
        for p in half:
            if p == m["p"]:
                continue
            c = abs(p - m["p"]) + sum(1.5 for n in sl if n["p"] == p and 0 < abs(n["sec"] - m["sec"]) < 0.45)
            if best is not None and c >= best[0]:
                continue
            trial = [dict(n, p=p) if i == j - lo else n for i, n in enumerate(sl)]
            if any(n["p"] == p and i != j - lo and n["sec"] - 0.05 < m["sec"] < _end(n) + 0.05 for i, n in enumerate(sl)) or len(hits(trial)) >= base[3]:
                continue
            s1 = player.simulate(trial)
            if _bad(trial) > base[0] or len(ease.rushed(trial, s1)) > base[1] or blocks(trial, s1)[0] > base[2]:
                continue
            best = (c, trial)
        if best is not None:
            notes[lo:hi] = best[1]
            moved += 1
    return sorted(notes, key=key), moved


def clean(notes):
    for n in notes:
        n.pop("_fix", None)
    return notes


# -------------------------------------------------------------------------------------------- all of it

_REF = None


def line(level, name, q, default):
    """A value of data/video2_ref.json: what official DX charts of the level have (q: p10, p25, p50, p75, p90)."""
    global _REF
    if _REF is None:
        import json
        from . import corpus
        path = corpus.find("video2_ref.json")
        _REF = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    v = _REF.get("off " + str(level), {}).get(name)
    return v[("p10", "p25", "p50", "p75", "p90").index(q)] if v else default


def run(notes, weight, level=None, keep=(), calm=(), longest=4, settle=True):
    """Every stage, in order (settle=False: without the last one, `natural`, which is slow).  weight(t in beats): how strongly the music plays there.  Returns (notes, what changed)."""
    did = {}
    if not FLOW:
        return notes, did
    say = lambda k, v: did.__setitem__(k, did.get(k, 0) + v)
    fast = line(level, "slides: travel under 0.25 s, %", "p10" if calm else "p25", 60.0) / 100.0
    runs = line(level, "taps: onsets in unbroken runs of 8 or more 8ths, %", "p50", 40.0) / 100.0
    short = line(level, "holds: under 0.25 s, % of holds", "p50", 21.7) / 100.0
    lone = line(level, "blocks: in blocks of 3 or more, %", "p50", 20.3) / 100.0
    notes, k = hold_runs(notes, keep)
    say("holds in back-to-back runs shared between the hands", k)
    notes, k = short_holds(notes, keep, short, calm)
    say("very short holds made taps", k)
    notes, k = second_star(notes, keep)
    say("second stars during a slide made taps", k)
    for turn in range(2 if calm else 1):
        if calm:
            notes, k = home_slides(notes, calm)
            say("slides kept on their own half", k)
        notes, k, c = on_beat(notes, keep, fast, calm=calm)
        say("fast slides given a full beat", k)
        say("notes taken out around them", c)
        if calm:
            notes, k = lone_slides(notes, calm)
            say("crowded slides made taps", k)
        if turn == 0:
            notes, k = pickups(notes, calm)
            say("taps taken out where the music is quiet", k)
            for a, b in calm:
                notes, k = breathe(notes, weight, keep, longest, span=(a, b))
                say("taps taken out where the music is quiet", k)
            notes, k = breathe(notes, weight, keep, longest + 3, runs)
            say("taps taken out where the music is quiet", k)
        for sp in calm:
            notes, k = own_side(notes, [sp])
            say("taps moved to share the notes between the hands", k)
            for _ in range(2):
                notes, k = share_out(notes, keep, span=sp)
                say("taps moved to share the notes between the hands", k)
    notes, k = share_spots(notes, keep, lone)
    say("taps moved to share the notes between the hands", k)
    edge = line(level, "splash: tap on the end button before the slide gets there, % of slides", "p10" if calm else "p25", 5.0) / 100.0
    notes, k = unsplash(notes, keep, edge)
    say("taps moved away from where a slide ends", k)
    notes, k = natural(notes, keep, level) if settle else (notes, 0)
    say("taps settled on the more usual button", k)
    return clean(notes), did

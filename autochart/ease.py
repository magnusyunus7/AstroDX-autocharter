"""Four things a player asked for after playing a generated chart.  feel.py measures them; this acts on them.

  dechord     less chord-single-chord-single.  The chart played had 36% of its onsets in such runs (nine
              official level-13 charts in ten: under 9%), the longest 32 onsets (under 14).  The runs worth
              keeping stay (holds and slides mixed in, hands on their own halves, as in the part the player
              liked); in the others every second chord loses a note.
  unjack      less of one button again and again.  The chart played had 10% of its onsets in same-button runs
              of four or more at stream speed (three official level-13 charts in four: under 1.6%, nine in
              ten under 4.5%).  Down to the first of those lines, the longest runs first: every second pair of taps steps to the neighbouring button on the same half
              (4 4 4 4 becomes 4 4 3 3), if that asks no more of the hands.
  untilt      hands on their own halves.  Inside a 2-1-2-1 run, and in any five seconds with more presses on
              the other hand's half or more chords with both hands on one half than official charts have at
              that load, notes move to their mirror place until the count is back under the line.  After a
              busy stretch that already twisted, the line is the official median instead of the 75th
              percentile: official charts do not ease off there, the player asked for it.
  chain_ease  slide chains (each star tapped before the slide before it has been traced, "umiyuri") with
              traces no faster than the official median for the level, as far as the time allows: the trace
              takes longer, and the hand's jump to its next note is kept no faster than the trace.
  hand_rest   an 8th note or more between the end of a slide and the next note the tracing hand has to press.
              Official level-13 charts go under that after 1.9% of slides (1.1% in chains; tools/slide_rest_ref.py).
              The first version of chain_ease slowed traces into that rest (8% of chain slides).
  either      the same, and no rushed far jump into or out of a touch note or beside a hold, also when the player
              takes a close call with the other hand.  The simulator is right on 62% of the slides it taps with one
              hand and traces with the other, so a chart has to play both ways there (tools/loose_play.py).

EASE=0 switches all six off."""
import bisect
import math
import os

from . import feel, player, rules

EASE = bool(int(os.environ.get("EASE", 1)))
RUN_WRONG = float(os.environ.get("RUN_WRONG", 0.25))     # presses on the other hand's half per onset in a run: official median
RUN_SAME = float(os.environ.get("RUN_SAME", 0.40))       # share of a run's chords with both hands on one half: official median
DROP_BY = os.environ.get("DROP_BY", "anchor")            # which note of a thinned chord goes
MIXED_ROOM = 1.25                                        # a kept run with holds and slides in it may be this much longer
MOVABLE = ("tap", "touch", "hold", "thold")
key = lambda n: (n["sec"], str(n["p"]))


def _mirror(p):
    if isinstance(p, int):
        return 9 - p
    if p[0] == "C":
        return p
    i = int(p[1])
    return p[0] + str(9 - i if p[0] in "AB" else (9 - i) % 8 + 1)


def _end(n):
    return n["sec"] + (float(n.get("dur", 0)) * 60.0 / n.get("bpm", 120.0) if n["k"] in ("hold", "thold") else 0.0)


# ------------------------------------------------------------------------------------------- dechord

def dechord(notes, level=None):
    """Thin chord-single-chord-single runs down to what official charts of the level have.  Returns (notes, removed)."""
    if not EASE:
        return notes, 0
    notes = sorted(notes, key=key)
    cap = feel.level_ref(level, "share_212", "p90", 0.09)
    cap_plain = feel.level_ref(level, "plain_212", "p90", 0.046)
    cap_long = int(round(feel.level_ref(level, "longest_212", "p90", 14)))
    removed = 0
    for _ in range(4):
        on = feel.onsets(notes)
        runs = feel.runs_212(notes)
        if not runs:
            break
        n_on = max(1, len(on))
        plain = lambda r: r["plain"] >= 0.9
        room = lambda r: cap_long if plain(r) else int(cap_long * MIXED_ROOM)
        if (sum(r["n"] for r in runs) <= cap * n_on + 1e-9 and sum(r["n"] for r in runs if plain(r)) <= cap_plain * n_on + 1e-9
                and all(r["n"] <= room(r) for r in runs)):
            break
        sim = player.simulate(notes)
        pr = feel.presses(notes, sim)
        by_i = {p["i"]: p for p in pr}
        bits = None
        if DROP_BY == "bits":
            from . import handlm
            bits = handlm.surprise(notes) if handlm.model() is not None else None

        def grade(r):                                    # the runs worth keeping first: mixed before plain, then the squarest
            w = [p for p in pr if r["t0"] - 1e-3 <= p["t"] <= r["t1"] + 1e-3]
            return (plain(r), (sum(p["wrong"] for p in w) + 0.5 * sum(p["same_side"] for p in w)) / r["n"], r["t0"])
        keep, kept, kept_plain = set(), 0, 0
        room = lambda r: cap_long if plain(r) else int(cap_long * MIXED_ROOM)
        for r in sorted(runs, key=grade):
            n = min(r["n"], room(r))
            if kept + n <= cap * n_on + 1e-9 and (not plain(r) or kept_plain + n <= cap_plain * n_on + 1e-9):
                keep.add(r["a"])
                kept, kept_plain = kept + n, kept_plain + (n if plain(r) else 0)
        drop = set()
        for r in runs:
            ons = on[r["a"]:r["a"] + r["n"]]
            if r["a"] in keep:
                if r["n"] <= room(r):
                    continue
                ons = ons[room(r) - 1:]                  # a kept run that is too long: its tail is thinned
            chords = [k for k, (t, g) in enumerate(ons) if len(g) == 2]
            if not chords:
                continue
            # every second chord loses a note; the chords that stay are the ones on the stronger beats
            strong = lambda k: (float(notes[ons[k][1][0]]["t"]) % 2 == 0) * 2 + (float(notes[ons[k][1][0]]["t"]) % 1 == 0)
            phase = 0 if sum(strong(k) for k in chords[0::2]) >= sum(strong(k) for k in chords[1::2]) else 1
            for c in chords[1 - phase::2]:
                g = ons[c][1]
                cand = [i for i in g if notes[i]["k"] == "tap" and not notes[i].get("br")]
                if not cand:
                    continue
                around = {notes[i]["p"] for k in (c - 1, c + 1) if 0 <= k < len(ons) for i in ons[k][1]}
                if DROP_BY == "bits" and bits is not None and abs(bits[cand[0]] - bits[cand[-1]]) > 0.5:
                    drop.add(max(cand, key=lambda i: bits[i]))       # the one in the less usual place
                    continue
                # goes: the note its neighbours do not repeat, then the one on the other hand's half, then the left one
                drop.add(min(cand, key=lambda i: (notes[i]["p"] in around, not by_i.get(i, {}).get("wrong", False),
                                                  player.pos_of(notes[i]["p"])[0])))
        if not drop:
            break
        notes = [n for i, n in enumerate(notes) if i not in drop]
        removed += len(drop)
    return notes, removed


# -------------------------------------------------------------------------------------------- unjack

# The line for same-button runs is the 75th percentile of official charts, not the 90th: the player called the
# part that sat at the 90th "repetitive and boring".
REPEAT_LINE = os.environ.get("REPEAT_LINE", "p75")
EFFORT_OK = 0.5        # stepping to the next button may cost this much effort: an everyday move (official 90th-percentile move: 0.44)
SAME_HALF = {1: (2,), 2: (1, 3), 3: (2, 4), 4: (3,), 5: (6,), 6: (5, 7), 7: (6, 8), 8: (7,)}


def unjack(notes, level=None):
    """Less of one button again and again at stream speed.  Returns (notes, notes moved)."""
    if not EASE:
        return notes, 0
    notes = sorted(notes, key=key)
    cap = feel.level_ref(level, "repeat4", REPEAT_LINE, 0.016)
    cap_long = int(round(feel.level_ref(level, "repeat_longest", "p90", 6)))
    n_on = max(1, len(feel.onsets(notes)))
    moved, tried = 0, set()
    for _ in range(80):
        runs = [r for r in feel.repeats(notes, 4)]
        if sum(r[1] for r in runs) <= cap * n_on + 1e-9 and all(r[1] <= cap_long for r in runs):
            break
        runs = [r for r in runs if (round(r[0], 3), r[2], r[1]) not in tried]
        if not runs:
            break
        t0, n, p, idx = max(runs, key=lambda r: (r[1], -r[0]))
        tried.add((round(t0, 3), p, n))
        a, b = notes[idx[0]]["sec"], notes[idx[-1]]["sec"]
        secs = [x["sec"] for x in notes]
        lo, hi = bisect.bisect_left(secs, a - 6.0), bisect.bisect_right(secs, b + 3.0)
        sl = notes[lo:hi]
        sim = player.simulate(sl)
        base = _state(sl, sim, feel.presses(sl, sim), a, b)
        best = None
        for shape in ((2, 3), (0, 1), (1, 2)):               # 4 4 3 3, 3 3 4 4, 4 3 3 4
            g = tuple(i - lo for k, i in enumerate(idx) if k % 4 in shape and not notes[i].get("br"))
            for q in SAME_HALF[p]:
                r = _try(sl, g, dict(base, jacks=10 ** 6), a, b, to={i: q for i in g}, gain_min=0.0, travel_extra=0.8 * len(g), effort_ok=EFFORT_OK)
                if r is not None and r[3]["jacks"] < base["jacks"] and (
                        best is None or (r[3]["jacks"], r[3]["effort"], r[3]["travel"]) < (best[3]["jacks"], best[3]["effort"], best[3]["travel"])):
                    best = r
        if best is None:
            continue
        notes[lo:hi] = best[1]
        moved += best[2]
    return notes, moved


# -------------------------------------------------------------------------------------------- untilt

def tilt_spans(notes, sim=None, level=None):
    """([(t0, t1, presses on the other hand's half allowed, same-side chords allowed)], presses)."""
    sim = sim or player.simulate(notes)
    pr = feel.presses(notes, sim)
    on = feel.onsets(notes)
    spans = []
    for r in feel.runs_212(notes):
        w = [p for p in pr if r["t0"] - 1e-3 <= p["t"] <= r["t1"] + 1e-3]
        chords = sum(1 for _, g in on[r["a"]:r["a"] + r["n"]] if len(g) >= 2)
        cw, cs = math.floor(RUN_WRONG * r["n"] + 1e-9), math.floor(RUN_SAME * chords + 1e-9)
        if sum(p["wrong"] for p in w) > cw or 0.5 * sum(p["same_side"] for p in w) > cs:
            spans.append((r["t0"], r["t1"], cw, cs))
    tw = feel.tilt_windows(notes, sim)
    if len(tw):
        lw, ls = feel.tilt_lines(tw, level)
        for row, cw, cs in zip(tw, lw, ls):
            if row[2] > cw + 1e-9 or row[3] > cs + 1e-9:
                spans.append((float(row[0]), float(row[0]) + feel.WINDOW, float(cw), float(cs)))
    return sorted(spans), pr


def _state(sl, sim, pr, a, b, full=True):
    from . import blind, polish
    w = [p for p in pr if a - 0.5 <= p["t"] <= b + 1.5]
    mv = [m for m in sim["moves"] if a - 1.0 <= m["t"] <= b + 2.0]
    st = {"tilt": sum(p["wrong"] for p in w) + 0.5 * sum(p["same_side"] for p in w),
          "flags": sum(1 for m in sim["moves"] if m["flag"]),
          "effort": max([m["effort"] for m in mv if not m["flag"]] or [0.0]),
          "travel": sum(m["d"] for m in mv if m["kind"] != "slide")}
    if full:
        st["bad"] = sum(1 for x in rules.check(sl) if x["sev"] >= 1)
        st["stacks"] = len(blind.stacks(sl))
        st["covers"] = len(blind.arm_cover(sl, sim))
        st["cross"] = len(polish.hold_cross(sl, sim)[0])
        st["jacks"] = sum(r[1] * r[1] for r in feel.repeats(sl, 4))       # squared: two runs joined into one count as more
    return st


def _try(sl, g, base, a, b, to=None, gain_min=1.0, travel_extra=0.5, effort_ok=0.0):
    """Move the notes g of the slice (to their mirror place, or to to[i]).  (gain, new slice, notes moved) if that
    tilts less by gain_min and costs nothing: no harder move, no rule broken, nothing hidden, no more one-button runs."""
    trial = list(sl)
    for i in g:
        n = sl[i]
        q = to[i] if to else _mirror(n["p"])
        if q == n["p"]:
            return None
        trial[i] = dict(n, p=q)
    for i in g:
        c = trial[i]
        for j, m in enumerate(trial):
            if j == i or m["p"] != c["p"] or m.get("nohead"):
                continue
            if abs(m["sec"] - c["sec"]) < 1e-4:
                return None                               # two notes in one place
            if m["k"] in ("hold", "thold") and m["sec"] - 0.05 < c["sec"] < _end(m) + 0.05:
                return None                               # on top of a held note
            if c["k"] in ("hold", "thold") and c["sec"] - 0.05 < m["sec"] < _end(c) + 0.05:
                return None                               # a hold needs its new place free for as long as it lasts
    trial = sorted(trial, key=key)
    sim = player.simulate(trial)
    pr = feel.presses(trial, sim)
    st = _state(trial, sim, pr, a, b, full=False)
    if (st["tilt"] > base["tilt"] - gain_min + 1e-9 or st["flags"] > base["flags"]
            or st["effort"] > max(base["effort"] + 0.05, effort_ok) or st["travel"] > base["travel"] * 1.10 + travel_extra):
        return None
    st = _state(trial, sim, pr, a, b)
    if any(st[k] > base[k] for k in ("bad", "stacks", "covers", "cross", "jacks")):
        return None
    gain = (base["tilt"] - st["tilt"]) - 0.3 * max(0.0, st["travel"] - base["travel"]) - 0.01 * len(g)
    return gain, trial, len(g), st


def _fix_span(notes, a, b, cw, cs, first, limit=14):
    """Mirror notes in [a, b] to their hand's own half until the span is under its line.  notes is changed in place."""
    secs = [n["sec"] for n in notes]
    lo, hi = bisect.bisect_left(secs, a - 6.0), bisect.bisect_right(secs, b + 3.0)
    moved, tried = 0, set()
    for _ in range(limit):
        sl = notes[lo:hi]
        sim = player.simulate(sl)
        pr = feel.presses(sl, sim)
        w = [p for p in pr if a - 1e-3 <= p["t"] <= b + 1e-3]
        if sum(p["wrong"] for p in w) <= cw and 0.5 * sum(p["same_side"] for p in w) <= cs:
            break
        ok = lambda i: sl[i]["k"] in MOVABLE and not sl[i].get("br") and not sl[i].get("nohead") and sl[i]["sec"] > first + 1e-4
        groups = []
        for p in w:
            i = p["i"]
            if not (p["wrong"] or p["same_side"]) or not ok(i):
                continue
            groups.append((i,))
            # the same button pressed again and again (4 4 4 4 under a moving hand) moves as one
            same = [j for j in range(len(sl)) if sl[j]["p"] == sl[i]["p"] and ok(j) and a - 0.3 <= sl[j]["sec"] <= b + 0.3]
            k = same.index(i)
            x, y = k, k
            while x > 0 and sl[same[x]]["sec"] - sl[same[x - 1]]["sec"] <= 0.45:
                x -= 1
            while y + 1 < len(same) and sl[same[y + 1]]["sec"] - sl[same[y]]["sec"] <= 0.45:
                y += 1
            if y > x:
                groups.append(tuple(same[x:y + 1]))
        groups = [g for g in dict.fromkeys(groups) if tuple(sorted((round(sl[i]["sec"], 3), str(sl[i]["p"])) for i in g)) not in tried]
        if not groups:
            break
        base = _state(sl, sim, pr, a, b)
        best = None
        for g in groups:
            r = _try(sl, g, base, a, b)
            if r is None:
                tried.add(tuple(sorted((round(sl[i]["sec"], 3), str(sl[i]["p"])) for i in g)))
            elif best is None or r[0] > best[0]:
                best = r
        if best is None:
            break
        notes[lo:hi] = best[1]
        moved += best[2]
    return moved


def untilt(notes, level=None):
    """Hands on their own halves where a run or five seconds ask for more twisting than official charts do.
    Returns (notes, notes moved)."""
    if not EASE:
        return notes, 0
    notes = sorted(notes, key=key)
    heads = [n for n in notes if not n.get("nohead")]
    if len(heads) < 20:
        return notes, 0
    first = heads[0]["sec"]
    moved = 0
    for _ in range(3):
        spans, _ = tilt_spans(notes, level=level)
        k = 0
        for a, b, cw, cs in spans:
            k += _fix_span(notes, a, b, cw, cs, first)
        moved += k
        if not k:
            break
    return notes, moved


# ---------------------------------------------------------------------------------------- chain_ease

REST = 0.5001           # beats: "needed within an 8th"


def _straight(n):
    """The slide n as a straight line to where it ends anyway, or None (simai has none to the button itself or
    the one beside it)."""
    z = n["slides"][0]
    q = z["segs"][-1][1]
    if not isinstance(n["p"], int) or not isinstance(q, int) or rules.ring_dist(n["p"], q) < 2 or [tuple(x) for x in z["segs"]] == [("L", q)]:
        return None
    return dict(n, slides=[dict(z, segs=[("L", q)])])


def _quick(notes, sim):
    """Slides after which the tracing hand has to press again within an 8th: {slide: (beats, next note)}."""
    from . import polish
    return {x["slide"]: (x["gap"], x["next"]) for x in polish.after_slides(notes, sim) if x["gap"] <= REST}


def _worst(sim):
    return max([m["effort"] for m in sim["moves"] if not m["flag"]] or [0.0])


def _near_bad(notes, i):
    w = notes[max(0, i - 30):i + 30]
    return sum(1 for x in rules.check(sorted(w, key=key)) if x["sev"] >= 1)


def chain_ease(notes, level=None):
    """Traces in slide chains no faster than the official median for the level, where the time is there: longer, or
    in a straight line to the same button, and never so long that the tracing hand loses the 8th of rest after it.
    Returns (notes, slides changed)."""
    if not EASE:
        return notes, 0
    notes = sorted(notes, key=key)
    cap = feel.level_ref(level, "chain_speed_all", "p50", 10.0)
    done = 0
    for _ in range(2):
        chains = [c for c in feel.chain_details(notes) if c["speed_max"] > cap + 1e-6]
        if not chains:
            break
        sim = player.simulate(notes)
        tk = {}
        for x in sim["tasks"]:
            tk.setdefault((x["i"], x["kind"]), x)
        mv = sorted(sim["moves"], key=lambda m: m["t"])
        nxt = {}                                             # slide note -> (when its tracing hand is needed next, where)
        for k, m in enumerate(mv):
            if m["kind"] == "slide" and m["i"] not in nxt:
                z = next((y for y in mv[k + 1:k + 60] if y["hand"] == m["hand"] and y["t"] > m["t"] + 1e-4), None)
                if z is not None and (z["i"], z["kind"]) in tk:
                    nxt[m["i"]] = (z["t"], tk[(z["i"], z["kind"])]["pos"])
        flags0, worst0, quick0 = sum(1 for m in sim["moves"] if m["flag"]), _worst(sim), len(_quick(notes, sim))
        k = 0
        for i in [i for c in chains for i in c["idx"]]:
            n = notes[i]
            if len(n["slides"]) != 1 or feel.slide_speed(n) <= cap + 1e-6:
                continue
            spb = 60.0 / n.get("bpm", 120.0)
            T, pos = nxt.get(i, (1e9, None))
            end_pos = tk[(i, "slide")]["end_pos"] if (i, "slide") in tk else None
            jump = math.dist(end_pos, pos) if pos is not None and end_pos is not None else 0.0
            start = n["sec"] + float(n["slides"][0]["delay"]) * spb

            def pace(c):
                """The faster of the trace and the jump to the hand's next note."""
                d = float(c["slides"][0]["dur"])
                left = T - (start + d * spb)
                return max(player.slide_route(c["p"], c["slides"][0]["segs"])[1] / (d * spb), jump / left if left > 0.02 else 99.0 if jump > 0.05 else 0.0)
            d0 = float(n["slides"][0]["dur"])
            grid = [d0] + sorted({math.floor((d0 + 0.125 * j) * 8 + 1e-6) / 8.0 for j in range(1, 9) if d0 + 0.125 * j <= 1.0 + 1e-9} - {d0})
            cands = [(0, d, dict(n, slides=[dict(n["slides"][0], dur=d)])) for d in grid[1:]]
            line = _straight(n)
            if line is not None:
                cands += [(1, d, dict(line, slides=[dict(line["slides"][0], dur=d)])) for d in grid]
            bad0, p0 = _near_bad(notes, i), max(pace(n), cap)
            # the shortest length that brings both under the line, its own shape before a straight one, else the one
            # that comes nearest; the first that breaks nothing
            for shape, d, c in sorted(cands, key=lambda x: (max(pace(x[2]), cap), x[0], x[1])):
                if max(pace(c), cap) >= p0 - 1e-6:
                    break
                trial = notes[:i] + [c] + notes[i + 1:]
                if _near_bad(trial, i) > bad0:
                    continue
                s2 = player.simulate(trial)
                if sum(1 for m in s2["moves"] if m["flag"]) > flags0 or _worst(s2) > worst0 + 0.05 or len(_quick(trial, s2)) > quick0:
                    continue
                notes = trial
                k += 1
                break
        done += k
        if not k:
            break
    return notes, done


# ----------------------------------------------------------------------------------------- hand_rest

def hand_rest(notes, level=None):
    """An 8th note or more between the end of a slide and the next note its tracing hand has to press.

    For each slide that leaves less, in this order: a straight line to the same button; less travel time; the note
    that rushes the hand goes, if it is a plain tap or touch; a straight line to the button nearest that note; no
    slide, a tap.  Each only if the trace stays under the official 75th percentile for slide chains, the rest is
    there afterwards, and no move gets harder and no rule is broken.  Returns (notes, slides put right)."""
    if not EASE:
        return notes, 0
    notes = sorted(notes, key=key)
    line = feel.level_ref(level, "chain_speed_all", "p75", 11.8)
    done, tried = 0, set()
    for _ in range(60):
        sim = player.simulate(notes)
        quick = _quick(notes, sim)
        todo = [(g, i, j) for i, (g, j) in quick.items() if (round(notes[i]["sec"], 3), notes[i]["p"]) not in tried and notes[i]["k"] == "slide"]
        if not todo:
            break
        _, i, j = min(todo)
        n, x = notes[i], notes[j]
        tried.add((round(n["sec"], 3), n["p"]))
        if len(n["slides"]) != 1 or n.get("nohead"):
            continue
        z = n["slides"][0]
        d0 = float(z["dur"])
        durs = [d / 8.0 for d in range(int(d0 * 8 + 1e-6), 1, -1)]           # as long as it is, then shorter, to a 16th... of two
        put = lambda c: notes[:i] + [c] + notes[i + 1:]
        options = []
        ln = _straight(n)
        if ln is not None:
            options += [put(dict(ln, slides=[dict(ln["slides"][0], dur=d)])) for d in durs]
        options += [put(dict(n, slides=[dict(z, dur=d)])) for d in durs if d < d0 - 1e-6]
        if x["k"] in ("tap", "touch") and not x.get("br"):
            options.append([m for k, m in enumerate(notes) if k != j])
        if isinstance(n["p"], int):
            there = player.pos_of(x["p"])
            hand = next((m["hand"] for m in sim["moves"] if m["kind"] == "slide" and m["i"] == i), 1)
            own = lambda q: (player.pos_of(q)[0] > 0) == bool(hand)            # never across to the other hand's half
            for q in sorted((q for q in range(1, 9) if rules.ring_dist(n["p"], q) >= 2 and own(q)), key=lambda q: math.dist(player.pos_of(q), there))[:2]:
                options += [put(dict(n, slides=[dict(z, segs=[("L", q)], dur=d)])) for d in durs]
        c = {k: v for k, v in n.items() if k != "slides"}
        c["k"] = "tap"
        options.append(put(c))
        flags0, worst0, bad0 = sum(1 for m in sim["moves"] if m["flag"]), _worst(sim), _near_bad(notes, i)
        for trial in options:
            t = next((m for m in trial if m["sec"] == n["sec"] and m["p"] == n["p"]), None)
            if t is not None and t["k"] == "slide" and feel.slide_speed(t) > max(line, 0.0) + 1e-6:
                continue
            if _near_bad(trial, i) > bad0:
                continue
            s2 = player.simulate(trial)
            if sum(1 for m in s2["moves"] if m["flag"]) > flags0 or _worst(s2) > worst0 + 0.05 or len(_quick(trial, s2)) >= len(quick):
                continue
            notes, done = trial, done + 1
            break
    return notes, done


# -------------------------------------------------------------------------------------------- either

EITHER_CLOSE = float(os.environ.get("EITHER_CLOSE", 0.25))     # a margin under this is a close call
EITHER_FAR = 1.0                                               # screen radii


def rushed(notes, sim):
    """The moments the player complained about, as {(kind, note before, note)}: "slide", the hand that traced a
    slide presses again within an 8th; "touch", into or out of a touch note, "hold", beside a held note, each more
    than a screen radius away within an 8th; "none", a note no free hand can reach."""
    out = {("slide", i, j) for i, (_, j) in _quick(notes, sim).items()}
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    mv = sorted(sim["moves"], key=lambda m: m["t"])
    holds = [(m["t"], tk[(m["i"], "hold")]["end_t"], m["hand"]) for m in mv if m["kind"] == "hold" and (m["i"], "hold") in tk]
    touch = lambda i: notes[i]["k"] in ("touch", "thold")
    last = [None, None]
    for m in mv:
        p = last[m["hand"]]
        if m["flag"]:
            out.add(("none", m["i"], m["i"]))
        if p is not None and m["kind"] != "slide" and m["d"] > EITHER_FAR and m["t"] - p["t"] <= 30.0 / notes[m["i"]].get("bpm", 120.0) + 0.005:
            if touch(m["i"]) != touch(p["i"]):
                out.add(("touch", p["i"], m["i"]))
            if any(a + 1e-3 < m["t"] < b - 1e-3 and h != m["hand"] for a, b, h in holds):
                out.add(("hold", p["i"], m["i"]))
        last[m["hand"]] = m
    return out


def close_calls(sim):
    """[(note, task kind, the other hand)]: presses with a small margin, and slides traced by the hand that did not
    tap the star."""
    star = {m["i"]: m["hand"] for m in sim["moves"] if m["kind"] != "slide"}
    return [(m["i"], m["kind"], 1 - m["hand"]) for m in sim["moves"] if not m["flag"] and (
        m.get("margin", 9.0) < EITHER_CLOSE if m["kind"] != "slide" else m["i"] in star and star[m["i"]] != m["hand"])]


def either(notes, level=None):
    """Close calls that rush the other hand: the slide or the touch note that does it is changed.  Returns (notes, changes)."""
    if not EASE:
        return notes, 0
    from . import blind
    notes = sorted(notes, key=key)
    line = feel.level_ref(level, "chain_speed_all", "p75", 11.8)
    calm = feel.level_ref(level, "chain_speed_all", "p50", 10.0)
    done, tried = 0, set()

    def cut(t):
        secs = [n["sec"] for n in notes]
        return bisect.bisect_left(secs, t - 6.0), bisect.bisect_right(secs, t + 4.0)

    def look(sl, t):
        """What goes wrong within three seconds of t: (as the simulator plays it, with each close call the other way)."""
        sim = player.simulate(sl)
        own = rushed(sl, sim)
        alt = [(c, rushed(sl, player.simulate(sl, force={c[:2]: c[2]})) - own) for c in close_calls(sim) if abs(sl[c[0]]["sec"] - t) <= 3.0]
        return sim, own, alt
    for _ in range(40):
        sim = player.simulate(notes)
        found = None
        for i, kind, hand in close_calls(sim):
            t = notes[i]["sec"]
            if (round(t, 3), str(notes[i]["p"]), kind) in tried:
                continue
            tried.add((round(t, 3), str(notes[i]["p"]), kind))
            lo, hi = cut(t)
            sl = notes[lo:hi]
            s0 = player.simulate(sl)
            new = rushed(sl, player.simulate(sl, force={(i - lo, kind): hand})) - rushed(sl, s0)
            if new:
                found = (t, lo, hi, sl, sorted(new))
                break
        if found is None:
            break
        t, lo, hi, sl, new = found
        s0, own0, alt0 = look(sl, t)
        cost0 = sum(len(a) for _, a in alt0)
        bad = lambda w: sum(1 for x in rules.check(w) if x["sev"] >= 1)
        base = (bad(sl), len(blind.stacks(sl)), len(blind.arm_cover(sl, s0)))
        hand_of = {m["i"]: m["hand"] for m in s0["moves"] if m["kind"] != "slide"}
        best = None
        options = []
        for what, a, b in new:
            if what == "slide" and len(sl[a]["slides"]) == 1:
                n, z = sl[a], sl[a]["slides"][0]
                d0 = float(z["dur"])
                for c in [n] + ([_straight(n)] if _straight(n) is not None else []):
                    for d in [x / 8.0 for x in range(int(d0 * 8 + 1e-6), 1, -1)]:
                        o = dict(c, slides=[dict(c["slides"][0], dur=d)])
                        if (c is not n or d < d0 - 1e-6) and feel.slide_speed(o) <= line + 1e-6:
                            options.append((a, o))
            elif what in ("touch", "hold"):
                for i in (a, b):                              # one of the two notes goes nearer the hand that has it anyway
                    n = sl[i]
                    if n["k"] not in ("tap", "touch") or n.get("br") or lo + i == 0 or n["p"] == "C":
                        continue
                    side = 1 if hand_of.get(i, 1) else -1
                    ring = (n["p"],) if isinstance(n["p"], int) else (n["p"][0],)
                    k0 = n["p"] if isinstance(n["p"], int) else int(n["p"][1])
                    for dk in (1, -1, 2, -2):
                        k = (k0 - 1 + dk) % 8 + 1
                        q = k if isinstance(n["p"], int) else ring[0] + str(k)
                        if side * player.pos_of(q)[0] > 0.2:
                            options.append((i, dict(n, p=q)))
        for i, o in options:
            if any(m["p"] == o["p"] and j != i and m["sec"] - 0.05 < o["sec"] < _end(m) + 0.05 for j, m in enumerate(sl)):
                continue
            trial = sl[:i] + [o] + sl[i + 1:]
            if bad(trial) > base[0]:
                continue
            s2, own, alt = look(trial, t)
            cost = sum(len(a) for _, a in alt)
            if len(own) > len(own0) or cost >= cost0 or _worst(s2) > _worst(s0) + 0.05:
                continue
            if len(blind.stacks(trial)) > base[1] or len(blind.arm_cover(trial, s2)) > base[2]:
                continue
            if sum(r[1] for r in feel.repeats(trial, 4)) > sum(r[1] for r in feel.repeats(sl, 4)):
                continue
            # of two that help as much, the one with the slower trace (anything under the official median is slow enough)
            rank = (cost, max(calm, feel.slide_speed(o)) if o["k"] == "slide" else calm)
            if best is None or rank < best[0]:
                best = (rank, trial)
        if best is not None:
            notes[lo:hi] = best[1]
            done += 1
    return notes, done

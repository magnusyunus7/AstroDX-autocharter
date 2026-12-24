"""Polish a stitched chart so it plays like a human-made one.

  prune     drop fast notes the audio does not support (the placement model cannot
            locate 32nds at all and is weak on triplets, so those are guesses)
  legalize  remove patterns the charting rules forbid (rules.py)
  rests     make sure there is room to breathe as often as official charts give it
  humanize  bring hand movements that are faster than official charts of the level
            back into range (move the note closer to the hand, or drop it)

Numbers come from tools/research_play.py (data/play_stats.json).
"""
import json
import math
import os

from . import corpus, player, rules
from .patterns import SLOTS, CELL_BEATS

# minimum audio support (P(note) over the slot and its neighbours) per subdivision:
# on the beat, 8th, 16th, triplet, 32nd/other
SUPPORT = [0.0, 0.03, 0.05, 0.10, 0.35]
REST_S = 0.62
INTRO_S = 10.0
_stats = {}


def ref(level, key, q=2, default=None):
    """Official value for a level: q = 0..4 -> 5th, 25th, 50th, 75th, 95th percentile."""
    if not _stats and os.path.exists(corpus.find("play_stats.json")):
        _stats.update(json.load(open(corpus.find("play_stats.json"))))
    lv = level if level in _stats else "14+" if level == "15" else None
    if lv is None or key not in _stats.get(lv, {}):
        return default
    return _stats[lv][key][q]


def grid_of(t):
    d = (t % 1).denominator if hasattr(t, "denominator") else 1
    return 0 if d == 1 else 1 if d == 2 else 2 if d == 4 else 3 if d in (3, 6, 12) else 4


def support_of(n, S3):
    m = n.get("cell", int(float(n["t"]) // CELL_BEATS))
    s = (float(n["t"]) - CELL_BEATS * m) / CELL_BEATS * SLOTS
    m = min(max(m, 0), S3.shape[0] - 1)
    return float(S3[m, min(SLOTS - 1, max(0, int(round(s))))])


def prune(notes, S3):
    out, cut = [], 0
    for n in notes:
        g = grid_of(n["t"])
        if g and support_of(n, S3) < SUPPORT[g]:
            cut += 1
            continue
        out.append(n)
    return out, cut


def legalize(notes, S3=None):
    """Remove or adjust notes until rules.check finds nothing serious."""
    fixed = 0
    for _ in range(5):
        iss = [x for x in rules.check(notes) if x["sev"] >= 1 or x["rule"] == "three_hands_touch"]
        if not iss:
            break
        drop, done = set(), set()
        for x in iss:
            i, j, r = x["i"], x["j"], x["rule"]
            if i in drop or (j is not None and j in drop):
                continue
            n = notes[i]
            if r in ("three_hands", "three_hands_touch"):
                grp = [k for k in range(max(0, i - 12), min(len(notes), i + 12))
                       if abs(notes[k]["sec"] - n["sec"]) < 0.012 and k not in drop]
                order = {"tap": 0, "touch": 1, "thold": 2, "hold": 3, "slide": 4}
                if r == "three_hands_touch":
                    grp = [k for k in grp if notes[k]["k"] in ("touch", "thold")] or grp
                grp.sort(key=lambda k: (order[notes[k]["k"]] + (2 if notes[k].get("br") else 0),
                                        support_of(notes[k], S3) if S3 is not None else 0))
                if grp:
                    drop.add(grp[0])
            elif r == "hold_end":
                h, s = notes[j], notes[i]
                room = float(s["t"]) + float(s["slides"][0]["delay"]) - 0.25 - float(h["t"])
                if room >= 0.5 and id(h) not in done:
                    h["dur"] = room
                    done.add(id(h))
                else:
                    drop.add(j)
            elif r in ("shape", "fast_slide"):
                n["k"] = "tap"
                n.pop("slides", None)
                n.pop("star", None)
            else:                                   # stack, tail, outer: the later note goes
                drop.add(i)
        fixed += len(drop) + len(done)
        notes = [n for k, n in enumerate(notes) if k not in drop]
    return notes, fixed


def rests(notes, S3, spb, level):
    """Open gaps of REST_S where the music is weakest until the chart rests about as often as official ones."""
    target = ref(level, "rests_per_min", 2, 9.0) * 0.85
    ts = sorted({float(n["t"]) for n in notes})
    if len(ts) < 16:
        return notes, 0
    dur = (ts[-1] - ts[0]) * spb
    gap_beats = REST_S / spb
    have = [a for a, b in zip(ts, ts[1:]) if (b - a) * spb >= 0.6]
    need = int(round(target * dur / 60.0)) - len(have)
    if need <= 0:
        return notes, 0
    by_t = {}
    for n in notes:
        by_t.setdefault(float(n["t"]), []).append(n)
    cands = []
    for k, a in enumerate(ts[:-1]):
        inside = []
        j = k + 1
        while j < len(ts) and ts[j] < a + gap_beats - 1e-6:
            inside.append(ts[j])
            j += 1
        if not inside or len(inside) > 4 or j >= len(ts):
            continue
        cost = sum(support_of(n, S3) for t in inside for n in by_t[t])
        if any(n["k"] in ("slide", "hold", "thold") or n.get("br") for t in inside for n in by_t[t]):
            cost += 1.0                                  # long notes and breaks are worth keeping
        nxt = ts[j]
        if abs(nxt / 4.0 - round(nxt / 4.0)) < 1e-6:     # resting just before a bar line is the natural place
            cost -= 0.6
        cands.append((cost, a, inside))
    cands.sort(key=lambda c: c[0])
    taken, cut = list(have), set()
    spacing = max(4.0, 0.5 * 60.0 / max(target, 1.0) / spb)   # beats between rests
    for cost, a, inside in cands:
        if need <= 0 or cost > 2.2:
            break
        if any(abs(a - b) < spacing for b in taken):
            continue
        taken.append(a)
        cut.update(inside)
        need -= 1
    if not cut:
        return notes, 0
    return [n for n in notes if float(n["t"]) not in cut], len(cut)


def _move_to(n, q):
    """The same note started from button q (a slide keeps its shape, turned as a whole)."""
    from .patterns import tf_note
    r = (q - n["p"]) % 8
    o = dict(n)
    tn = tf_note(n, r, False)
    o["p"] = tn["p"]
    if "slides" in tn:
        o["slides"] = tn["slides"]
    return o


def humanize(notes, level):
    """Bring hand movement in line with well-liked DX charts.

    A movement gets fixed when
      - it is harder than the hardest move of a typical chart of the level, or needs a third hand;
      - it follows or starts a slide, hold or touch and asks for a far move (3+ buttons) within an
        8th note: those charts do that in under 2% of such transitions;
      - the chart has more same-hand leaps than a typical chart of the level (worst first);
      - one hand is pinned on a hold and the other is asked for a far move within an 8th note
        (1.5% of such moves in well-liked charts; the free hand has nobody to share the work with).
    Fix = start the note from a button the hand can reach (slides keep their shape), else drop it."""
    cap = ref(level, "effort_max", 2, 1.5)
    a, b = player.limit_time(0.0), player.limit_time(1.0) - player.limit_time(0.0)
    changed = 0
    for _ in range(5):
        sim = player.simulate(notes)
        mv = sim["moves"]
        free = [m for m in mv if m["flag"] == 0]
        if len(free) < 8:
            break
        dur = free[-1]["t"] - free[0]["t"]
        tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
        pinned = [[], []]
        for m in mv:
            x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
            if x is not None and m["kind"] == "hold" and float(notes[m["i"]].get("dur", 0)) >= 0.95:   # holds of a beat or more
                pinned[m["hand"]].append((m["t"], x["end_t"]))
        last, bad = {}, []
        for m in mv:
            if m["flag"] == 2:
                bad.append((9.0, m, None))
                continue
            if m["flag"] != 0:
                continue
            n = notes[m["i"]]
            gap = m["avail"] * n["bpm"] / 60.0
            pk = last.get(m["hand"])
            typed = pk is not None and (pk != "tap" or m["kind"] != "tap") and m["d"] > 1.5 and gap <= 0.51
            if m["effort"] > cap:
                bad.append((m["effort"], m, min(1.5, (m["avail"] * cap - a) / b)))
            elif typed:
                bad.append((1.0 + m["effort"], m, 1.45))
            elif m["kind"] != "slide" and m["d"] > 1.2 and gap <= 0.51 and \
                    any(t0 + 1e-4 < m["t"] < t1 - 1e-4 for t0, t1 in pinned[1 - m["hand"]]):
                bad.append((1.0 + m["effort"], m, 1.15))
            last[m["hand"]] = m["kind"]
        leaps = sorted([m for m in free if m["d"] > 1.8 and m["avail"] < 0.25], key=lambda m: -m["effort"])
        excess = len(leaps) - int(ref(level, "big_jumps_per_min", 2, 10.0) * dur / 60.0)
        seen = {id(x[1]) for x in bad}
        bad += [(0.5 + m["effort"], m, 1.45) for m in leaps[:max(0, excess)] if id(m) not in seen]
        if not bad:
            break
        bad.sort(key=lambda x: -x[0])
        holds = [(n["sec"], n["sec"] + float(n.get("dur", 0)) * 60.0 / n["bpm"], n["p"]) for n in notes if n["k"] == "hold"]
        occupied = {}
        for n in notes:
            occupied.setdefault(round(n["sec"], 3), set()).add(n["p"])
        drop, used, did = set(), [], 0
        for _, m, reach in bad:
            i = m["i"]
            n = notes[i]
            if i in drop or any(abs(m["t"] - u) < 0.3 for u in used):   # one fix changes what follows; look again next pass
                continue
            if m["kind"] == "slide" and m["flag"] == 0:                 # the trace itself: nothing to move
                continue
            used.append(m["t"])
            did += 1
            moved = False
            if reach is not None and isinstance(n["p"], int) and "frm" in m:
                here = occupied.get(round(n["sec"], 3), set())
                best = None
                for q in range(1, 9):
                    if q == n["p"] or q in here or any(p == q and t0 - 0.05 < n["sec"] < t1 + 0.25 for t0, t1, p in holds):
                        continue
                    d = math.dist(player.BTN[q], m["frm"])
                    if d <= reach:
                        k = (rules.ring_dist(q, n["p"]), d)
                        if best is None or k < best[0]:
                            best = (k, q)
                if best and best[0][0] <= 3:
                    here.discard(n["p"])
                    here.add(best[1])
                    notes[i] = _move_to(n, best[1])
                    moved = True
            elif reach is not None and n["k"] == "touch" and "frm" in m:
                from .handlm import SENS
                here = occupied.get(round(n["sec"], 3), set())
                at = player.pos_of(n["p"])
                c = [(math.dist(player.pos_of(q), at), q) for q in SENS
                     if q != n["p"] and q not in here and math.dist(player.pos_of(q), m["frm"]) <= reach]
                if c and min(c)[0] <= 1.0:
                    q = min(c)[1]
                    here.discard(n["p"])
                    here.add(q)
                    notes[i] = dict(n, p=q)
                    moved = True
            if not moved:
                drop.add(i)
        changed += did
        notes = [n for k, n in enumerate(notes) if k not in drop]
        if not did:
            break
    return notes, changed


def _heads(notes):
    return [n for n in notes if not n.get("nohead")]


def orthodox(notes, level=None, limit=None, drop_at=None, look=4):
    """Move or drop notes that sit where well-liked DX charts would not put them.

    The placement model (handlm.py) says how unusual each note's position is given what was
    just played and what is still held.  A note above `limit` bits is tried on every other
    button / sensor; the place that makes it and the next few notes least unusual wins, as long
    as it breaks no rule.  If nothing fits and the note is above `drop_at`, it goes: that is the
    breather good charts leave after an awkward position."""
    from . import handlm
    if handlm.model() is None:
        return notes, 0
    # The steering model and the grading model agree on the bulk but not on every rare case, so
    # fix from the 95th-percentile note of well-liked charts upwards, not only the worst 1%.
    limit = limit if limit is not None else float(os.environ.get("ORTHO_LIMIT", handlm.ref("good_p95", 4.3)))
    drop_at = drop_at if drop_at is not None else float(os.environ.get("ORTHO_DROP", handlm.ref("good_p99", 5.8)))
    # The opening is what the player meets cold: hold it to a stricter line (90th percentile).
    intro_limit = min(limit, handlm.ref("good_p90", 3.8))
    changed = 0
    for _ in range(3):
        notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
        s = handlm.surprise(notes)
        t_open = notes[0]["sec"] + INTRO_S if notes else 0.0
        lim = [intro_limit if n["sec"] <= t_open else limit for n in notes]
        flagged = [i for i in range(len(notes)) if s[i] > lim[i] and not notes[i].get("nohead")]
        if not flagged:
            break
        drop, did = set(), 0
        serious0 = None
        for i in flagged:
            n = notes[i]
            live = [k for k in range(len(notes)) if k not in drop]
            pos = live.index(i)
            pre = [notes[k] for k in live[max(0, pos - 60):pos]]
            # the note and what follows it shortly
            post = []
            for k in live[pos + 1:]:
                if notes[k]["sec"] - n["sec"] > 1.6 or len(post) >= look + 3:
                    break
                post.append(notes[k])
            same = [m for m in pre if abs(m["sec"] - n["sec"]) < 1e-4] + [m for m in post if abs(m["sec"] - n["sec"]) < 1e-4]
            pre_strict = [m for m in pre if m["sec"] < n["sec"] - 1e-4]
            now = [m for m in pre if abs(m["sec"] - n["sec"]) < 1e-4]
            taken = {m["p"] for m in same}
            held = {m["p"] for m in pre_strict if m["k"] in ("hold", "thold") and
                    m["sec"] + float(m.get("dur", 0)) * 60.0 / m["bpm"] > n["sec"] - 0.05}
            if isinstance(n["p"], int):
                opts = [q for q in range(1, 9) if q != n["p"] and q not in taken and q not in held]
                make = lambda q: _move_to(n, q)
            else:
                opts = [q for q in handlm.SENS if q != n["p"] and q not in taken and q not in held]
                make = lambda q: dict(n, p=q)
            cands =[now + [n] + post] + [now + [make(q)] + post for q in opts] + [now + post]
            bits = handlm.surprise_many(cands, prefix=pre_strict)
            k0 = len(now)
            cur = bits[0]
            limit_i = lim[i]
            if cur[k0] <= limit_i:                  # an earlier fix already settled it
                continue
            base = float(cur[k0:].sum())
            ok = [(float(b[k0:].sum()), q) for q, b in zip(opts, bits[1:-1]) if b[k0] <= limit_i and float(b[k0:].sum()) < base - 0.5]
            best = None
            if ok:
                # Of the places that read about as naturally as the best one, take the nearest to where the
                # borrowed phrase had the note: the pattern keeps its shape instead of collapsing to the commonest spot.
                low = min(t for t, _ in ok)
                here = player.pos_of(n["p"])
                best = min(((math.dist(here, player.pos_of(q)), t, q) for t, q in ok if t <= low + 1.5), key=lambda z: z[:2])[1:]
            fixed = False
            if best is not None:
                trial = make(best[1])
                win = [m for m in pre if n["sec"] - m["sec"] < 2.5] + [trial] + post
                win0 = [m for m in pre if n["sec"] - m["sec"] < 2.5] + [n] + post
                bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
                if bad(win) <= bad(win0):
                    notes[i] = trial
                    fixed = True
            if not fixed and cur[k0] > drop_at:
                gone = bits[-1]
                if float(gone[k0:].sum()) < base - 0.5 or not post:
                    drop.add(i)
                    fixed = True
            did += fixed
        notes = [n for k, n in enumerate(notes) if k not in drop]
        changed += did
        if not did:
            break
    return notes, changed


# Share of slides after which the tracing hand gets a beat or more before its next note, by where
# the slide left that hand (well-liked DX charts 13-14+, tools/flow_own.py).
SLIDE_REST = {"home": 0.407, "centre": 0.385, "far": 0.374, "crossed": 0.448}   # official, by-gut simulator


def hand_class(pos, h):
    ex = pos[h][0] if h else -pos[h][0]                # > 0: on its own side
    if ex < -0.6:
        return "far"
    if pos[0][0] > pos[1][0] + 0.35:
        return "crossed"
    return "centre" if ex < 0.25 else "home"


def after_slides(notes, sim=None):
    """For every traced slide: (where it left the hand, beats until that hand plays again,
    index of that next note, beats until the one after it)."""
    sim = sim or player.simulate(notes)
    tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
    pos = [(-0.9, 0.0), (0.9, 0.0)]
    last = [None, None]
    rows = []
    for m in sim["moves"]:
        if m["flag"]:
            continue
        x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
        if x is None:
            continue
        h = m["hand"]
        if m["kind"] != "slide":
            if last[h] is not None:
                if last[h]["next"] is None:
                    last[h]["next"] = m["i"]
                    last[h]["gap"] = (m["t"] - last[h]["te"]) * last[h]["bpm"] / 60.0
                else:
                    last[h]["gap2"] = (m["t"] - last[h]["te"]) * last[h]["bpm"] / 60.0
                    rows.append(last[h])
                    last[h] = None
        pos[h] = x["end_pos"]
        if m["kind"] == "slide":
            if last[h] is not None and last[h]["next"] is not None:
                rows.append(last[h])
            last[h] = {"cls": hand_class(pos, h), "te": x["end_t"], "bpm": notes[m["i"]]["bpm"], "next": None, "gap": 99.0, "gap2": 99.0,
                       "slide": m["i"]}
    rows += [r for r in last if r is not None and r["next"] is not None]
    return rows


# After a slide that changes sides, the next note of the chart falls exactly on the slide's end in 36%
# of cases in well-liked charts (stitched phrases: about half).
CROSS_AT_ONCE = 0.40
CROSS_REST = 0.11        # share of side-changing slides after which nothing at all happens for a beat


def _side(p):
    x = player.pos_of(p)[0]
    return 1 if x > 0.05 else -1 if x < -0.05 else 0


def settle(notes, S3, level=None):
    """Let a hand that has just traced a slide come back before it is needed again.

    Well-liked DX charts (tools/flow_own.py):
      - when the slide left the hand away from its own side, that hand is needed again within an 8th
        note in only 1.4% of cases: such notes go, always (if the note is a hold, slide or break and not
        where the slide ended, the slide becomes a tap instead);
      - the tracing hand gets a beat or more before its next note after 36-47% of slides (most when
        the hands ended crossed): where a chart falls short, the note the hand would have to hurry
        to is dropped, the one the music supports least first;
      - a note right on the end of a side-changing slide is fine, but not after every other slide."""
    cut = 0
    light = lambda i: notes[i]["k"] in ("tap", "touch") and not notes[i].get("br")
    for _ in range(4):
        rows = after_slides(notes)
        drop = {x["next"] for x in rows if x["cls"] != "home" and x["gap"] <= 0.5001 and light(x["next"])}
        # The hand is needed at once for a hold, a slide or a break, which cannot simply go: if that note is
        # not where the slide ended (a chain), the slide itself becomes a tap and no hand is carried off.
        taps = 0
        for x in rows:
            if x["cls"] == "home" or x["gap"] > 0.5001 or light(x["next"]):
                continue
            sl, nx = notes[x["slide"]], notes[x["next"]]
            if sl["k"] != "slide" or sl.get("nohead"):
                continue
            there = player.pos_of(nx["p"])
            if min(math.dist(there, player.pos_of(s_["segs"][-1][1])) for s_ in sl["slides"]) > 0.3:
                sl["k"] = "tap"
                sl.pop("slides", None)
                taps += 1
        if taps:
            cut += taps
            continue
        for cls, tgt in SLIDE_REST.items():
            r = [x for x in rows if x["cls"] == cls]
            if len(r) < 3:
                continue
            need = int(round(tgt * len(r))) - sum(1 for x in r if x["gap"] >= 1.0 or x["next"] in drop)
            if need <= 0:
                continue
            cands = [x for x in r if x["gap"] < 1.0 and x["gap2"] >= 1.0 and light(x["next"]) and x["next"] not in drop]
            cands.sort(key=lambda x: (x["gap"] > 0.5001, support_of(notes[x["next"]], S3)))   # the rushed ones first
            for x in cands[:need]:
                drop.add(x["next"])
        if not drop:
            # notes sitting exactly on the end of a side-changing slide
            ends = []
            at = {}
            for i, n in enumerate(notes):
                if not n.get("nohead"):
                    at.setdefault(round(float(n["t"]) * 96), []).append(i)
            n_cross = 0
            for n in notes:
                if n["k"] != "slide":
                    continue
                for sl in n["slides"]:
                    if _side(n["p"]) * _side(sl["segs"][-1][1]) < 0:
                        n_cross += 1
                        te = round((float(n["t"]) + float(sl["delay"]) + float(sl["dur"])) * 96)
                        g = at.get(te, [])
                        if g:
                            ends.append(g)
            extra = len(ends) - int(round(CROSS_AT_ONCE * n_cross))
            if extra > 0:
                c = [g for g in ends if len(g) == 1 and light(g[0])]
                c.sort(key=lambda g: support_of(notes[g[0]], S3))
                drop.update(g[0] for g in c[:extra])
        if not drop:
            # the whole chart pausing for a beat after a side-changing slide: 12% of them in well-liked charts
            heads = sorted((float(n["t"]), i) for i, n in enumerate(notes) if not n.get("nohead"))
            info = []
            for n in notes:
                if n["k"] != "slide":
                    continue
                for sl in n["slides"]:
                    if _side(n["p"]) * _side(sl["segs"][-1][1]) < 0:
                        te = float(n["t"]) + float(sl["delay"]) + float(sl["dur"])
                        info.append([i for t, i in heads if te - 1e-6 <= t < te + 1.0 - 1e-6])
            if len(info) >= 5:
                need = int(round(CROSS_REST * len(info))) - sum(1 for ins in info if not ins)
                if need > 0:
                    c = [ins for ins in info if 1 <= len(ins) <= 2 and all(light(i) for i in ins)]
                    c.sort(key=lambda ins: sum(support_of(notes[i], S3) for i in ins))
                    for ins in c[:need]:
                        drop.update(ins)
        if not drop:
            break
        cut += len(drop)
        notes = [n for k, n in enumerate(notes) if k not in drop]
    return notes, cut


def unpair(notes):
    """A chord on 2+3 or 6+7 makes the far hand reach right across the screen (under 1% of chords in
    well-liked charts).  Move one of the two notes to the place the placement model likes best."""
    from . import handlm
    deep = ({2, 3}, {6, 7})
    by = {}
    for i, n in enumerate(notes):
        if isinstance(n["p"], int) and not n.get("nohead"):
            by.setdefault(round(n["sec"], 3), []).append(i)
    fixed, drop = 0, set()
    for t, g in sorted(by.items()):
        if len(g) != 2 or {notes[g[0]]["p"], notes[g[1]]["p"]} not in deep:
            continue
        a, b = g
        lo = max(0, a - 50)
        pre = [m for m in notes[lo:a] if m["sec"] < notes[a]["sec"] - 1e-4]
        post = [m for k, m in enumerate(notes[a:a + 8], a) if k not in g and m["sec"] > notes[a]["sec"] + 1e-4][:4]
        held = {m["p"] for m in pre if m["k"] == "hold" and m["sec"] + float(m.get("dur", 0)) * 60.0 / m["bpm"] > notes[a]["sec"] - 0.05}
        opts = []
        for mv, keep in ((a, b), (b, a)):
            for q in range(1, 9):
                if q in held or q == notes[keep]["p"] or {q, notes[keep]["p"]} in deep or q == notes[mv]["p"]:
                    continue
                opts.append((mv, _move_to(notes[mv], q), keep))
        if handlm.model() is not None and opts:
            bits = handlm.surprise_many([[notes[k_], o] + post for _, o, k_ in opts], prefix=pre)
            order = sorted(range(len(opts)), key=lambda k: float(bits[k].sum()))
        else:
            order = sorted(range(len(opts)), key=lambda k: rules.ring_dist(opts[k][1]["p"], notes[opts[k][0]]["p"]))
        bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
        near = [m for k, m in enumerate(notes) if k not in g and abs(m["sec"] - notes[a]["sec"]) < 2.5]
        base = bad(near + [notes[a], notes[b]])
        for k in order:
            mv, o, keep = opts[k]
            if bad(near + [o, notes[keep]]) <= base:
                notes[mv] = o
                fixed += 1
                break
        else:
            taps = [k for k in g if notes[k]["k"] == "tap"]
            if taps:
                drop.add(taps[0])
                fixed += 1
    return [n for k, n in enumerate(notes) if k not in drop], fixed


# Share of touch sections that well-liked DX charts enter / leave within an 8th note of a tap,
# hold or slide (tools/touch_edges.py); the rest get more time.
# Official shares of switches within an 8th are 25% (in) and 19% (out). Later stages remove some more,
# so the limits here sit a little above them; tools/round3_eval.py checks where charts end up.
TOUCH_IN = float(os.environ.get("TOUCH_IN", 0.25))      # official: 25% in, 19% out (checked again at the very end)
TOUCH_OUT = float(os.environ.get("TOUCH_OUT", 0.20))


def _touch_edges(notes):
    """(kind 'in'/'out', gap in beats, indices of the touch-side group, indices of the other group)"""
    by = {}
    for i, n in enumerate(notes):
        if not n.get("nohead"):
            by.setdefault(round(float(n["t"]), 4), []).append(i)
    ts = sorted(by)
    out = []
    for a, b in zip(ts, ts[1:]):
        ta = all(notes[i]["k"] in ("touch", "thold") for i in by[a])
        tb = all(notes[i]["k"] in ("touch", "thold") for i in by[b])
        tb_any = any(notes[i]["k"] in ("touch", "thold") for i in by[b])
        if not ta and tb_any:
            out.append(("in", b - a, [i for i in by[b] if notes[i]["k"] in ("touch", "thold")], by[a]))
        elif ta and not tb_any:
            out.append(("out", b - a, by[a], by[b]))
    return out


def _as_tap(notes, i):
    """Touch note i as a tap on the button the placement model finds most natural there."""
    from . import handlm
    n = notes[i]
    pre = [m for m in notes[max(0, i - 50):i] if m["sec"] < n["sec"] - 1e-4]
    now = [m for k, m in enumerate(notes[max(0, i - 4):i + 5], max(0, i - 4)) if k != i and abs(m["sec"] - n["sec"]) < 1e-4]
    post = [m for m in notes[i + 1:i + 8] if m["sec"] > n["sec"] + 1e-4][:3]
    held = {m["p"] for m in pre if m["k"] == "hold" and m["sec"] + float(m.get("dur", 0)) * 60.0 / m["bpm"] > n["sec"] - 0.05}
    opts = [q for q in range(1, 9) if q not in held and q not in {m["p"] for m in now}]
    if not opts:
        return None
    here = player.pos_of(n["p"])
    cands = [dict(n, k="tap", p=q) for q in opts]
    if handlm.model() is not None:
        bits = handlm.surprise_many([now + [c] + post for c in cands], prefix=pre)
        k0 = len(now)
        order = sorted(range(len(opts)), key=lambda k: float(bits[k][k0:].sum()) + 0.8 * math.dist(here, player.BTN[opts[k]]))
    else:
        order = sorted(range(len(opts)), key=lambda k: math.dist(here, player.BTN[opts[k]]))
    near = [m for k, m in enumerate(notes) if k != i and abs(m["sec"] - n["sec"]) < 2.5]
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
    base = bad(near)
    for k in order:
        if bad(near + [cands[k]]) <= base:
            return cands[k]
    return None


def touch_edges(notes, S3):
    """Give the eye time when a chart switches between touch notes and the ring.

    Touch notes appear in place instead of travelling outwards, so players read them later.  Well-liked
    charts switch within an 8th note only once in four (into touches) or five (out of them).  Beyond
    that share, fastest switches first:
      - one or two touches standing alone among ring notes become taps (the rhythm stays);
      - otherwise the touch at the switch is dropped, which opens the gap."""
    cut = 0
    for _ in range(4):
        ed = _touch_edges(notes)
        # touch runs: consecutive all-touch moments
        by = {}
        for i, n in enumerate(notes):
            if not n.get("nohead"):
                by.setdefault(round(float(n["t"]), 4), []).append(i)
        run_of, cur = {}, []
        for t in sorted(by) + [None]:
            if t is not None and all(notes[i]["k"] in ("touch", "thold") for i in by[t]):
                cur.append(t)
                continue
            members = [i for u in cur for i in by[u]]
            for i in members:
                run_of[i] = (len(cur), members)
            cur = []
        drop, conv = set(), {}
        for kind, tgt in (("in", TOUCH_IN), ("out", TOUCH_OUT)):
            e = [x for x in ed if x[0] == kind]
            if len(e) < 4:
                continue
            quick = [x for x in e if x[1] <= 0.5001]
            extra = len(quick) - int(round(tgt * len(e)))
            quick = [x for x in quick if all(notes[i]["k"] == "touch" for i in x[2])]
            quick.sort(key=lambda x: (x[1], sum(support_of(notes[i], S3) for i in x[2])))     # the fastest switches first
            for x in quick:
                if extra <= 0:
                    break
                if any(i in drop or i in conv for i in x[2]):
                    extra -= 1                      # already dealt with from the other side
                    continue
                length, members = run_of.get(x[2][0], (9, []))
                done = False
                if length <= 2 and len(members) <= 2 and all(notes[i]["k"] == "touch" and not notes[i].get("br") for i in members):
                    trial = {}
                    for i in members:
                        c = _as_tap(notes, i)
                        if c is None:
                            break
                        trial[i] = c
                    else:
                        conv.update(trial)
                        done = True
                if not done:
                    drop.update(x[2])
                extra -= 1
        if not drop and not conv:
            break
        cut += len(drop) + len(conv)
        for i, c in conv.items():
            notes[i] = c
        notes = [n for k, n in enumerate(notes) if k not in drop]
    return notes, cut


PIN_FAR = 0.015        # share of the free hand's moves during a hold that may be quick and far (official: 1.5%)


def pin_guard(notes):
    """Last word on the free hand while the other one holds.

    Earlier stages move such notes within reach, and later ones (placement, blind spots, rules) can move
    them again.  Whatever is left beyond the official share of quick, far moves is dropped if it is a
    plain tap or touch: a breather for the free hand instead of a lunge."""
    cut = 0
    for _ in range(3):
        sim = player.simulate(notes)
        tk = {(x["i"], x["kind"], round(x["t"], 4)): x for x in sim["tasks"]}
        pinned = [[], []]
        for m in sim["moves"]:
            x = tk.get((m["i"], m["kind"], round(m["t"], 4)))
            if x is not None and m["kind"] == "hold" and float(notes[m["i"]].get("dur", 0)) >= 0.95:   # holds of a beat or more
                pinned[m["hand"]].append((m["t"], x["end_t"]))
        free = [m for m in sim["moves"] if not m["flag"] and m["kind"] != "slide" and
                any(a + 1e-4 < m["t"] < b - 1e-4 for a, b in pinned[1 - m["hand"]])]
        bad = [m for m in free if m["avail"] * notes[m["i"]]["bpm"] / 60.0 <= 0.5001 and m["d"] > 1.2]
        allowed = int(PIN_FAR * len(free))
        bad = [m for m in bad if notes[m["i"]]["k"] in ("tap", "touch") and not notes[m["i"]].get("br")]
        bad.sort(key=lambda m: -m["d"])
        drop = {m["i"] for m in bad[:max(0, len(bad) - allowed)]}
        if not drop:
            break
        cut += len(drop)
        notes = [n for k, n in enumerate(notes) if k not in drop]
    return notes, cut


def unblind(notes, level=None):
    """Take notes out of blind spots (autochart/blind.py).

    - A head that arrives in the tail of a hold on its own button: the hold is let go earlier.
    - A tap or touch that has to be read under a pinned arm, or that is drawn on top of another note,
      moves to the most natural other place that is in plain view, if there is one that reads about as
      naturally (within a bit for arm cover, which official charts also have now and then; within
      2.5 bits for stacked notes, which they almost never have)."""
    from . import blind, handlm
    changed = 0
    use_lm = handlm.model() is not None
    limit = handlm.ref("good_p95", 4.3) if use_lm else 0.0
    for _ in range(2):
        notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
        did = 0
        for i, kind in blind.stacks(notes).items():
            if kind != "hold tail":
                continue
            n = notes[i]
            for h in notes:
                if h is n or h["k"] != "hold" or h["p"] != n["p"]:
                    continue
                spb = 60.0 / h["bpm"]
                e = h["sec"] + float(h["dur"]) * spb
                if e - 1e-4 <= n["sec"] <= e + blind.TAIL:
                    new = math.floor((n["sec"] - blind.TAIL - 0.03 - h["sec"]) / spb * 4.0) / 4.0
                    if new >= 0.5:
                        h["dur"] = new
                    else:
                        h["k"] = "tap"
                        h.pop("dur", None)
                    did += 1
        if use_lm:
            sim = player.simulate(notes)
            pins = blind.pinned(notes, sim)
            flagged = dict(blind.stacks(notes))
            flagged.update({i: "arm" for i in blind.arm_cover(notes, pins=pins)})
            for i in sorted(flagged):
                n, kind = notes[i], flagged[i]
                if kind == "hold tail" or n["k"] not in ("tap", "touch") or n.get("nohead"):
                    continue
                pre = [m for m in notes[max(0, i - 60):i] if m["sec"] < n["sec"] - 1e-4]
                now = [m for k, m in enumerate(notes[max(0, i - 4):i + 5], max(0, i - 4)) if k != i and abs(m["sec"] - n["sec"]) < 1e-4]
                post = [m for m in notes[i + 1:i + 9] if 1e-4 < m["sec"] - n["sec"] <= 1.6][:5]
                taken = {m["p"] for m in now}
                held = {m["p"] for m in pre if m["k"] in ("hold", "thold") and m["sec"] + float(m.get("dur", 0)) * 60.0 / m["bpm"] > n["sec"] - 0.05}
                opts = [q for q in (range(1, 9) if isinstance(n["p"], int) else handlm.SENS) if q != n["p"] and q not in taken and q not in held]
                if not opts:
                    continue
                cands = [dict(n, p=q) for q in opts]
                bits = handlm.surprise_many([now + [n] + post] + [now + [c] + post for c in cands], prefix=pre)
                k0 = len(now)
                base = float(bits[0][k0:].sum())
                slack = 1.0 if kind == "arm" else 2.5
                near = [m for k, m in enumerate(notes) if k != i and abs(m["sec"] - n["sec"]) < 2.5]
                bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
                base_bad = None
                here = player.pos_of(n["p"])
                order = sorted(range(len(opts)), key=lambda k: (float(bits[k + 1][k0:].sum()) + 0.5 * math.dist(here, player.pos_of(opts[k]))))
                for k in order:
                    c, b = cands[k], bits[k + 1]
                    if float(b[k0:].sum()) > base + slack:
                        break
                    if b[k0] > max(limit, bits[0][k0]) or blind.cover_of(c, pins, skip=i):
                        continue
                    w = sorted(near + [c], key=lambda m: (m["sec"], str(m["p"])))
                    if any(w[j] is c for j in blind.stacks(w)):
                        continue
                    if base_bad is None:
                        base_bad = bad(near + [n])
                    if bad(near + [c]) <= base_bad:
                        notes[i] = c
                        did += 1
                        break
        changed += did
        if not did:
            break
    return notes, changed


# share of the opening 10 seconds' sided notes on the right: act above / below, aim for
OPEN_HI, OPEN_AIM = 0.58, 0.55
# The lower line is the player's, not the corpus's: most players lead with the right hand, so patterns should lean
# slightly right.  (It was 46%, aim for 50%: near the official 10th percentile, which let openings lean left.)
OPEN_LO, OPEN_AIM_LO = 0.50, 0.52


def _mirror(p):
    if isinstance(p, int):
        return 9 - p
    if p[0] == "C":
        return p
    i = int(p[1])
    return p[0] + str(9 - i if p[0] in "AB" else (9 - i) % 8 + 1)


def open_balance(notes, level=None):
    """The right hand leads the opening; it should neither play it alone nor be left out of it.

    A borrowed phrase is flipped as a whole, so an opening comes out right-led or left-led with little in
    between.  Well-liked charts have 51% of their first ten seconds' notes on the right (80% of them between
    44% and 60%).  Above 58%, single taps and touches on the right move to their mirror place on the left
    until it is 55%; below 50%, those on the left move right until it is 52%.  Most natural move first, as
    long as the place reads about as naturally there, is in plain view, breaks no rule and asks no more of
    the hands.  Notes that the hand of the other side already has to reach across for go first and more
    readily: of those, one half of a chord and a hold may move too (hold 2 with the left hand reaching over
    it for a tap on 1 becomes the plain pair 2 and 8).  The first note and the slides stay where they are, and
    so do the other chords and holds."""
    from . import blind, handlm
    if handlm.model() is None:
        return notes, 0
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    side = lambda q: player.pos_of(q)[0]
    limit = handlm.ref("good_p95", 4.3)
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
    moved = 0
    way = 0                                  # +1: too much on the right, -1: too much on the left
    for _ in range(10):
        heads = [i for i, n in enumerate(notes) if not n.get("nohead")]
        if not heads:
            break
        t0 = notes[heads[0]]["sec"]
        w = [i for i in heads if notes[i]["sec"] - t0 <= 10.0 and abs(side(notes[i]["p"])) > 0.05]
        r = [i for i in w if side(notes[i]["p"]) > 0]
        if len(w) < OPEN_FEW:
            break
        if not way:
            way = 1 if len(r) > OPEN_HI * len(w) + 1e-9 else -1 if len(r) < OPEN_LO * len(w) - 1e-9 else 0
            if not way:
                break
        elif (way > 0 and len(r) <= OPEN_AIM * len(w) + 1e-9) or (way < 0 and len(r) >= OPEN_AIM_LO * len(w) - 1e-9):
            break
        sim = player.simulate(notes)
        pins = blind.pinned(notes, sim)
        # notes the hand of the other side already plays: (right-side note, left hand) or the reverse
        across = {m["i"]: m["hand"] == (0 if way > 0 else 1) for m in sim["moves"] if m["kind"] != "slide" and not m["flag"]}
        worst = lambda sm, t, t2: max([9.0 if m["flag"] else m["effort"] for m in sm["moves"] if t - 1.0 <= m["t"] <= t2 + 1.0] or [0.0])
        best = None
        for i in (r if way > 0 else [k for k in w if side(notes[k]["p"]) < 0]):
            n = notes[i]
            far = bool(across.get(i))                      # the other side's hand is reaching across for it
            if i == w[0] or n.get("br") or n["k"] not in (("tap", "touch", "hold", "thold") if far else ("tap", "touch")):
                continue
            now = [(k, m) for k, m in enumerate(notes[max(0, i - 4):i + 5], max(0, i - 4)) if k != i and abs(m["sec"] - n["sec"]) < 1e-4]
            if now and not far:
                continue                                   # chords stay as they are
            end = n["sec"] + (float(n.get("dur", 0)) * 60.0 / n["bpm"] if n["k"] in ("hold", "thold") else 0.0)
            pre = [m for m in notes[max(0, i - 60):i] if m["sec"] < n["sec"] - 1e-4] + [m for k, m in now if k < i]
            post = ([m for k, m in now if k > i] + [m for m in notes[i + 1:i + 9] if 1e-4 < m["sec"] - n["sec"] <= 1.6])[:5]
            q = _mirror(n["p"])
            held = {m["p"] for m in pre if m["k"] in ("hold", "thold") and m["sec"] + float(m.get("dur", 0)) * 60.0 / m["bpm"] > n["sec"] - 0.05}
            if q in held or any(m["p"] == q for _, m in now):
                continue
            if end > n["sec"] and any(m["p"] == q and n["sec"] - 0.05 < m["sec"] < end + 0.05 for k, m in enumerate(notes) if k != i):
                continue                                   # a hold must find its new place free for as long as it lasts
            c = dict(n, p=q)
            bits = handlm.surprise_many([[n] + post, [c] + post], prefix=pre)
            gain = float(bits[1].sum()) - float(bits[0].sum())
            # a note the other side's hand already has to reach across for may move more freely
            slack = 1.6 if across.get(i) else 1.0
            if gain > slack or bits[1][0] > max(limit, bits[0][0]) or blind.cover_of(c, pins, skip=i):
                continue
            near = [m for k, m in enumerate(notes) if k != i and abs(m["sec"] - n["sec"]) < 2.5]
            wn = sorted(near + [c], key=lambda m: (m["sec"], str(m["p"])))
            if any(wn[j] is c for j in blind.stacks(wn)) or bad(near + [c]) > bad(near + [n]):
                continue
            trial = notes[:i] + [c] + notes[i + 1:]
            if worst(player.simulate(trial), n["sec"], end) > worst(sim, n["sec"], end) + 0.05:
                continue
            key = gain - (1.0 if across.get(i) else 0.0)
            if best is None or key < best[0]:
                best = (key, i, c)
        if best is None:
            break
        notes[best[1]] = best[2]
        notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
        moved += 1
    return notes, moved


# While one hand is on a long hold, the other hand sometimes has to play beyond it (the left hand to the right
# of the right hand, or the reverse).  Official charts ask that for 7% of the notes played during a hold of
# 0.75 s or more; charts stitched from borrowed phrases came out at about twice that (tools/hold_cross.py).
HOLD_CROSS = float(os.environ.get("HOLD_CROSS", 0.07))
CROSS_MARGIN, CROSS_LONG = 0.15, 0.75


def hold_cross(notes, sim):
    """([(index of the note played, index of the hold, how far beyond the holding hand)], notes played during long holds)."""
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    mv = [m for m in sim["moves"] if not m["flag"]]
    holds = [(m["t"], tk[(m["i"], "hold")]["end_t"], m["hand"], player.pos_of(notes[m["i"]]["p"])[0], m["i"]) for m in mv
             if m["kind"] == "hold" and (m["i"], "hold") in tk and tk[(m["i"], "hold")]["end_t"] - m["t"] >= CROSS_LONG]
    ev, n = [], 0
    for m in mv:
        if m["kind"] == "slide":
            continue
        for t0, t1, h, hx, hi in holds:
            if h != m["hand"] and t0 + 0.02 < m["t"] < t1 - 0.05:
                x = player.pos_of(notes[m["i"]]["p"])[0]
                b = (x - hx) if m["hand"] == 0 else (hx - x)
                n += 1
                if b > CROSS_MARGIN:
                    ev.append((m["i"], hi, b))
                break
    return ev, n


def uncross(notes, level=None):
    """During a long hold, keep the free hand on its own side of the holding hand about as often as official charts do.

    A single tap, touch or hold that the free hand has to play beyond the holding hand moves to its mirror
    place, the one furthest beyond first, as long as it reads about as naturally there, is in plain view,
    breaks no rule, asks no more of the hands, and really ends the crossing.  Where that cannot be done the
    hold is let go earlier instead, just before that note, so that either hand can take it (never to less
    than 40% of its length).  Stops at the official share."""
    from fractions import Fraction
    from . import blind, handlm
    if handlm.model() is None or HOLD_CROSS >= 1.0:
        return notes, 0
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    limit = handlm.ref("good_p95", 4.3)
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
    worst = lambda sm, t: max([9.0 if m["flag"] else m["effort"] for m in sm["moves"] if abs(m["t"] - t) <= 1.0] or [0.0])
    order = lambda w: sorted(w, key=lambda m: (m["sec"], str(m["p"])))
    moved, stuck = 0, set()
    sim = player.simulate(notes)

    def mirrored(i):
        x = notes[i]
        if x["k"] not in ("tap", "touch", "hold") or x.get("br"):
            return None
        if any(k != i and abs(m["sec"] - x["sec"]) < 1e-4 for k, m in enumerate(notes[max(0, i - 4):i + 5], max(0, i - 4))):
            return None                                    # chords stay as they are
        q = _mirror(x["p"])
        if q == x["p"]:
            return None
        pre = [m for m in notes[max(0, i - 60):i] if m["sec"] < x["sec"] - 1e-4]
        post = [m for m in notes[i + 1:i + 9] if 1e-4 < m["sec"] - x["sec"] <= 1.6][:5]
        if q in {m["p"] for m in pre if m["k"] in ("hold", "thold") and m["sec"] + float(m.get("dur", 0)) * 60.0 / m["bpm"] > x["sec"] - 0.05}:
            return None
        c = dict(x, p=q)
        bits = handlm.surprise_many([[x] + post, [c] + post], prefix=pre)
        if float(bits[1].sum()) - float(bits[0].sum()) > 1.6 or bits[1][0] > max(limit, bits[0][0]):
            return None
        if blind.cover_of(c, blind.pinned(notes, sim), skip=i):
            return None
        near = [m for k, m in enumerate(notes) if k != i and abs(m["sec"] - x["sec"]) < 2.5]
        wn = order(near + [c])
        if any(wn[j] is c for j in blind.stacks(wn)) or bad(near + [c]) > bad(near + [x]):
            return None
        return order(notes[:i] + [c] + notes[i + 1:])

    def released(i, hi):
        x, h = notes[i], notes[hi]
        if h["k"] not in ("hold", "thold"):
            return None
        room = (x["sec"] - h["sec"] - 0.06) * h["bpm"] / 60.0          # beats the hold may still last
        nd = math.floor(room * 2 + 1e-6) / 2.0
        if nd < max(0.5, 0.4 * float(h["dur"])) or nd >= float(h["dur"]) - 1e-6:
            return None                                    # never cut a hold to less than 40% of its length
        c = dict(h, dur=Fraction(int(round(nd * 2)), 2) if isinstance(h["dur"], Fraction) else nd)
        near = [m for k, m in enumerate(notes) if k != hi and abs(m["sec"] - h["sec"]) < 2.5 + float(h["dur"]) * 60.0 / h["bpm"]]
        if bad(near + [c]) > bad(near + [h]):
            return None
        return order(notes[:hi] + [c] + notes[hi + 1:])

    allowed = None
    for _ in range(60):
        ev, n = hold_cross(notes, sim)
        if allowed is None:
            allowed = HOLD_CROSS * n                       # of the notes played during long holds as the chart came in
        if not n or len(ev) <= allowed:
            break
        done = False
        for i, hi, b in sorted(ev, key=lambda e: -e[2]):
            x = notes[i]
            if id(x) in stuck:
                continue
            stuck.add(id(x))
            for trial in (mirrored(i), released(i, hi)):
                if trial is None:
                    continue
                sim2 = player.simulate(trial)
                if worst(sim2, x["sec"]) > worst(sim, x["sec"]) + 0.05 or len(hold_cross(trial, sim2)[0]) >= len(ev):
                    continue
                notes, sim, moved, done = trial, sim2, moved + 1, True
                break
            if done:
                break
        if not done:
            break
    return notes, moved


# A stretch of the chart between two rests is played on its own: nothing is held over the rest and both hands
# are free again.  12% of well-liked charts (5% of those for songs without fast runs) contain such a section
# that reads left-handed by more than 5 bits; two of nine charts of the test song did, one of them over 170
# notes, and that chart read mirrored as a whole.
SECTION_LEFT = float(os.environ.get("SECTION_LEFT", 5.0))
SECTION_FROM = float(os.environ.get("SECTION_FROM", 5.0))     # sections that start this many seconds in, or later


def _note_end(n):
    spb = 60.0 / n["bpm"]
    e = n["sec"] + float(n.get("dur", 0) or 0) * spb
    for sl in n.get("slides") or []:
        e = max(e, n["sec"] + (float(sl.get("delay", 1)) + float(sl.get("dur", 0))) * spb)
    return e


def sections(notes, rest_beats=1.0):
    """Index ranges [a, b) of the stretches between rests of `rest_beats` or more with nothing held or sliding."""
    out, a, busy = [], 0, -1e9
    for i, n in enumerate(notes):
        if i > a and n["sec"] - busy >= rest_beats * 60.0 / n["bpm"] - 1e-6:
            out.append((a, i))
            a = i
        busy = max(busy, _note_end(n))
    if len(notes) > a:
        out.append((a, len(notes)))
    return out


def rehand(notes, level=None):
    """Mirror a self-contained section that reads strongly left-handed.

    Sections are the stretches between rests (a beat or more with nothing held).  One that the handedness model
    reads as left-handed by more than SECTION_LEFT bits is mirrored left to right, if the mirrored section
    then reads right-handed, breaks no more rules, hides no more notes under an arm and asks no more of the
    hands.  A section that starts in the first five seconds is left to the opening's own checks (it used to be
    the first ten, which left a left-handed section that starts seven seconds in to nobody)."""
    from . import blind, orient
    from .patterns import tf_note
    if orient.model() is None or SECTION_LEFT <= 0 or not notes:
        return notes, 0
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    mir = lambda ns: [dict(n, **{k: v for k, v in tf_note(n, 0, True).items() if k in ("p", "slides")}) for n in ns]
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)

    def strain(sm, t0, t1):
        e = [9.0 if m["flag"] else m["effort"] for m in sm["moves"] if t0 - 0.5 <= m["t"] <= t1 + 0.5]
        return (max(e) if e else 0.0), (sum(e) / len(e) if e else 0.0)

    t_start = notes[0]["sec"]
    done, sim = 0, None
    for a, b in sections(notes):
        sec = notes[a:b]
        if b - a < 8 or sec[0]["sec"] - t_start < SECTION_FROM:
            continue
        pre = notes[max(0, a - 60):a]
        m = mir(sec)
        x, y = orient.bits([sec, m], prefix=pre)
        if float(x.sum() - y.sum()) / 2.0 > -SECTION_LEFT:
            continue
        t0, t1 = sec[0]["sec"], max(_note_end(n) for n in sec)
        near = [n for k, n in enumerate(notes) if (k < a or k >= b) and t0 - 2.5 <= n["sec"] <= t1 + 2.5]
        if bad(near + m) > bad(near + sec):
            continue
        trial = notes[:a] + m + notes[b:]
        sim = sim or player.simulate(notes)
        sim2 = player.simulate(trial)
        (w0, e0), (w1, e1) = strain(sim, t0, t1), strain(sim2, t0, t1)
        if w1 > w0 + 0.05 or e1 > e0 * 1.05 + 0.01:
            continue
        def cov(nn, sm):
            pins = blind.pinned(nn, sm)
            return sum(1 for k in range(a, b) if not nn[k].get("nohead") and blind.cover_of(nn[k], pins, skip=k))
        if cov(trial, sim2) > cov(notes, sim):
            continue
        notes, sim, done = trial, sim2, done + 1
    return sorted(notes, key=lambda n: (n["sec"], str(n["p"]))), done


SLIDE_ROOM = float(os.environ.get("SLIDE_ROOM", 1.0))


def slide_room(notes, S3=None, level=None):
    """Last look: give a hand the time to reach what it has to play.

    The stages after `humanize` move, mirror and remove notes, and `humanize` itself leaves slide traces alone,
    so a few moves no hand can make in time survive: a trace the tracing hand cannot get to (effort above
    SLIDE_ROOM; 1.0 = the fastest a hand moves in official charts; 0.5% of traces in official DX charts 13-14,
    0.2% in generated ones), or any other move above the level's hardest typical move.  They are exactly the
    hurried moves around slides and touch notes that players dislike.  Tried in this order, the first that
    brings the hardest move within a second back under the limit wins:
      - drop the note itself if it is a plain tap or touch (not for a slide: its star stays);
      - drop one plain tap or touch just before it (the one the music supports least first);
      - if the star carries two slides, drop the one this hand would have had to trace;
      - turn the slide into a tap."""
    if SLIDE_ROOM <= 0:
        return notes, 0
    cap = max(SLIDE_ROOM, ref(level, "effort_max", 2, 1.5)) if level else 1.5
    over = lambda z: z["flag"] == 0 and z["effort"] > (SLIDE_ROOM if z["kind"] == "slide" else cap)
    plain = lambda k: notes[k]["k"] in ("tap", "touch") and not notes[k].get("br")
    changed = 0
    for _ in range(8):
        sim = player.simulate(notes)
        mv = sim["moves"]
        bad = [m for m in mv if over(m)]
        if not bad:
            break
        m = max(bad, key=lambda z: z["effort"])
        i, t = m["i"], m["t"]
        lim = SLIDE_ROOM if m["kind"] == "slide" else cap

        def worst(trial):
            s2 = player.simulate(trial)
            return max([9.0 if z["flag"] else z["effort"] for z in s2["moves"] if t - 1.0 <= z["t"] <= t + 1.0] or [0.0])
        before = worst(notes)
        light = [z["i"] for z in mv if t - 0.6 <= z["t"] <= t + 0.05 and z["i"] != i and z["kind"] in ("tap", "touch") and plain(z["i"])]
        light = sorted(set(light), key=lambda k: support_of(notes[k], S3) if S3 is not None else 0.0)
        if m["kind"] != "slide" and plain(i):
            light = [i] + light
        trials = [[n for k, n in enumerate(notes) if k != j] for j in light]
        n = notes[i]
        if m["kind"] == "slide":
            if len(n["slides"]) > 1 and m.get("si") is not None:
                one = dict(n, slides=[s for k, s in enumerate(n["slides"]) if k != m["si"]])
                trials.append(notes[:i] + [one] + notes[i + 1:])
            if not n.get("nohead"):
                tap = {k: v for k, v in n.items() if k != "slides"}
                tap["k"] = "tap"
                trials.append(notes[:i] + [tap] + notes[i + 1:])
        done = False
        scored = []
        for trial in trials:
            w = worst(trial)
            scored.append((w, trial))
            if w <= lim:
                notes, done = trial, True
                break
        if not done and scored:
            w, trial = min(scored, key=lambda z: z[0])
            if w < before - 0.05:
                notes, done = trial, True
        if not done:
            break
        changed += 1
    return notes, changed


def centre_hold(n):
    """A touch hold on the centre line of the screen (C, or a sensor straight above or below it)."""
    return n["k"] == "thold" and abs(player.pos_of(n["p"])[0]) < 0.05


def centre_cap(notes, S3, per_1000):
    """No more touch holds on the centre line than 80% of official charts have (per 1000 notes; at least one
    is always allowed).  A hold in the middle pins a hand where both sides have to pass it: players take it with
    whichever hand is free (seven of seven on video, never the hand that suits what follows), so every note the
    other hand then plays on the far side crosses the held arm.  Official charts do that with a quarter of the
    notes played during centre holds and stitched charts with half or more.  The surplus holds become plain
    touch notes, the ones the free hand has to cross most first, then the ones the music supports least."""
    idx = [k for k, n in enumerate(notes) if centre_hold(n)]
    allow = max(1, int(per_1000 * len(notes) / 1000.0 + 0.5))
    if len(idx) <= allow:
        return notes, 0
    sim = player.simulate(notes)
    ev, _ = hold_cross(notes, sim)
    crossed = {}
    for i, hi, b in ev:
        crossed[hi] = crossed.get(hi, 0) + 1
    order = sorted(idx, key=lambda k: (-crossed.get(k, 0), support_of(notes[k], S3) if S3 is not None else 0.0))
    out = list(notes)
    for k in order[:len(idx) - allow]:
        n = {a: v for a, v in notes[k].items() if a != "dur"}
        n["k"] = "touch"
        out[k] = n
    return out, len(idx) - allow


def slide_quiet(notes, S3, cap):
    """Keep the notes that start while a slide is travelling under `cap` (a share of all onsets).

    The generator steers that share while it balances the chart, but the version it finally keeps is the one
    nearest the level, which can be one where the share came out high.  Plain taps and touch notes that start
    during a slide go, the ones the music supports least first, until the share is back under the cap: what
    is left around the slide is the pause official charts leave there."""
    from . import patterns
    dropped = 0
    for _ in range(4):
        g = patterns.groups(notes)
        if len(g) < 20:
            break
        sl = [x for x in notes if x["k"] == "slide" and x.get("slides")]
        spans = [(float(x["t"]) + min(float(s["delay"]) for s in x["slides"]), patterns.note_end(x)) for x in sl]
        busy = lambda tt: any(a < tt - 1e-6 and b > tt + 1e-6 for a, b in spans)
        at = {}
        for k, n in enumerate(notes):
            at.setdefault(round(float(n["t"]), 4), []).append(k)
        hot = [t for t in at if busy(t)]
        need = len(hot) - int(cap * len(g))
        if need <= 0:
            break
        plain = lambda k: notes[k]["k"] in ("tap", "touch") and not notes[k].get("br")
        cands = [t for t in hot if all(plain(k) for k in at[t])]
        cands.sort(key=lambda t: (len(at[t]), min(support_of(notes[k], S3) for k in at[t])))
        gone = {k for t in cands[:need] for k in at[t]}
        if not gone:
            break
        notes = [n for k, n in enumerate(notes) if k not in gone]
        dropped += len(gone)
    return notes, dropped


def slide_stretch(notes, spb, floor):
    """Let short slides run on into the rest that follows them, until `floor` of all slides travel a beat or more.

    The search is steered towards phrases with long slides, but the version of a chart that is finally kept
    can still come out with few (one test song in five under the 12% that nine official charts in ten reach).
    A slide whose tracing hand has nothing to do afterwards can simply take longer, as charters let slides fill
    a pause: it is given a full beat of travel if nothing at all starts in the time added, the tracing hand
    still rests a full beat after it, no rule is broken and no move gets harder.  The slides that need the
    least extra time go first."""
    if floor <= 0:
        return notes, 0
    notes = sorted(notes, key=lambda n: (n["t"], str(n["p"])))
    for n in notes:
        n["sec"] = float(n["t"]) * spb
    sl = [i for i, n in enumerate(notes) if n["k"] == "slide" and n.get("slides")]
    longest = lambda n: max(float(z["dur"]) for z in n["slides"])
    need = int(math.ceil(floor * len(sl) - 1e-9)) - sum(1 for i in sl if longest(notes[i]) >= 1.0)
    if len(sl) < 12 or need <= 0:
        return notes, 0
    sim = player.simulate(notes)
    mv = sorted(sim["moves"], key=lambda m: m["t"])
    nxt = {}                                              # trace of note i -> when its hand is needed next
    for k, m in enumerate(mv):
        if m["kind"] == "slide":
            later = [z["t"] for z in mv[k + 1:k + 40] if z["hand"] == m["hand"]]
            nxt[m["i"]] = min(nxt.get(m["i"], 1e9), later[0] if later else 1e9)
    onsets = sorted(set(round(float(n["t"]), 4) for n in notes))
    cands = []
    for i in sl:
        n = notes[i]
        d = longest(n)
        if d >= 1.0 or i not in nxt or len(n["slides"]) != 1:
            continue
        z = n["slides"][0]
        old = float(n["t"]) + float(z["delay"]) + d
        new = old + (1.0 - d)
        if any(old - 1e-4 <= t < new - 1e-4 for t in onsets):
            continue                                      # something starts in the time it would take up
        if nxt[i] < (new + 1.0) * spb - 1e-4:
            continue                                      # its hand would lose the beat of rest it has
        cands.append((1.0 - d, -(nxt[i] - new * spb), i))
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda q: q["sec"])) if x["sev"] >= 1)
    worst = lambda sm: (sum(1 for m in sm["moves"] if m["flag"]), max([m["effort"] for m in sm["moves"] if not m["flag"]] or [0.0]))
    w0 = worst(sim)
    done = 0
    for _, _, i in sorted(cands):
        if done >= need:
            break
        n = notes[i]
        c = dict(n, slides=[dict(n["slides"][0], dur=1.0)])
        a, b = max(0, i - 30), min(len(notes), i + 30)
        if bad(notes[a:i] + [c] + notes[i + 1:b]) > bad(notes[a:b]):
            continue
        trial = notes[:i] + [c] + notes[i + 1:]
        w1 = worst(player.simulate(trial))
        if w1[0] > w0[0] or w1[1] > w0[1] + 1e-6:
            continue
        notes, done = trial, done + 1
    return notes, done


def opening_hands(notes, seconds=10.0):
    """Who plays the opening, by the simulator: (share of its notes the right hand plays, longest run the
    left hand plays alone as a share of them, number of notes)."""
    mv = sorted([m for m in player.simulate(notes)["moves"] if m["kind"] != "slide" and not m["flag"]], key=lambda m: m["t"])
    if not mv:
        return 0.5, 0.0, 0
    mv = [m for m in mv if m["t"] - mv[0]["t"] <= seconds]
    run_ = best = 0
    for m in mv:
        run_ = run_ + 1 if m["hand"] == 0 else 0
        best = max(best, run_)
    return sum(1 for m in mv if m["hand"] == 1) / float(len(mv)), best / float(len(mv)), len(mv), mv[0]["hand"]


OPEN_FEW = 6             # a slow song's opening may hold only this many notes; ten used to be asked for, which let one
                         # with nine pass that the left hand played two thirds of


def left_led(m):
    """An opening the left hand plays most of.  Well-liked charts: the right hand plays 50% of the first ten
    seconds (80% of charts between 43 and 58; under 40% in 6% of them); the longest run by the left hand alone
    is 9% of the opening (80% between 4 and 25)."""
    return m[2] >= OPEN_FEW and (m[0] < 0.40 or m[1] > 0.40)


# Being left out of the opening is as rare for the left hand as for the right: in well-liked charts the right
# hand plays more than 60% of the first ten seconds in 6% of them and less than 40% in 6% (tools/openings.py).
OPEN_HAND_LO, OPEN_HAND_HI = 0.40, 0.62


def lopsided(m):
    """An opening one hand plays most of, whichever hand it is."""
    return left_led(m) or (m[2] >= 10 and (m[0] < OPEN_HAND_LO or m[0] > OPEN_HAND_HI))


def open_even(notes, seconds=10.0):
    """An opening that one hand plays nearly alone because the other is kept on a slide or a hold.

    Mirroring cannot mend that: it hands the same lopsided opening to the other hand.  The slide or hold that
    keeps the idle hand away while three or more notes go to the busy one becomes a plain tap (a touch hold a
    plain touch), if that brings the two hands nearer to even, without a new rule problem and without a move
    that is both harder than before and more than brisk (effort 0.6)."""
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda m: m["sec"])) if x["sev"] >= 1)
    changed = 0
    for _ in range(3):
        sim = player.simulate(notes)
        mv = sorted([m for m in sim["moves"] if m["kind"] != "slide" and not m["flag"]], key=lambda m: m["t"])
        if len(mv) < OPEN_FEW:
            break
        t0 = mv[0]["t"]
        mv = [m for m in mv if m["t"] - t0 <= seconds]
        share = sum(1 for m in mv if m["hand"] == 1) / float(len(mv))
        if len(mv) < OPEN_FEW or share >= OPEN_HAND_LO and (share <= OPEN_HAND_HI or len(mv) < 10):
            break
        busy = 1 if share > OPEN_HAND_HI else 0
        worst = lambda sm: max([9.0 if m["flag"] else m["effort"] for m in sm["moves"] if m["t"] - t0 <= seconds + 1.0] or [0.0])
        best = None
        for m in mv:
            n = notes[m["i"]]
            if m["hand"] == busy or n["k"] not in ("slide", "hold", "thold") or n.get("nohead"):
                continue
            end = _note_end(n)
            if sum(1 for x in mv if x["hand"] == busy and n["sec"] + 1e-4 < x["t"] <= end + 0.05) < 3:
                continue
            c = {k: v for k, v in n.items() if k not in ("slides", "dur")}
            c["k"] = "touch" if n["k"] == "thold" else "tap"
            trial = notes[:m["i"]] + [c] + notes[m["i"] + 1:]
            st = player.simulate(trial)
            tv = [x for x in st["moves"] if x["kind"] != "slide" and not x["flag"] and x["t"] - t0 <= seconds]
            ts = sum(1 for x in tv if x["hand"] == 1) / float(max(1, len(tv)))
            if abs(ts - 0.5) > abs(share - 0.5) - 0.04 or worst(st) > max(worst(sim) + 0.05, 0.6):
                continue
            near = [x for k, x in enumerate(notes) if k != m["i"] and abs(x["sec"] - n["sec"]) < 2.5]
            if bad(near + [c]) > bad(near + [n]):
                continue
            if best is None or abs(ts - 0.5) < best[0]:
                best = (abs(ts - 0.5), trial)
        if best is None:
            break
        notes = best[1]
        changed += 1
    return notes, changed


def open_turn(notes, level=None, seconds=10.0):
    """An opening one hand plays most of, where neither the mirror image nor freeing the idle hand helps: a stretch
    of one to five moments in it is turned left to right, slides included.

    The case it was made for: the right hand taps a star, the left has to trace it, and the right is stranded on
    the left half for the next two notes.  Only if the two hands come out between OPEN_HAND_LO and OPEN_HAND_HI,
    with no more presses on the other hand's half, nothing unreachable or rushed, no rule broken and an opening
    that reads no worse.  The first moment stays."""
    from . import ease, feel
    from .patterns import tf_note
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    m0 = opening_hands(notes, seconds)
    if m0[2] < OPEN_FEW or OPEN_HAND_LO <= m0[0] <= OPEN_HAND_HI:
        return notes, 0
    t0 = notes[0]["sec"]
    w = [i for i, n in enumerate(notes) if n["sec"] - t0 <= seconds]
    times = sorted({round(notes[i]["sec"], 4) for i in w})[1:]
    end = t0 + seconds + 4.0
    head = [n for n in notes if n["sec"] <= end]
    tail = notes[len(head):]
    bad = lambda ns: sum(1 for x in rules.check(ns) if x["sev"] >= 1)

    def state(ns):
        sim = player.simulate(ns)
        return (sum(p["wrong"] for p in feel.presses(ns, sim) if p["t"] - t0 <= seconds), len(ease.rushed(ns, sim)), bad(ns),
                max([x["effort"] for x in sim["moves"] if not x["flag"]] or [0.0]))
    base, b0 = state(head), opening_bits(notes, m0)
    best = None
    for a in range(len(times)):
        for k in range(1, 6):
            span = set(times[a:a + k])
            if len(span) < k:
                break
            trial = [dict(n, **{q: v for q, v in tf_note(n, 0, True).items() if q in ("p", "slides")}) if round(n["sec"], 4) in span else n for n in head]
            trial.sort(key=lambda n: (n["sec"], str(n["p"])))
            m1 = opening_hands(trial, seconds)
            if not OPEN_HAND_LO <= m1[0] <= OPEN_HAND_HI or m1[1] > 0.40 or (m1[3] == 0 and m0[3] == 1):
                continue
            st = state(trial)
            if st[0] > base[0] or st[1] > base[1] or st[2] > base[2] or st[3] > max(base[3] + 0.05, 0.6):
                continue
            b1 = opening_bits(trial, m1)
            if b1 < min(b0, 0.0) - 1e-6:
                continue
            rank = (round(abs(m1[0] - 0.53), 2), st[0], k, -b1)
            if best is None or rank < best[0]:
                best = (rank, trial)
    if best is None:
        return notes, 0
    return best[1] + tail, 1


OPEN_FIRST, OPEN_GAIN = 0.5, 0.2


def opening_bits(notes, m=None):
    """How much better the finished opening reads as it is than mirrored: the lower of the handedness model's
    readings over five and ten seconds, less OPEN_FIRST bits if the first note goes to the left hand (as it does
    in 17% of well-liked charts)."""
    from . import orient
    m = m or opening_hands(notes, INTRO_S)
    return min(orient.opening(notes, 5.0), orient.opening(notes, INTRO_S)) - (OPEN_FIRST if m[2] and m[3] == 0 else 0.0)


def open_way(notes):
    """Mirror the opening as a block if the finished chart's opening reads better that way.

    The generator decides which way round the opening goes while it lays the phrases out; the stages after
    that move notes, and laying the chart out again with the opening mirrored can come out no better.  This
    looks at the chart as it stands.  If its first five or ten seconds read better mirrored (opening_bits under
    zero), everything up to the first rest that comes five seconds or more into the chart is mirrored left to
    right, provided the opening then reads better by OPEN_GAIN bits, leaves neither hand out, breaks no more
    rules, hides no more notes under an arm and asks no more of the hands, at the join included."""
    from . import blind, orient
    from .patterns import tf_note
    if orient.model() is None or not notes:
        return notes, 0
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    m0 = opening_hands(notes, INTRO_S)
    b0 = opening_bits(notes, m0)
    if b0 >= 0.0:
        return notes, 0
    mir = lambda ns: [dict(n, **{k: v for k, v in tf_note(n, 0, True).items() if k in ("p", "slides")}) for n in ns]
    bad = lambda w: sum(1 for x in rules.check(sorted(w, key=lambda q: q["sec"])) if x["sev"] >= 1)
    t_start = notes[0]["sec"]
    sim = player.simulate(notes)
    cuts = []
    for rest in (1.0, 0.5):
        cuts += [a for a, _ in sections(notes, rest) if 5.0 <= notes[a]["sec"] - t_start <= 24.0 and a not in cuts]
    for b in sorted(cuts):
        head = notes[:b]
        trial = sorted(mir(head) + notes[b:], key=lambda n: (n["sec"], str(n["p"])))
        m1 = opening_hands(trial, INTRO_S)
        if lopsided(m1):                           # the mirror image may leave a hand out where this one did not
            trial, _ = open_even(trial)
            m1 = opening_hands(trial, INTRO_S)
        # ... or put most of the opening on one half of the screen
        again, k = open_balance(trial)
        if k:
            m2 = opening_hands(again, INTRO_S)
            if opening_bits(again, m2) >= b0 + OPEN_GAIN and not lopsided(m2):
                trial, m1 = again, m2
        if opening_bits(trial, m1) < b0 + OPEN_GAIN or (lopsided(m1) and not lopsided(m0)):
            continue
        t1 = max(_note_end(n) for n in head)
        near = [n for n in notes[b:] if n["sec"] <= t1 + 2.5]
        th = [n for n in trial if n["sec"] < notes[b]["sec"] - 1e-6]
        if bad(th[-40:] + near) > bad(head[-40:] + near):
            continue
        sim2 = player.simulate(trial)
        e = lambda sm: [9.0 if x["flag"] else x["effort"] for x in sm["moves"] if x["t"] <= t1 + 1.5]
        e0, e1 = e(sim), e(sim2)
        if max(e1 or [0.0]) > max(e0 or [0.0]) + 0.05 or sum(e1) / max(1, len(e1)) > 1.05 * sum(e0) / max(1, len(e0)) + 0.01:
            continue
        def cov(nn, sm):
            pins = blind.pinned(nn, sm)
            return sum(1 for k in range(min(len(nn), b + 6)) if not nn[k].get("nohead") and blind.cover_of(nn[k], pins, skip=k))
        if cov(trial, sim2) > cov(notes, sim):
            continue
        return trial, 1
    return notes, 0


def run(notes, S3, spb, level, final=False, pulse=None):
    notes = sorted(notes, key=lambda n: (n["t"], str(n["p"])))
    for n in notes:
        n["sec"] = float(n["t"]) * spb
    stats = {}
    notes, stats["pruned"] = prune(notes, S3)
    notes, stats["rule_fixes"] = legalize(notes, S3)
    notes, stats["rest_cuts"] = rests(notes, S3, spb, level)
    if final:
        notes, stats["touch_gaps"] = touch_edges(notes, S3)
        notes, stats["slide_rests"] = settle(notes, S3, level)
        notes, stats["placement_fixes"] = orthodox(notes, level)
        notes, stats["pair_fixes"] = unpair(notes)
    notes, stats["hand_fixes"] = humanize(notes, level)
    notes, k = legalize(notes, S3)
    stats["rule_fixes"] += k
    if final:
        # moving notes for reach or rules can put one somewhere unusual again: settle that last, without new rule problems
        notes, k = orthodox(notes, level)
        stats["placement_fixes"] += k
        notes, k = unpair(notes)
        stats["pair_fixes"] += k
        notes, stats["sections_mirrored"] = rehand(notes, level)
        notes, stats["blind_fixes"] = unblind(notes, level)
        notes, stats["cross_fixes"] = uncross(notes, level)
        # What a player reported after playing a chart (ease.py): too much chord-single-chord-single, one button
        # again and again, hands kept on the wrong half, slide chains too fast to follow.
        from . import ease
        notes, stats["chords_thinned"] = ease.dechord(notes, level)
        notes, stats["repeats_varied"] = ease.unjack(notes, level)
        notes, stats["tilt_moves"] = ease.untilt(notes, level)
        notes, stats["chains_slowed"] = ease.chain_ease(notes, level)
        notes, stats["hands_rested"] = ease.hand_rest(notes, level)
        # And after the second recording (flow.py): holds back to back, a second star during a slide, fast slides that
        # end between beats, runs of taps the music does not play, one hand playing everything for a while.
        from . import flow
        weight = pulse or (lambda t: float(support_of({"t": t}, S3)))
        notes, did = flow.run(notes, weight, level, settle=False)     # its last stage runs once, on the chart that is kept
        stats["flow"] = did
        if any(did.values()) or stats["chords_thinned"] or stats["repeats_varied"] or stats["tilt_moves"] or stats["chains_slowed"] or stats["hands_rested"]:
            notes, k = legalize(notes, S3)
            stats["rule_fixes"] += k
            notes, k = pin_guard(notes)
            stats["hand_fixes"] += k
        # The opening comes after those four: they move notes to the other half, which can tip an opening that was
        # already settled (test song 394 went from +3.2 to -2.5 bits when they ran last).
        notes, stats["opening_moves"] = open_balance(notes, level)
        notes, stats["opening_evened"] = open_even(notes)
        notes, stats["opening_mirrored"] = open_way(notes)
        notes, stats["opening_turned"] = open_turn(notes, level)
        notes, k = legalize(notes, S3)
        stats["rule_fixes"] += k
        notes, k = pin_guard(notes)
        stats["hand_fixes"] += k
        # The stages since the first pass move and remove notes, which can use up the time given around touch
        # notes and after slides: check both once more on the chart as it now stands.
        notes, k = touch_edges(notes, S3)
        stats["touch_gaps"] += k
        notes, k = settle(notes, S3, level)
        stats["slide_rests"] += k
        notes, k = legalize(notes, S3)
        stats["rule_fixes"] += k
        notes, k = pin_guard(notes)
        stats["hand_fixes"] += k
        notes, stats["slide_room"] = slide_room(notes, S3, level)
        # the opening's stages can hand a slide to the other hand: look at the rest after slides once more
        notes, k = ease.hand_rest(notes, level)
        stats["hands_rested"] += k
        # and the same for the hand the player may use instead where it is a close call
        notes, stats["either_hand"] = ease.either(notes, level)
        if stats["slide_room"] or k or stats["either_hand"]:
            notes, k = legalize(notes, S3)
            stats["rule_fixes"] += k
    return notes, stats

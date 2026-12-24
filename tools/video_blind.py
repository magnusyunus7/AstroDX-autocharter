"""Questions for reading a hand-cam video without knowing what the simulator expects.

  python tools/video_blind.py list                    well-liked DX charts with holds, touches and slides
  python tools/video_blind.py <cid> landmarks         chart times of the first notes, to find the video offset
  python tools/video_blind.py <cid> <offset>          the questions, with video times (offset = video time - chart time)
  python tools/video_blind.py <cid> <offset> answers  the same with the simulator's hands (not for the reader)
  python tools/video_blind.py score <cid> "L R ?|R L|..."   compare a reader's answers with the simulator
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autochart import corpus, player
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
NAMES = {"ta": "tap", "ho": "hold", "sl": "slide star", "to": "touch", "th": "touch hold", "br": "break tap"}


def desc(n):
    k = n["k"]
    if k in ("touch", "thold"):
        s = ("touch hold" if k == "thold" else "touch") + " on sensor %s" % n["p"]
    elif k == "slide":
        s = "slide star on button %s (path %s)" % (n["p"], "".join("%s%s" % (a, b) for a, b in n["slides"][0]["segs"]))
    elif k == "hold":
        s = "hold on button %s" % n["p"]
    else:
        s = "tap on button %s" % n["p"]
    return s


SIM_BEAM = None      # set by tools/hand_fit.py to try other simulator settings


# The questions a reader was given must come out the same for ever, whatever the simulator's settings
# become: they are always chosen with the simulator as it was when the first reads were made.
FROZEN = {"ZONE_W": 0.5, "PAIR_W": 0.0, "STAR_KEEP": 0.0, "STAR_AWAY": 0.0, "STAR_SLACK": 0.0, "REST_AFTER": 0.0,
          "HOLD_FREE": 0.2, "TRACE_EARLY": 0.0, "HOLD_LOOK": 0.0, "STAR_LIN": 0.0, "DEDUP": False}


class frozen:
    def __enter__(self):
        self.was = {k: getattr(player, k) for k in FROZEN}
        for k, v in FROZEN.items():
            setattr(player, k, v)

    def __exit__(self, *a):
        for k, v in self.was.items():
            setattr(player, k, v)


def rows_of(notes):
    # the questions were chosen with the planning simulator (width 20); keep choosing them that way so a
    # reader's answers stay aligned whatever the simulator's default becomes
    with frozen():
        sim = player.simulate(notes, beam=SIM_BEAM or 20)
    tk = {}
    for x in sim["tasks"]:
        tk.setdefault((x["i"], x["kind"]), x)
    rows = []
    for m in sim["moves"]:
        x = tk.get((m["i"], m["kind"])) or tk.get((m["i"], "tap"))
        rows.append({"t": m["t"], "end": x["end_t"], "hand": "LR"[m["hand"]] if not m["flag"] else "?", "i": m["i"],
                     "kind": m["kind"], "n": notes[m["i"]]})
    rows.sort(key=lambda r: r["t"])
    return rows


def arm_exit(button, h, shoulder=None):
    """Where the model's forearm (hand on a button, straight to the shoulder point) leaves the screen:
    'X' if it does not cross the screen, else a position on the rim in button units as '3', '4-5', ..."""
    v = arm_exit_value(button, h, shoulder)
    if v is None:
        return "X"
    k = round(v * 2) / 2.0
    k = k if k >= 1 else k + 8
    if k == int(k):
        return str(int(k))
    lo = int(k)
    return "%d-%d" % (lo, lo % 8 + 1)


def arm_exit_value(button, h, shoulder=None):
    from autochart import blind
    sx, sy = shoulder or blind.SHOULDER[h]
    x, y = player.pos_of(button)
    dx, dy = sx - x, sy - y
    dot = x * dx + y * dy
    if dot >= -1e-9:
        return None                                    # the arm leaves the rim at once: not over the screen
    t = -2.0 * dot / (dx * dx + dy * dy)
    ex, ey = x + t * dx, y + t * dy
    if math.hypot(ex - x, ey - y) < 0.35:
        return None                                    # barely clips the edge
    return (math.atan2(ex, ey) % (2 * math.pi)) / (math.pi / 4) + 0.5


def arm_read_value(a):
    """A reader's answer ('3', '4-5', '8-1', 'X') in button units, None for X, 'bad' if unreadable."""
    a = a.strip().upper()
    if a == "X":
        return None
    try:
        if "-" in a:
            p, q = [int(z) for z in a.split("-")]
            return p + 0.5
        return float(int(a))
    except Exception:
        return "bad"


def item(r, off, what=None):
    w = what or (("trace of the slide from button %s" % r["n"]["p"]) if r["kind"] == "slide" else desc(r["n"]))
    return {"text": "%s at %.2f" % (w, r["t"] + off), "hand": r["hand"], "key": (r["i"], r["kind"])}


def questions(notes, off, raw=False):
    rows = rows_of(notes)
    Q = {"hold": [], "touch": [], "slide": [], "cover": [], "idle": [], "chold": []}
    for a, r in enumerate(rows):
        k = r["n"]["k"]
        if r["kind"] == "hold" and k == "thold" and r["end"] - r["t"] >= 0.25 and abs(player.pos_of(r["n"]["p"])[0]) < 0.05:
            before = [x for x in rows[:a] if r["t"] - 0.6 <= x["t"] < r["t"] - 0.02][-1:]
            inside = [x for x in rows if r["t"] + 0.02 < x["t"] <= r["end"] + 0.6 and x["i"] != r["i"]][:4]
            if inside:
                Q["chold"].append({"t": r["t"], "kind": "chold", "text": "A touch hold in the middle of the screen (sensor %s) is pressed from %.2f to about %.2f. Other notes arrive just before, during and right after it." % (
                    r["n"]["p"], r["t"] + off, r["end"] + 0.2 + off),
                    "items": [item(x, off) for x in before] + [item(r, off, "the touch hold on sensor %s (which hand keeps it pressed)" % r["n"]["p"])] + [item(x, off) for x in inside]})
        if r["kind"] == "hold" and k == "hold" and r["end"] - r["t"] >= 0.45:
            inside = [x for x in rows if r["t"] + 0.02 < x["t"] < r["end"] - 0.05 and x["i"] != r["i"]][:4]
            if inside:
                Q["hold"].append({"t": r["t"], "kind": "hold", "text": "A hold on button %s is pressed from %.2f to %.2f. Other notes arrive while it is held." % (
                    r["n"]["p"], r["t"] + off, r["end"] + off),
                    "items": [item(r, off, "the hold on button %s" % r["n"]["p"])] + [item(x, off) for x in inside]})
        if k == "touch" and r["kind"] != "slide":
            prev = [x for x in rows[:a] if r["t"] - 0.45 <= x["t"] < r["t"] - 0.02][-1:]
            nxt = [x for x in rows[a + 1:] if r["t"] + 0.02 < x["t"] <= r["t"] + 0.45][:1]
            ring = [x for x in prev + nxt if x["n"]["k"] not in ("touch", "thold")]
            if ring:
                Q["touch"].append({"t": r["t"], "kind": "touch", "text": "A touch note next to ring notes.",
                                   "items": [item(x, off) for x in prev] + [item(r, off)] + [item(x, off) for x in nxt]})
        if r["kind"] == "slide":
            after = [x for x in rows if r["end"] - 0.02 <= x["t"] <= r["end"] + 1.2 and x["i"] != r["i"]][:3]
            if after:
                Q["slide"].append({"t": r["t"], "kind": "slide", "text": "A slide from button %s (path %s) is traced from about %.2f to %.2f. Then come more notes." % (
                    r["n"]["p"], "".join("%s%s" % (x, y) for x, y in r["n"]["slides"][0]["segs"]), r["t"] + off, r["end"] + off),
                    "items": [item(r, off)] + [item(x, off) for x in after]})
    # blind spots: is the place where a note is about to arrive hidden under an arm?  (some are expected to be, some not)
    from autochart import blind
    with frozen():
        sim = player.simulate(notes, beam=20)
    pins = blind.pinned(notes, sim)
    cov = blind.arm_cover(notes, pins=pins)
    ex = sorted(blind.exposed(notes, pins))
    yes = [i for i in ex if i in cov]
    no = [i for i in ex if i not in cov]
    pick = lambda v, k: [v[int(round(j * (len(v) - 1) / max(1, k - 1)))] for j in range(min(k, len(v)))] if v else []
    for i in sorted(set(pick(yes, 4) + pick(no, 4))):
        n = notes[i]
        where = ("the lane leading out to button %s (the outer half of the line from the centre to that button)" % n["p"]) if isinstance(n["p"], int) else ("sensor %s" % n["p"])
        Q["cover"].append({"t": n["sec"], "kind": "cover", "text": "A %s is hit at %.2f. Look at the frame at %.2f, just before. Is %s hidden under a hand or forearm, as the camera sees it? Answer H (hidden), V (in plain view) or ?." % (
            desc(n), n["sec"] + off, n["sec"] - 0.2 + off, where), "items": [{"text": "hidden or visible at %.2f" % (n["sec"] - 0.2 + off), "hand": "H" if i in cov else "V"}]})
    # idle hands: where does a hand wait when it has nothing to do?
    last = {}
    for a, r in enumerate(rows):
        h = r["hand"]
        if h in "LR":
            nxt = [x for x in rows[a + 1:] if x["hand"] == h][:1]
            if nxt and nxt[0]["t"] - r["end"] >= 1.2 and abs(player.pos_of(r["n"]["p"])[0] - (-0.9 if h == "L" else 0.9)) > 0.7:
                t = r["end"] + 0.8
                Q["idle"].append({"t": t, "kind": "idle", "text": "At %.2f one hand has had nothing to do for a moment. Describe where EACH hand is in that frame: nearest button number 1-8, or C for the middle of the screen, or OFF if it is held away from the screen. Answer as two items: left hand, then right hand." % (t + off),
                                  "items": [{"text": "left hand position at %.2f" % (t + off), "hand": "-"}, {"text": "right hand position at %.2f" % (t + off), "hand": "-"}],
                                  "sim": {"hand": h, "last": str(r["n"]["p"])}})
    out = [{"t": rows[0]["t"], "kind": "opening", "text": "The first notes of the chart.", "items": [item(x, off) for x in rows[:8]]}]
    # Question sets.  v1: holds, touches, slides only.  v2 adds cover and idle questions.  v3 asks more about
    # touches and slides and measures where the forearm of a holding hand lies.  A read is scored with the set
    # it was made with (VB_V1=1 or VB_SET=v1|v2|v3).
    qset = "v1" if os.environ.get("VB_V1") else os.environ.get("VB_SET", "v2")
    caps = {"v1": (("hold", 9), ("touch", 5), ("slide", 6)),
            "v2": (("hold", 8), ("touch", 4), ("slide", 5), ("cover", 8), ("idle", 3)),
            "v3": (("hold", 3), ("touch", 7), ("slide", 7), ("cover", 5)),
            # v4: holds in the middle of the screen (which hand takes one, and which plays the notes during it)
            "v4": (("chold", 12), ("hold", 4), ("touch", 5), ("slide", 4)),
            # v5: mostly single touches between ring notes, the least certain kind
            "v5": (("hold", 4), ("touch", 14), ("slide", 5))}[qset]
    if qset == "v3":
        # where does the forearm of a holding hand lie?  one hold per button first, top buttons before bottom ones
        cand = {}
        for r in rows:
            if r["kind"] == "hold" and r["n"]["k"] == "hold" and r["end"] - r["t"] >= 0.6 and r["hand"] in "LR":
                cand.setdefault(r["n"]["p"], []).append(r)
        picked = []
        for rnd in range(3):
            for b in (1, 8, 2, 7, 3, 6, 4, 5):
                v = cand.get(b, [])
                if len(v) > rnd and len(picked) < 7:
                    picked.append(v[int(round(rnd * (len(v) - 1) / 2.0))] if len(v) > 2 else v[rnd])
        for r in {id(x): x for x in picked}.values():
            tm = (r["t"] + r["end"]) / 2.0
            b = r["n"]["p"]
            out.append({"t": tm, "kind": "arm", "arm": {"button": b},
                        "text": "A hold on button %s is pressed from %.2f to %.2f. Look at the frame at %.2f, in the middle of it. Item 1: which hand is on that button, L or R. Item 2: follow that hand's forearm back toward the player; where does it cross the OUTER EDGE of the round screen? Answer with the nearest button number 1-8, or two neighbouring numbers joined by a dash if it is between them (4-5 is the very bottom, 8-1 the very top), or X if the forearm does not lie over the screen at all (the hand comes onto the button from outside the ring)." % (
                            b, r["t"] + off, r["end"] + off, tm + off),
                        "items": [{"text": "hand on button %s at %.2f" % (b, tm + off), "hand": r["hand"], "key": (r["i"], r["kind"])},
                                  {"text": "where its forearm crosses the edge at %.2f" % (tm + off), "hand": arm_exit(b, "LR".index(r["hand"]))}]})
    for kind, cap in caps:
        qs, keep, last = Q[kind], [], -9
        for q in qs:
            if q["t"] - last >= (2.5 if kind in ("hold", "touch", "slide") else 1.5 if kind == "chold" else 0.5):
                keep.append(q); last = q["t"]
        if len(keep) > cap:
            keep = [keep[int(round(j * (len(keep) - 1) / (cap - 1)))] for j in range(cap)]
        out += keep
    out.sort(key=lambda q: q["t"])
    if raw:
        for q in out:
            q["keys"] = [it.get("key", (-1, "")) for it in q["items"]]
    return out


def chart(cid):
    return [x for x in corpus.load() if x["cid"] == cid][0]


def main():
    a = sys.argv[1:]
    if a[0] == "list":
        lab = json.load(open(os.path.join(corpus.DATA, "labels.json"), encoding="utf-8"))
        for c in corpus.load():
            n = c["counts"]
            if (int(c["version"][:2]) >= 14 and lab.get(str(c["cid"]), {}).get("label") == "good" and c["level"] in ("13", "13+", "14")
                    and n["hold"] >= 30 and n["touch"] >= 12 and n["slide"] >= 30):
                print("%5d  %-4s %-40s %s  holds %d touches %d slides %d" % (c["cid"], c["level"], c["title"][:40], c["version"], n["hold"], n["touch"], n["slide"]))
        return
    if a[0] == "score":
        c = chart(int(a[1])); qs = questions(c["notes"], 0.0)
        ans = [x.split() for x in a[2].split("|")]
        tot = {}
        for q, an in zip(qs, ans):
            for it, h in zip(q["items"], an):
                if q["kind"] == "idle":
                    continue
                if (h in "LR" and it["hand"] in "LR") or (h in "HV" and it["hand"] in "HV"):
                    k = tot.setdefault(q["kind"], [0, 0]); k[1] += 1; k[0] += h == it["hand"]
                    if h != it["hand"]:
                        print("differs  Q%d %s: %s  reader %s, simulator %s" % (qs.index(q) + 1, q["kind"], it["text"], h, it["hand"]))
        for q, an in zip(qs, ans):
            if q["kind"] == "idle":
                print("idle     Q%d: reader left=%s right=%s; simulator leaves the %s hand where it last played (%s)" % (qs.index(q) + 1, an[0], an[1], {"L": "left", "R": "right"}[q["sim"]["hand"]], q["sim"]["last"]))
        for k, (x, y) in tot.items():
            print("%-8s %d of %d" % (k, x, y))
        print("hands    %d of %d" % (sum(x for k, (x, _) in tot.items() if k != "cover"), sum(y for k, (_, y) in tot.items() if k != "cover")))
        return
    c = chart(int(a[0]))
    if a[1] == "landmarks":
        rows = rows_of(c["notes"])
        print("%s [%s]  BPM %s" % (c["title"], c["level"], c["wholebpm"]))
        print("chart times in seconds (the moment each note is hit):")
        for r in rows[:10]:
            print("  %7.2f  %s" % (r["t"], desc(r["n"])))
        for lab, f in (("first hold", lambda r: r["n"]["k"] == "hold"), ("first slide star", lambda r: r["n"]["k"] == "slide" and r["kind"] != "slide"),
                       ("first touch", lambda r: r["n"]["k"] == "touch")):
            x = [r for r in rows if f(r)][:1]
            if x:
                print("  %7.2f  %s (%s)" % (x[0]["t"], desc(x[0]["n"]), lab))
        mid = [r for r in rows if r["n"]["k"] == "hold" and r["end"] - r["t"] > 1.0 and r["t"] > rows[-1]["t"] * 0.5][:1]
        if mid:
            print("  %7.2f  %s lasting %.2f s (a later landmark to confirm the offset)" % (mid[0]["t"], desc(mid[0]["n"]), mid[0]["end"] - mid[0]["t"]))
        return
    off = float(a[1]); show = len(a) > 2 and a[2] == "answers"
    qs = questions(c["notes"], off)
    print("%s [%s]: %d questions. Times are VIDEO seconds. For every numbered item say which hand does it: L, R, or ? if you cannot tell (cover and idle questions say what to answer instead)." % (c["title"], c["level"], len(qs)))
    for j, q in enumerate(qs):
        print("\nQ%d (%s). %s" % (j + 1, q["kind"], q["text"]))
        for m, it in enumerate(q["items"]):
            print("   %d. %s%s" % (m + 1, it["text"], ("   -> %s" % it["hand"]) if show else ""))


if __name__ == "__main__":
    main()

"""Apply what a player reported (ease.py) to a chart that already exists, and leave the rest note for note.

  python -m autochart.revise "out/My Song" [--level 13] [--keep 87.6-93.3,99.5-101.6] [--calm 0-61.5]

Reads <folder>/maidata.txt, thins chord-single-chord-single runs, varies one-button runs, moves notes back to
their hand's half where a stretch tilts, gives fast slide chains more time and the hand that traced a slide an
8th of rest, whichever hand a player uses on the close calls.  Then (flow.py) back-to-back holds, crowded and very fast
slides, runs of taps the music does not play and one-hand blocks.  --keep: seconds of the chart nothing in flow.py may
touch; --calm: seconds where it goes further (fewer taps, every slide on the beat).  Writes maidata.txt and the .adx again.  The chart as it was is kept next to the folder as "<folder>.previous.maidata.txt".
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def revise(notes, level, weight=None, keep=(), calm=(), hit=None):
    """(notes, what changed) for a parsed chart."""
    from . import beat, clear, compact, ease, flow, polish, rules
    notes = sorted(notes, key=lambda n: (n["sec"], str(n["p"])))
    did = {}
    notes, did["chords thinned"] = ease.dechord(notes, level)
    notes, did["one-button runs varied (notes moved)"] = ease.unjack(notes, level)
    notes, did["notes moved to their hand's half"] = ease.untilt(notes, level)
    notes, did["chain slides made slower"] = ease.chain_ease(notes, level)
    if weight is not None:
        notes, more = flow.run(notes, weight, level, keep, calm)
        did.update(more)
        notes, did["taps kept on their hand's side"] = flow.stay_home(notes, keep)
    notes, did["slides given an 8th of rest after"] = ease.hand_rest(notes, level)
    notes, did["notes eased for the other hand"] = ease.either(notes, level)
    notes, more = clear.settle(notes, level, keep)
    for k, v in more.items():
        did["readability: " + k] = v
    if compact.ON:
        notes, did["taps too early on a star moved"] = compact.recue(notes, keep)
        notes, more = compact.settle(notes, keep, compact.LOAD.get(level, 9.0), level)
        did.update(more)
        if compact.LOAD.get(level, 99.0) < 9.0:
            notes, did["slides that pull the hand straight back kept on their side"] = compact.stay_home(notes, keep)
        notes, did["slides on one line sent apart"] = compact.apart(notes, keep)
        notes, did["touches moved to the free hand's side"] = compact.touch_side(notes, keep)
        if hit is not None and beat.ON:
            was, bpm = notes, 60.0 / hit.__self__.spb
            notes, more, _ = beat.fix(notes, hit, bpm, keep)
            names = {"heavy": "doubles and slides moved off silent beats", "skipped": "hard hits given a note", "nothing": "16ths the song does not play"}
            did.update({names[a]: b for a, b in more.items()})
            notes, did["notes put back on the song's hits"] = beat.refill(notes, was, hit, bpm, keep)
            notes, _ = compact.recue(notes, keep)
            notes, did["sudden single 16ths taken out"] = compact.level_pace(notes, hit, keep)
        notes, did["stars right after a pair of long slides made taps"] = compact.eyes_free(notes, keep)
        notes, did["16th runs that now start with the right hand"] = compact.right_first(notes, keep)
        notes, did["late taps settled on the more usual button"] = flow.natural(notes, keep, level, last=True)
    notes, did["rule fixes"] = polish.legalize(notes)
    did["rule problems left"] = sum(1 for x in rules.check(notes) if x["sev"] >= 1)
    return notes, did


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or not os.path.isfile(os.path.join(args[0], "maidata.txt")):
        sys.exit("usage: python -m autochart.revise FOLDER_WITH_MAIDATA [--level 13]")
    folder = args[0].rstrip("/\\")
    from . import export, simai
    path = os.path.join(folder, "maidata.txt")
    text = open(path, encoding="utf-8").read()
    md = simai.parse_maidata(text)
    k = next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    level = arg("--level", md.get("lv_%d" % k, "13+"))
    spans = lambda v: [tuple(float(x) for x in w.split("-")) for w in v.split(",") if w]
    notes, pinfo = simai.parse_chart(md["inote_%d" % k])
    n0 = len(notes)
    from . import flow
    song = next((os.path.join(folder, f) for f in ("track.mp3", "track.ogg", "track.wav") if os.path.isfile(os.path.join(folder, f))), None)
    weight = hit = None
    if song:
        bpm = float(md.get("wholebpm") or notes[0]["bpm"])
        from . import tempo
        src, first, bpm2, tmp = tempo.source(song, float(md.get("first") or 0.0), bpm, pinfo, max(float(n["t"]) for n in notes) + 8)
        w = flow.pulse(src, first, bpm2, max(float(n["t"]) for n in notes) + 4)
        from . import beat
        hit = beat.Song(src, first, bpm2).hit
        if tmp:
            os.remove(src)
        weight = lambda t: float(w[min(len(w) - 1, int(round(t * 2)))])
    if "--switches-only" in sys.argv:
        from . import rules
        notes, k2 = flow.stay_home(notes, spans(arg("--keep")))
        did = {"taps kept on their hand's side": k2, "rule problems left": sum(1 for x in rules.check(notes) if x["sev"] >= 1)}
    else:
        notes, did = revise(notes, level, weight, spans(arg("--keep")), spans(arg("--calm")), hit)
    from . import tempo
    body = tempo.body(notes, pinfo, float(md.get("wholebpm") or notes[0]["bpm"]))
    head = text[:text.index("&inote_%d=" % k)]
    tail = text[text.index("&inote_%d=" % k):]
    rest = tail[tail.index("\n&", 1):] if "\n&" in tail[1:] else "\n"
    with open(folder + ".previous.maidata.txt", "w", encoding="utf-8") as f:
        f.write(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "&inote_%d=%s" % (k, body) + (rest if rest.strip() else "\n"))
    adx = export.pack(folder)
    print("%s  [%s]  %d notes, was %d" % (md.get("title", folder), level, len(notes), n0))
    for name, v in did.items():
        print("  %-40s %d" % (name, v))
    print("  wrote", adx)


if __name__ == "__main__":
    main()

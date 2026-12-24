"""Build a chart out of exact copies of real passages.

  python tools/stitch.py LAYOUT.txt OUT.txt

LAYOUT lines (# starts a comment):
  bpm 186
  6|809:65+1|32          bar 6 of our chart <- chart 809 from its bar 65, beat 1 (counted from 0), 32 beats, note for note
  34|919:37+2|16|m       the same passage mirrored left to right
  34|919:37+2|16|m,-14   leave out what starts 14 beats in or later
  drop|30+3.25,31+0.75   leave out the single notes there (our bar + beat): taps where this song plays nothing
  0|text|{1}2-6v4[8:7]/6h[8:7],|     own simai for the bars from there (bpm of the layout)
A copy keeps every button, slide shape, wait and length in beats; only the tempo is ours.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractions import Fraction as Fr
from autochart import corpus, simai

FLIP = {"CW": "CCW", "CCW": "CW", "p": "q", "q": "p", "pp": "qq", "qq": "pp", "s": "z", "z": "s"}


def flip_pos(p):
    if isinstance(p, int):
        return 9 - p
    if p[0] in "AB":
        return p[0] + str(9 - int(p[1]))
    if p[0] in "DE":
        return p[0] + str((9 - int(p[1])) % 8 + 1)
    return p


def flip(x):
    y = dict(x, p=flip_pos(x["p"]))
    if x.get("slides"):
        y["slides"] = [dict(z, segs=[(FLIP.get(s, s) if not s.startswith("V") else "V%d" % (9 - int(s[1])), 9 - e) for s, e in z["segs"]]) for z in x["slides"]]
    return y


def build(path):
    bpm, rows, out = 120.0, [], []
    for l in open(path, encoding="utf-8"):
        l = l.split("#", 1)[0].strip() if not l.strip().startswith("#") else ""
        if l.startswith("bpm"):
            bpm = float(l.split()[1])
        elif l:
            rows.append(l.split("|"))
    C = {c["cid"]: c for c in corpus.load()}
    gone = {Fr(q.split("+")[0]) * 4 + Fr(q.split("+")[1]) for r in rows if r[0] == "drop" for q in r[1].split(",")}
    for r in rows:
        if r[0] == "drop":
            continue
        at = Fr(r[0]) * 4
        if r[1] == "text":
            n, _ = simai.parse_chart("(%g)" % bpm + r[2] + "\nE", strict=True)
            out += [dict(x, t=Fr(x["t"]).limit_denominator(96) + at, src="own") for x in n]
            continue
        cid, w = r[1].split(":"); b, k = w.split("+"); a = Fr(b) * 4 + Fr(k); L = Fr(r[2]); o = r[3].split(",") if len(r) > 3 and r[3] else []
        if [q for q in o if q.startswith("-")]:
            L = min(L, Fr([q for q in o if q.startswith("-")][0][1:]))
        for x in C[int(cid)]["notes"]:
            t = Fr(x["t"]).limit_denominator(96)
            if a <= t < a + L:
                y = flip(x) if "m" in o else dict(x)
                if y.get("slides"):      # a few raw files write one beat as [97:24]
                    y["slides"] = [dict(z, dur=round(z["dur"] * 8) / 8 if abs(z["dur"] - round(z["dur"] * 8) / 8) < .02 else z["dur"]) for z in y["slides"]]
                out.append(dict(y, t=t - a + at, bpm=bpm, src="%s:%s" % (cid, t)))
    hit = [x for x in out if x["t"] in gone]
    if any(x.get("slides") for x in hit) or len({x["t"] for x in hit}) < len(gone):
        print("drop: a slide, or nothing there:", sorted(gone - {x["t"] for x in hit if not x.get("slides")}))
    out = [x for x in out if x["t"] not in gone]
    for x in out:
        x["sec"] = float(x["t"]) * 60 / bpm
    return sorted(out, key=lambda x: (x["t"], str(x["p"]))), bpm


if __name__ == "__main__":
    n, bpm = build(sys.argv[1])
    open(sys.argv[2], "w", encoding="utf-8").write(simai.write_chart(n, bpm))
    print(len(n), "lines of notes;", simai.count_notes(n))

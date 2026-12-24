"""Everything the checks can say about a finished chart, as one report.

    python -m autochart.playability "path/to/maidata.txt" --level 14 --audio "path/to/track.mp3"

It works on any chart in simai form, whichever program made it, and needs only the small files in
autochart/models/.  Official charts are outside a few ranges themselves, so read it as a list of places
to look at, not as a verdict.
"""
import argparse
import json

import numpy as np

from . import check, difficulty, energy, feel, simai, spins

CHECKED = ("13", "13+", "14", "14+", "15")               # levels with their own reference charts
CONSTANT = {"13": 13.3, "13+": 13.8, "14": 14.3, "14+": 14.8, "15": 15.0}
LONG_WITHOUT_REST = 25.0                                  # seconds


def report(notes, level, audio=None, first=0.0):
    """Times in the report are audio seconds.  A part that could not run is named in "skipped", never left out quietly."""
    ref = level if level in CHECKED else "13"
    out = {"level": level, "compared_with": ref, "notes": len(notes), "first": first, "skipped": []}
    if not notes:
        return {**out, "skipped": [{"part": "everything", "why": "the chart has no notes"}]}

    def part(name, make):
        try:
            out[name] = make()
        except Exception as e:                            # e.g. a model saved by another scikit-learn version
            out[name] = None
            out["skipped"].append({"part": name, "why": "%s: %s" % (type(e).__name__, e)})

    part("estimate", lambda: round(difficulty.estimate(notes), 2))
    part("plays_like", lambda: round(feel.plays_like(notes), 2))
    part("tiring", lambda: tiring(notes, CONSTANT[ref]))
    part("no_rest", lambda: [{"t": round(first + a, 1), "seconds": round(b - a)} for a, b in feel.rest_map(notes)
                             if b - a >= LONG_WITHOUT_REST])
    part("checks", lambda: check.report(notes, ref))
    part("spins", lambda: spin_part(notes, first))
    out["sound"] = None
    if audio is not None:
        part("sound", lambda: sound_part(notes, audio, first))
    for missing in (out["checks"] or {}).get("missing", []):
        out["skipped"].append({"part": "checks: " + missing["part"], "why": missing["why"]})
    return out


def tiring(notes, constant):
    """Measures of effort above (or rest below) what four in five popular charts of this level and tempo have."""
    f = feel.features(notes)
    if len(feel.peers(constant, f["bpm"])) < 8:
        raise ValueError("too few popular %.1f charts to compare with" % constant)
    b = feel.budget(constant, f["bpm"])
    rows = []
    for key, (label, side) in feel.BUDGET.items():
        lo, mid, hi = b[key]
        if (side > 0 and f[key] > hi) or (side < 0 and f[key] < lo):
            rows.append({"key": key, "label": label, "value": round(float(f[key]), 2), "typical": round(float(mid), 2),
                         "limit": round(float(hi if side > 0 else lo), 2)})
    return rows


def spin_part(notes, first):
    every = spins.spins(notes)
    over = [s for s in every if s["end"] or s["next"]]
    return {"count": len(every), "transfer": len(over), "official_share": spins.OFFICIAL,
            "places": [round(first + s["t"], 2) for s in over]}


def sound_part(notes, audio, first):
    c = energy.compare(notes, audio, first)
    if c is None:
        return None
    return {"follows": round(c["r"], 2), "official_follows": energy.FOLLOWS, "ratio": round(c["ratio"], 2), "official_ratio": energy.RATIO,
            "against": [{"t": round(first + b * c["bar"], 2), "rises": up, "before": round(x, 2), "after": round(y, 2)}
                        for b, up, x, y in energy.steps(c)]}


def read(text, slot=None):
    """(notes, &first, slot) of a maidata text; without a slot, the first of Master, Re:Master, Expert that is there."""
    md = simai.parse_maidata(text)
    k = slot or next(i for i in (5, 6, 4, 3, 2) if md.get("inote_%d" % i))
    notes, _ = simai.parse_chart(md["inote_%d" % k])
    return notes, float(md.get("first", 0) or 0), k


def lines(r):
    clock = lambda t: "%d:%04.1f" % (t // 60, t % 60)
    num = lambda v: "?" if v is None else "%.2f" % v
    yield "%d notes, asked for %s. Estimated level %s, players' scores suggest %s." % (r["notes"], r["level"], num(r.get("estimate")), num(r.get("plays_like")))
    for x in r.get("tiring") or []:
        yield "Tiring: %s %.2f (popular charts of the level: about %.2f)" % (x["label"], x["value"], x["typical"])
    for x in r.get("no_rest") or []:
        yield "No light moment for %d s from %s" % (x["seconds"], clock(x["t"]))
    if r.get("sound"):
        s = r["sound"]
        yield "Load follows the sound %.2f (official %.2f to %.2f); loudest quarter %.2f times the quietest (official %.2f to %.2f)" % (
            s["follows"], *s["official_follows"], s["ratio"], *s["official_ratio"])
        for x in s["against"]:
            yield "  %s: %s, %.2f -> %.2f" % (clock(x["t"]), "the sound rises and the chart drops" if x["rises"] else "the sound calms and the chart grows", x["before"], x["after"])
    if r.get("spins"):
        yield "Spins: %d, of which %d hand over to the other hand" % (r["spins"]["count"], r["spins"]["transfer"])
    c = r.get("checks")
    if c:
        yield "%d of %d measures outside the official range%s, %d serious rule problems" % (
            c["outside"], len(c["rows"]), " (official charts: about %d)" % round(c["outside_ref"]["median"]) if c["outside_ref"] else "", c["serious"])
        for x in c["rows"]:
            if not x["inside"]:
                yield "  %s: %s (typical %s, official %s)" % (x["label"], x["value"], x["typical"], x["range"])
        for x in c["rules"]:
            yield "  %d x %s%s" % (x["count"], x["text"], "" if x["serious"] else " (minor)")
    for x in r["skipped"]:
        yield "Not checked: %s (%s)" % (x["part"], x["why"])


def main():
    ap = argparse.ArgumentParser(description="Check a finished chart against official ones")
    ap.add_argument("maidata")
    ap.add_argument("--level", default="13+", choices=CHECKED)
    ap.add_argument("--audio", help="the song, to compare how heavy the chart is with how heavy the music sounds")
    ap.add_argument("--slot", type=int, choices=(2, 3, 4, 5, 6))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    __import__("sys").stdout.reconfigure(encoding="utf-8")
    notes, first, _ = read(open(a.maidata, encoding="utf-8-sig").read(), a.slot)
    r = report(notes, a.level, a.audio, first)
    print(json.dumps(r, ensure_ascii=False, indent=1, default=plain) if a.json else "\n".join(lines(r)))


def plain(o):
    """numpy values for json"""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


if __name__ == "__main__":
    main()

"""Command line:  python -m autochart SONG.mp3 --level 13+

Writes out/<title>.adx (open it with AstroDX) and out/<title>/maidata.txt.
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))


def main():
    ap = argparse.ArgumentParser(prog="autochart", description="Chart any song for AstroDX / maimai (level 13-15).")
    ap.add_argument("audio", help="song file (mp3, ogg, wav, flac, m4a...)")
    ap.add_argument("--level", default="13+", choices=["13", "13+", "14", "14+", "15"])
    ap.add_argument("--title")
    ap.add_argument("--artist", default="")
    ap.add_argument("--bpm", type=float, help="override detected BPM")
    ap.add_argument("--offset", type=float, help="override: audio time (s) of the first bar line")
    ap.add_argument("--density", type=float, help="nudge on top of the automatic tuning: 0.45 = as tuned, higher = more notes")
    ap.add_argument("--no-tune", action="store_true", help="do not adjust density to hit the level; chart what the song suggests")
    ap.add_argument("--seed", type=int, default=0, help="different seed = different pattern choices")
    ap.add_argument("--out", default="out")
    ap.add_argument("--cover", help="picture to use as the song jacket")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not os.path.isfile(a.audio):
        sys.exit("No such audio file: " + a.audio)
    from . import generate, export
    title = a.title or os.path.splitext(os.path.basename(a.audio))[0]
    g = generate.Generator()
    notes, info = g.generate(a.audio, level=a.level, density=a.density, seed=a.seed, bpm=a.bpm, offset=a.offset,
                             tune=not a.no_tune, progress=lambda s: print(" ..", s, flush=True))
    md = generate.to_maidata(notes, info, title=title, artist=a.artist)
    adx = export.make_adx(a.audio, md, title, a.out, cover=a.cover)
    c = info["counts"]
    shown = info.get("shown_level") or a.level
    print("\n%s  [%s]%s" % (title, shown, "" if shown == a.level else "   (asked for %s; the chart reads nearest to %s and the file is labelled so)" % (a.level, shown)))
    print("  BPM %g, first bar at %.3fs, %d notes  (tap %d, hold %d, slide %d, touch %d, break %d)" % (
        info["bpm"], info["offset"], info["notes"], c["tap"], c["hold"], c["slide"], c["touch"], c["break"]))
    if info.get("est_level"):
        print("  plays like about %.1f%s" % (info["est_level"], "  (as hard as the music allows)" if info.get("hit_density_ceiling") else ""))
    sm = info.get("slow_material")
    if sm:
        n13, n13p = sm["levels"].get("13", {}).get("slow", 0), sm["levels"].get("13+", {}).get("slow", 0)
        print("  this song has no 16th-note runs; of the %d official charts without any, %d are level 13 and %d are 13+, so it is charted like those: more slides and holds, fewer notes" % (
            n13 + n13p, n13, n13p))
    if info.get("hit_density_ceiling"):
        print("  the song does not have enough going on for a full %s without padding; it was charted as hard as the music allows" % a.level)
    from . import check
    r = check.report(notes, shown)
    row = {x["key"]: x for x in r["rows"]}
    print("  rule problems: %d   rests/min %s (official typical %s)   big hand jumps/min %s (typical %s)   hardest move %s (typical %s)" % (
        r["serious"], row["rests_per_min"]["value"], row["rests_per_min"]["typical"], row["big_jumps_per_min"]["value"],
        row["big_jumps_per_min"]["typical"], row["effort_max"]["value"], row["effort_max"]["typical"]))
    print("  borrowed mostly from: " + ", ".join("%s (%d)" % s for s in info["sources"][:5]))
    print("  wrote", adx)


if __name__ == "__main__":
    main()

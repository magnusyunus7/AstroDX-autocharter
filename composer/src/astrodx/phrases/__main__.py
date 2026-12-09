"""Build or search the phrase index used to reuse charted phrases from similar-sounding songs.

    python -m astrodx.phrases build "path/to/songs" --out data/phrase-index.npz
    python -m astrodx.phrases query data/phrase-index.npz "song.mp3" --bpm 175 --bar 64
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from astrodx.audio.timing import chart_timing

from .embed import bar_bounds, bar_vectors, default_snapshot, song_embeddings
from .index import PHRASE_BARS, PhraseIndex, _duration, build_index


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="index song folders holding maidata.txt and track audio")
    build.add_argument("roots", nargs="+", type=Path)
    build.add_argument("--out", type=Path, default=Path("data/phrase-index.npz"))
    query = commands.add_parser("query", help="list reference phrases that sound like part of a song")
    query.add_argument("index", type=Path)
    query.add_argument("audio", type=Path)
    timing = query.add_mutually_exclusive_group(required=True)
    timing.add_argument("--bpm", type=float)
    timing.add_argument("--maidata", type=Path)
    query.add_argument("--first", type=float, default=None)
    query.add_argument("--bar", type=int, action="append", help="first bar of a four-bar phrase (default: every fourth)")
    query.add_argument("--top", type=int, default=3)
    for command in (build, query):
        command.add_argument("--mert-model", type=Path, default=None)
        command.add_argument("--device", choices=("cuda", "cpu"))
        command.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    snapshot = args.mert_model or default_snapshot()
    if snapshot is None:
        parser.exit(1, "No MERT snapshot found under data/mert; pass --mert-model.\n")
    try:
        if args.command == "build":
            print(json.dumps(build_index(args.roots, args.out, snapshot, ffmpeg=args.ffmpeg, device=args.device)))
            return
        first, tempo = chart_timing(args.maidata, 5) if args.maidata else (0.0, [(Fraction(0), args.bpm)])
        first = args.first if args.first is not None else (first or 0.0)
        seconds, frames = song_embeddings(args.audio, snapshot, ffmpeg=args.ffmpeg, device=args.device)
        bars = bar_vectors(seconds, frames, bar_bounds(tempo, first, _duration(seconds)))
        index = PhraseIndex(args.index)
        starts = args.bar or range(0, len(bars) - PHRASE_BARS + 1, PHRASE_BARS)
        for start in starts:
            matches = index.query(bars[start:start + PHRASE_BARS].mean(0), top=args.top)
            shown = ", ".join(f"{entry['title']} bar {entry['start_bar']} lv {entry['level']} ({score:.2f})"
                              for score, entry in matches)
            print(f"bar {start:3}: {shown}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Phrase index failed: {error}\n")


if __name__ == "__main__":
    main()

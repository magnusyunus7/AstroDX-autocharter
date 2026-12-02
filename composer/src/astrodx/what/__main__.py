"""Choose phrase-aware patterns for a WHEN timing plan."""

import argparse
import json
import sqlite3
from pathlib import Path

from astrodx.patterns.retrieve import retrieve

from .select import Directive, select_patterns


def _directive(text):
    try:
        start, end, phrase = text.split(":")
        return Directive(float(start), float(end), phrase)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"use START_SECONDS:END_SECONDS:PHRASE ({error})") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("plan", type=Path, help="WHEN timing plan JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-song", action="append", default=[])
    parser.add_argument("--phrase", type=_directive, action="append", default=[],
                        help="START_SECONDS:END_SECONDS:break, pre-drop, or active")
    args = parser.parse_args()
    try:
        if args.out.resolve() in {args.library.resolve(), args.plan.resolve()}:
            raise ValueError("choose a separate output path")
        timing = json.loads(args.plan.read_text(encoding="utf-8"))
        candidates = retrieve(args.library, timing, args.exclude_song, top=16)
        result = select_patterns(candidates, args.phrase)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["metrics"], indent=2))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"WHAT failed: {error}\n")


if __name__ == "__main__":
    main()

"""Mine and retrieve musical motifs for AstroDX Phase 3."""

import argparse
import json
import sqlite3
from pathlib import Path

from astrodx.when.data import parse_level

from .library import mine
from .retrieve import retrieve


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("mine", help="build a local motif library from maidata files")
    build.add_argument("corpus", type=Path)
    build.add_argument("--library", type=Path, required=True)
    build.add_argument("--report", type=Path)
    build.add_argument("--min-level", default="13+")
    build.add_argument("--slots", nargs="+", type=int, choices=(1, 2, 3, 4, 5, 6), default=[4, 5, 6])

    query = commands.add_parser("retrieve", help="match motifs to an existing WHEN timing plan")
    query.add_argument("library", type=Path)
    query.add_argument("plan", type=Path)
    query.add_argument("--out", type=Path, required=True)
    query.add_argument("--exclude-song", action="append", default=[])
    query.add_argument("--top", type=int, choices=range(1, 11), default=3)
    query.add_argument("--festival", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "mine":
            if args.report and args.report.resolve() == args.library.resolve():
                raise ValueError("choose separate library and report paths")
            report = mine(args.corpus, args.library, parse_level(args.min_level), tuple(sorted(set(args.slots))))
            if args.report:
                _write(args.report, report)
            print(json.dumps(report["counts"], ensure_ascii=False))
        else:
            if args.out.resolve() in {args.plan.resolve(), args.library.resolve()}:
                raise ValueError("choose a separate output path")
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            result = retrieve(args.library, plan, args.exclude_song, args.top, festival=args.festival)
            _write(args.out, result)
            print(json.dumps(result["counts"], ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Patterns failed: {error}\n")


if __name__ == "__main__":
    main()

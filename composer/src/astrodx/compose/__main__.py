"""Generate an AstroDX draft directly from an MP3."""

import argparse
import json
import sys
import sqlite3
import tempfile
from fractions import Fraction
from functools import partial
from pathlib import Path

from astrodx.audio.timing import chart_timing
from astrodx.phrases.embed import default_snapshot
from astrodx.when.data import parse_level
from astrodx.where.__main__ import pack

from .pipeline import compose


def _usable_snapshot():
    """The default MERT snapshot, if it and the optional PyTorch extra are installed."""
    snapshot = default_snapshot()
    if snapshot is None:
        return None
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return None
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--level", required=True, help="e.g. 13+")
    timing = parser.add_mutually_exclusive_group(required=True)
    timing.add_argument("--bpm", type=float)
    timing.add_argument("--maidata", type=Path, help="get an existing tempo map and offset from this chart")
    parser.add_argument("--timing-slot", type=int, default=5)
    parser.add_argument("--first", type=float, help="seconds from audio start to beat zero")
    parser.add_argument("--title")
    parser.add_argument("--source-title", help="exclude an existing song from motif retrieval")
    parser.add_argument("--slot", type=int, choices=range(1, 7), default=5)
    parser.add_argument("--model", type=Path, default=Path("data/when-model.json"))
    parser.add_argument("--timing-method", choices=("auto", "trained", "audio_rules"), default="auto",
                        help="auto uses the browser's model checks and falls back to audio rules")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--slide-patterns", action="store_true", help="try continuous slides, umiyuri, and paired slides")
    parser.add_argument("--festival", action="store_true", help="allow occasional two-segment festival slides")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="optional reusable .npz feature cache")
    parser.add_argument("--trace", type=Path, help="optional JSON generation trace")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidates", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--density-window", nargs=3, type=float, action="append", default=[])
    parser.add_argument("--density-ramp", nargs=4, type=float, action="append", default=[])
    parser.add_argument("--sections", type=Path,
                        help="pace the chart by your sections: a labels file saved on the sections page")
    parser.add_argument("--mert-model", type=Path, help="local MERT snapshot (default: data/mert/MERT-v1-95M)")
    parser.add_argument("--mert-device", choices=("cuda", "cpu"))
    parser.add_argument("--phrase-index", type=Path,
                        help="reuse charted phrases from similar-sounding songs (default: data/phrase-index.npz if built)")
    parser.add_argument("--no-phrase-index", action="store_true", help="do not reuse indexed phrases")
    parser.add_argument("--no-repeats", action="store_true", help="do not copy patterns onto repeated sections")
    parser.add_argument("--reference-only", action="store_true",
                        help="build every note from phrases of authored charts (needs the phrase index)")
    parser.add_argument("--intensity-model", type=Path,
                        help="per-bar density model for --reference-only (default: data/intensity-model.npz if trained)")
    args = parser.parse_args()
    try:
        if args.library is None:
            name = "maisquared-festival.sqlite3" if args.festival else "maisquared-patterns.sqlite3"
            paths = (Path("data") / name, Path("composer/data") / name)
            args.library = next((path for path in paths if path.is_file()), None)
        protected = {path.resolve() for path in (args.audio, args.model, args.library, args.maidata) if path}
        destinations = [path.resolve() for path in (args.out, args.cache, args.trace) if path]
        if protected.intersection(destinations) or len(destinations) != len(set(destinations)):
            raise ValueError("choose distinct output files separate from all inputs")
        first, tempo = chart_timing(args.maidata, args.timing_slot) if args.maidata else (
            0.0, [(Fraction(0), args.bpm)]
        )
        first = args.first if args.first is not None else (first or 0.0)
        title = args.title or args.audio.stem
        mert_model = args.mert_model or _usable_snapshot()
        phrase_index = None
        if not args.no_phrase_index and mert_model is not None:
            defaults = (Path("data/phrase-index.npz"), Path("composer/data/phrase-index.npz"))
            phrase_index = args.phrase_index or next((path for path in defaults if path.is_file()), None)
        section_shares, phrase_grid, section_windows, section_ramps, breathers = False, None, (), (), None
        if args.sections:
            from .sections import level_notes_per_second, section_breathers, section_pacing, section_phrase_grid
            stored = json.loads(args.sections.read_text(encoding="utf-8"))
            section_windows, section_ramps = section_pacing(stored)
            breathers = partial(section_breathers, stored, parse_level(args.level))
            phrase_grid = section_phrase_grid(stored)
            section_shares = level_notes_per_second(parse_level(args.level))
        automatic = args.timing_method == "auto"
        model = args.model if args.timing_method == "trained" or (automatic and args.model.is_file()) else None
        with tempfile.TemporaryDirectory() as folder:
            draft = compose(args.audio, title=title, level=parse_level(args.level), slot=args.slot, tempo=tempo,
                            first=first, model=model, library=args.library, automatic_timing=automatic,
                            cache=args.cache or Path(folder) / "features.npz", ffmpeg=args.ffmpeg,
                            seed=args.seed, candidates=args.candidates, source_title=args.source_title,
                            density_windows=args.density_window, density_ramps=args.density_ramp,
                            festival=args.festival, slide_patterns=args.slide_patterns,
                            mert_model=mert_model, mert_device=args.mert_device, phrase_index=phrase_index,
                            repeat_sections=not args.no_repeats, reference_only=args.reference_only,
                            intensity_model=args.intensity_model or next(
                                (path for path in (Path("data/intensity-model.npz"),
                                                   Path("composer/data/intensity-model.npz")) if path.is_file()), None),
                            section_shares=section_shares, phrase_grid=phrase_grid,
                            section_windows=section_windows, section_ramps=section_ramps,
                            section_breathers=breathers,
                            log=lambda message: print(message, file=sys.stderr))
        pack(args.out, title, args.audio, draft.text)
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            args.trace.write_text(json.dumps(draft.trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"archive": str(args.out), **draft.report}, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Composition failed: {error}\n")


if __name__ == "__main__":
    main()

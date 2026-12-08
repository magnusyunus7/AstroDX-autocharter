"""Benchmark a timing model on held-out songs or plan from a Phase 1 cache."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from astrodx.audio.command import FEATURE_VERSION, build_features
from astrodx.dataset.audit import assign_splits

from .data import (GRID, TimingExample, candidate_grid, count_reference_bars, difficulty_grid,
                   label_candidates, parse_level, read_reference)
from .density import density_phrase, difficulty_settings, override_density
from .model import (choose_scored_timing, evaluate, fit, keep_reference_quiet, keep_unedited_timing,
                    probabilities, rank_slow_attacks)
from .rules import audio_rule_timing, guided_ranking

EXCLUDED = {"02.5. 舞萌中国", "25A. KALEIDXSCOPE Playlists", "legacy_maidata (DO NOT DOWNLOAD)"}


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _timing_scores(grid, model, level=None, guide=None):
    if model is None:
        scores, ranking = audio_rule_timing(grid, stream_level=level)
        if guide is not None:
            ranking = guided_ranking(grid, ranking, probabilities(grid, guide))
        return scores, ranking
    scores = probabilities(grid, model)
    priorities = scores if model.get("structure_only") else rank_slow_attacks(grid, scores)
    return scores, priorities


def _choose_timing(grid, scores, priorities, active_multiplier, *, model=None, feature_level=None):
    selected = choose_scored_timing(grid, scores, priorities, active_multiplier)
    return keep_reference_quiet(grid, selected, model, feature_level)


def plan_audio_timing(grid, model, level, feature_level, *, source, active_multiplier,
                      density_windows=(), density_ramps=(), guide=None):
    """Plan hit times; with audio rules, an optional trained guide helps rank straight positions."""
    calibrated = model is not None and "difficulty_step" in model
    original = difficulty_grid(grid, feature_level) if calibrated else grid
    if not (density_windows or density_ramps):
        return _plan(original, model, level, source=source, active_multiplier=active_multiplier,
                     feature_level=feature_level, guide=guide)

    manual = override_density(grid.seconds, np.full(len(grid.seconds), np.nan), density_windows, density_ramps)
    in_range = np.isfinite(manual)
    paced = replace(grid, density_scale=np.where(in_range, manual, grid.density_scale))
    if calibrated:
        paced = difficulty_grid(paced, feature_level)
    baseline = _choose_timing(original, *_timing_scores(original, model, level, guide), active_multiplier,
                              model=model, feature_level=feature_level)
    selected = _choose_timing(paced, *_timing_scores(paced, model, level, guide), active_multiplier,
                              model=model, feature_level=feature_level)
    kept = keep_unedited_timing(grid.seconds, baseline, selected, in_range)
    return _plan(paced, model, level, source=source, selected=kept, guide=guide)


def _plan(grid, model, level, *, source, ranking="learned", selected=None,
          active_multiplier=1.0, feature_level=None, guide=None) -> dict:
    scores, priorities = _timing_scores(grid, model, level, guide)
    bars, offsets = np.unique(grid.bars, return_index=True)
    if selected is None:
        selected = _choose_timing(grid, scores, priorities, active_multiplier,
                                  model=model, feature_level=feature_level)
    budgets = np.diff(np.searchsorted(selected, np.r_[offsets, len(grid.seconds)]))
    return {
        "schema_version": 1, "source": source, "level": level,
        "ranking": "audio_rules" if model is None else ranking, "ticks_per_beat": GRID,
        "bar_budgets": [{"bar": int(bar), "moments": int(count)} for bar, count in zip(bars, budgets)],
        "moments": [
            {"beat_tick": round(float(grid.beats[index]) * GRID),
             "beat": round(float(grid.beats[index]), 8), "seconds": round(float(grid.seconds[index]), 6),
             "bar": int(grid.bars[index]), "event_probability": round(float(scores[index]), 6),
             **({"phrase": density_phrase(grid.density_scale[index])} if grid.density_scale is not None else {})}
            for index in selected
        ],
    }


def _metadata(cache):
    metadata = json.loads(str(cache["metadata_json"].item()))
    if metadata["identity"]["feature_version"] != FEATURE_VERSION:
        raise ValueError("the feature cache uses an unsupported version")
    return metadata


def _examples(root: Path, cache_root: Path, slot: int | tuple[int, ...], ffmpeg: str):
    slots = (slot,) if isinstance(slot, int) else slot
    songs = []
    skipped = []
    unpaired = 0
    for path in sorted(root.rglob("maidata.txt")):
        folder = path.parent
        relative = folder.relative_to(root)
        if any(part in EXCLUDED or part.startswith("[") for part in relative.parts):
            continue
        audio = next((folder / name for name in ("track.mp3", "track.wav") if (folder / name).is_file()), None)
        if audio is None:
            unpaired += 1
            continue
        key = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:16]
        for slot in slots:
            try:
                title, level, first, tempo, truth = read_reference(path, slot)
                cache_file = cache_root / f"{key}-slot{slot}.npz"
                metadata, _ = build_features(audio, cache_file, tempo, first, ffmpeg=ffmpeg)
                with np.load(cache_file, allow_pickle=False) as cache:
                    grid = candidate_grid(cache, metadata, level)
                truth = truth[(truth >= 0) & (truth < metadata["duration_seconds"])]
                labels = label_candidates(grid, truth)
                if not labels.any():
                    raise ValueError("no reference moments on the candidate timeline")
                bars = count_reference_bars(truth, tempo, first, np.unique(grid.bars))
            except (OSError, ValueError, OverflowError, KeyError) as exc:
                skipped.append({"song": relative.as_posix(), "slot": slot, "error": str(exc)})
                continue
            songs.append({
                "title": title or folder.name, "audio_sha256": metadata["identity"]["audio_sha256"],
                "song_group": None, "key": cache_file.stem if len(slots) > 1 else key,
                "level": level, "grid": grid, "truth": truth,
                "labels": labels, "bar_counts": bars,
            })
    assign_splits(songs)
    examples = [
        TimingExample(song["title"], song["split_group"], song["level"], song["grid"], song["truth"],
                      song["labels"], song["bar_counts"])
        for song in songs
    ]
    return examples, [song["key"] for song in songs], skipped, unpaired


def _benchmark(args):
    if not args.corpus.is_dir():
        raise ValueError("corpus must be an existing directory")
    slots = tuple(sorted(set(args.slot or (5,))))
    examples, keys, skipped, unpaired = _examples(args.corpus, args.cache, slots, args.ffmpeg)
    if len({item.group for item in examples}) < 3:
        raise ValueError(f"need at least three distinct paired songs; found {len(examples)} usable pairs, "
                         f"{unpaired} chart-only folders, and {len(skipped)} failed pairs")
    report, predictions = evaluate(examples, args.folds)
    report.update({"unpaired": unpaired, "skipped_pairs": skipped, "slots": list(slots)})
    if len(slots) == 1:
        report["slot"] = slots[0]
    if args.plans:
        key_by_id = {id(item): key for item, key in zip(examples, keys)}
        for item, model, choices in predictions:
            key = key_by_id[id(item)]
            grid = item.grid
            if "difficulty_step" in model:
                feature_level, _ = difficulty_settings(item.level, model)
                grid = difficulty_grid(grid, feature_level)
            for ranking, selected in choices.items():
                _write_json(args.plans / f"{key}-{ranking}.json", _plan(
                    grid, model, item.level, source=item.song, ranking=ranking, selected=selected,
                ))
    if args.model:
        _write_json(args.model, fit(examples))
    _write_json(args.out, report)
    print(json.dumps({key: value for key, value in report.items() if key != "songs"}, indent=2))


def _predict(args):
    model = json.loads(args.model.read_text(encoding="utf-8"))
    level = parse_level(args.level)
    feature_level, multiplier = difficulty_settings(level, model)
    with np.load(args.features, allow_pickle=False) as cache:
        metadata = _metadata(cache)
        grid = candidate_grid(cache, metadata, feature_level)
    plan = plan_audio_timing(grid, model, level, feature_level, source=args.features.name,
                             active_multiplier=multiplier, density_windows=args.density_window or (),
                             density_ramps=args.density_ramp or ())
    _write_json(args.out, plan)
    lo, hi = model["training_level_range"]
    print(json.dumps({"moments": len(plan["moments"]), "level": level,
                      "level_in_training_range": lo <= level <= hi, "out": str(args.out)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    benchmark = actions.add_parser("benchmark", help="grouped held-out evaluation on paired songs")
    benchmark.add_argument("corpus", type=Path)
    benchmark.add_argument("--cache", required=True, type=Path)
    benchmark.add_argument("--out", required=True, type=Path, help="evaluation JSON")
    benchmark.add_argument("--slot", action="append", type=int, choices=range(1, 7),
                           help="difficulty slot to include; repeat for several slots (default: 5)")
    benchmark.add_argument("--folds", type=int, choices=range(2, 13), default=5)
    benchmark.add_argument("--ffmpeg", default="ffmpeg")
    benchmark.add_argument("--plans", type=Path, help="optional directory for held-out timing plans")
    benchmark.add_argument("--model", type=Path, help="optional final model fitted on all input songs")
    benchmark.set_defaults(run=_benchmark)

    plan = actions.add_parser("plan", help="predict note-worthy moments from cached audio features")
    plan.add_argument("model", type=Path)
    plan.add_argument("features", type=Path)
    plan.add_argument("--level", required=True, help="e.g. 13+")
    plan.add_argument("--out", required=True, type=Path)
    plan.add_argument("--density-window", type=float, nargs=3, action="append",
                      metavar=("START_SECONDS", "END_SECONDS", "SCALE"),
                      help="override density for part of the audio; 0 leaves the range empty")
    plan.add_argument("--density-ramp", type=float, nargs=4, action="append",
                      metavar=("START_SECONDS", "END_SECONDS", "START_SCALE", "END_SCALE"),
                      help="linearly vary timing density across a passage")
    plan.set_defaults(run=_predict)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"WHEN failed: {exc}\n")


if __name__ == "__main__":
    main()

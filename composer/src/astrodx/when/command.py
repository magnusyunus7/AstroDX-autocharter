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
from .density import density_phrase, difficulty_settings, override_density, section_phrase
from .model import (choose_scored_timing, evaluate, fit, keep_reference_quiet, keep_unedited_timing, select,
                    probabilities, rank_slow_attacks, separate_contacts)
from .rhythms import BAR_BEATS, FEELS, choose_rhythms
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


OVERFLOW = 1.2          # a bar takes at most this much of its share when busier bars are full


def _shared_budgets(total, weights, playable, phrases=None):
    """Split `total` hits over bars in proportion to their weights, no bar above its playable positions.

    What full bars cannot hold goes to the others only up to OVERFLOW of their own share: in a slow song a quiet
    part must not fill up with the climax's hits. Equal neighbours in one of the `phrases` get equal hits, and
    each phrase makes up for the rounding of the one before."""
    open_bars = (weights > 0) & (playable > 0)
    if total <= 0 or not open_bars.any():
        return np.zeros(len(weights), dtype=np.int64)
    weights = np.where(open_bars, weights, 0.0)
    shares = own = total * weights / weights.sum()
    limits = np.minimum(playable, OVERFLOW * own)
    for _ in range(8):
        shares = np.minimum(shares, limits)
        room = np.where(shares < limits - 1e-9, weights, 0.0)
        if total - shares.sum() < 0.5 or not room.any():
            break
        shares = shares + (total - shares.sum()) * room / room.sum()
    shares = np.minimum(shares, limits)
    phrases = np.arange(len(weights)) if phrases is None else phrases
    budgets = np.zeros(len(weights), dtype=np.int64)
    owed = 0.0
    for number in np.unique(phrases):
        here = phrases == number
        budgets[here] = np.minimum(playable[here], np.floor(shares[here] + owed / here.sum() + 0.5 + 1e-9))
        budgets[here & ~open_bars] = 0
        owed += shares[here].sum() - budgets[here].sum()
    return np.maximum(0, budgets)


NOTES_PER_HIT = 1.2     # generated charts place about 1.2 notes per planned hit (pairs, slides)


# A phrase keeps one feel: authored charts mix triplets and sixteenths in almost no bar. A song is in triplets
# when its attacks on the thirds of a beat beat those on its half and its quarters by TRIPLET_SONG in the middle
# phrase; a phrase leaves the song's feel only on clear evidence.
TRIPLET_SONG = 1.25
TRIPLET_PHRASE = 1.6
STRAIGHT_PHRASE = 0.8
AUDIBLE_THIRDS = 0.25   # of the attacks on the beat: thirds weaker than this are noise
# How much a bar's choice of positions leans on what the whole phrase plays there, so rhythms come back.
SHARED_RHYTHM = 0.5


def _phrase_ids(bars, lines):
    """The phrase each bar number belongs to: those between `lines`, or every four bars without them."""
    if not lines:
        return bars // 4
    return np.searchsorted(np.array(sorted(lines)), bars, side="right")


def _one_feel(grid, phrases):
    """Mask of the positions in each phrase's own feel, straight sixteenths or triplets, as the audio plays it."""
    inside = np.rint(grid.beats * GRID).astype(int) % GRID
    straight, triplet = inside % (GRID // 4) == 0, inside % (GRID // 3) == 0
    halves, quarters = inside == GRID // 2, straight & (inside % (GRID // 2) > 0)
    numbers = np.unique(phrases)
    loudest = max(1e-9, float(grid.onset.max(initial=0.0)))

    def attack(here, places):
        return float(grid.onset[here & places].mean()) if (here & places).any() else 0.0
    evidence = []           # one ratio per phrase, or None where it is silent
    for number in numbers:
        here = phrases == number
        beat, third = attack(here, inside == 0), attack(here, triplet & (inside > 0))
        other = max(attack(here, halves), attack(here, quarters))
        if max(beat, third, other) < 0.02 * loudest:
            evidence.append(None)
        else:
            evidence.append(third / max(other, 1e-9) if third >= AUDIBLE_THIRDS * beat else 0.0)
    heard = [ratio for ratio in evidence if ratio is not None]
    swung = bool(heard) and np.median(heard) >= TRIPLET_SONG
    allowed = np.zeros(len(inside), bool)
    for number, ratio in zip(numbers, evidence):
        in_triplets = swung if ratio is None else ratio >= (STRAIGHT_PHRASE if swung else TRIPLET_PHRASE)
        allowed |= (phrases == number) & (triplet if in_triplets else straight)
    return allowed


def _shared_rhythm(grid, ranking, phrases):
    """Blend each position's rank with its mean over the bars of the phrase."""
    places = np.rint(grid.beats * GRID).astype(int) % (4 * GRID)
    _, groups = np.unique(phrases.astype(np.int64) * 4 * GRID + places, return_inverse=True)
    mean = np.bincount(groups, weights=ranking) / np.bincount(groups)
    return (1 - SHARED_RHYTHM) * ranking + SHARED_RHYTHM * mean[groups]


def _authored_rhythms(grid, ranking, allowed, budgets, offsets, phrases, rhythms, picked):
    """Replace the positions picked one by one with whole rhythms of authored charts, bar by bar."""
    if not len(offsets):
        return picked
    ticks = np.rint(grid.beats * GRID).astype(int) % (BAR_BEATS * GRID)
    ends = np.append(offsets[1:], len(ticks))
    feels, attacks, places, where = [], [], [], []
    for start, end in zip(offsets, ends):
        straight = (allowed[start:end] & (ticks[start:end] % (GRID // 3) > 0)).any()
        feel = FEELS[0] if straight or not allowed[start:end].any() else FEELS[1]
        step = GRID // feel
        at = np.full(BAR_BEATS * feel, -1)
        on_feel = np.flatnonzero(ticks[start:end] % step == 0)
        at[ticks[start:end][on_feel] // step] = start + on_feel
        feels.append(feel)
        where.append(at)
        places.append((at >= 0) & allowed[at])
        # Roots, so one crash cymbal does not outweigh the bar; weighted, so light beats and ramps show.
        attacks.append(np.where(at >= 0, np.sqrt(np.maximum(0, grid.onset[at]) * grid.density_scale[at]), 0.0))
    chosen = choose_rhythms(rhythms, feels, attacks, places, budgets, phrases)
    bars = np.searchsorted(offsets, picked, side="right") - 1
    kept = [at[hits] if hits is not None else picked[bars == bar]
            for bar, (at, hits) in enumerate(zip(where, chosen))]
    return separate_contacts(grid, np.concatenate(kept).astype(np.int64), np.where(allowed, ranking, -np.inf),
                             allowed, offsets, ends)


def plan_audio_timing(grid, model, level, feature_level, *, source, active_multiplier,
                      density_windows=(), density_ramps=(), guide=None, shares=False, phrase_lines=(), rhythms=None):
    """Plan hit times; with audio rules, an optional trained guide helps rank straight positions.

    Density windows and ramps scale the audio's hit likelihood in their ranges. With `shares`
    (pacing by sections) they set each bar's share of the chart's hits instead: a climax gets its
    notes even where the audio has few sharp attacks, and the audio only picks which positions in
    the bar are hit, in one feel and much the same rhythm through a phrase (the bars between
    `phrase_lines`). `shares` as a number is the chart's average notes per second over the song
    (authored charts of the level); True keeps the automatic plan's hit count. With `rhythms` (see
    when.rhythms) the hits of two bars together form a rhythm of an authored chart."""
    calibrated = model is not None and "difficulty_step" in model
    original = difficulty_grid(grid, feature_level) if calibrated else grid
    if not (density_windows or density_ramps):
        return _plan(original, model, level, source=source, active_multiplier=active_multiplier,
                     feature_level=feature_level, guide=guide)

    manual = override_density(grid.seconds, np.full(len(grid.seconds), np.nan), density_windows, density_ramps)
    if shares:
        baseline = _choose_timing(original, *_timing_scores(original, model, level, guide), active_multiplier,
                                  model=model, feature_level=feature_level)
        weights = np.where(np.isfinite(manual), manual, 1.0)
        silent = grid.density_scale <= 0 if grid.density_scale is not None else np.zeros(len(weights), bool)
        paced = replace(grid, density_scale=np.where(silent, 0.0, weights))
        if calibrated:
            paced = difficulty_grid(paced, feature_level)
        _, priorities = _timing_scores(paced, model, level, guide)
        _, offsets = np.unique(paced.bars, return_index=True)
        sizes = np.diff(offsets, append=len(weights))
        phrases = _phrase_ids(paced.bars, phrase_lines)
        allowed = _one_feel(paced, phrases) & (paced.density_scale > 0)
        priorities = np.where(allowed, _shared_rhythm(paced, priorities, phrases), -np.inf)
        playable = np.add.reduceat(allowed, offsets)
        total = len(baseline)
        if shares is not True:
            audible = np.flatnonzero(~silent)
            seconds = float(grid.seconds[audible[-1]] - grid.seconds[audible[0]]) if len(audible) > 1 else 0.0
            total = round(float(shares) * seconds / NOTES_PER_HIT)
        budgets = _shared_budgets(total, np.add.reduceat(weights, offsets) / sizes, playable, phrases[offsets])
        selected = select(paced, priorities, offsets, budgets)
        if rhythms is not None:
            selected = _authored_rhythms(paced, priorities, allowed, budgets, offsets, phrases[offsets], rhythms, selected)
        return _plan(paced, model, level, source=source, selected=selected, guide=guide, phrase=section_phrase)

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
          active_multiplier=1.0, feature_level=None, guide=None, phrase=density_phrase) -> dict:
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
             **({"phrase": phrase(grid.density_scale[index])} if grid.density_scale is not None else {})}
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

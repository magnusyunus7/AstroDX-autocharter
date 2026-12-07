"""Generate drafts and compare them with authored charts on held-out songs."""

import argparse
import hashlib
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from astrodx.chart.ir import Hold, Slide, Tap
from astrodx.chart.maidata import read_maidata
from astrodx.dataset.audit import _title_key
from astrodx.when.command import EXCLUDED, _examples, _write_json
from astrodx.when.data import LABEL_TOLERANCE, _timeline, parse_level
from astrodx.when.model import fit, matching_metrics

from .pipeline import compose


def _partition(examples, titles, *, minimum_training_songs=3):
    requested = {_title_key(title) for title in titles}
    eligible = [item for item in examples if _title_key(item.song) in requested]
    missing = requested - {_title_key(item.song) for item in eligible}
    if missing:
        raise ValueError("held-out songs missing from the paired corpus: " + ", ".join(sorted(missing)))
    held_groups = {item.group for item in eligible}
    training = [item for item in examples if item.group not in held_groups]
    if len({item.group for item in training}) < minimum_training_songs:
        raise ValueError("benchmark needs at least three other paired songs for training")
    excluded = sorted({item.song for item in examples if item.group in held_groups})
    return requested, training, excluded


def _paired_charts(root, requested, slot):
    cases = {}
    for path in sorted(root.rglob("maidata.txt")):
        relative = path.parent.relative_to(root)
        if any(part in EXCLUDED or part.startswith("[") for part in relative.parts):
            continue
        audio = path.with_name("track.mp3")
        if not audio.is_file():
            continue
        try:
            document = read_maidata(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        title = document.title or path.parent.name
        key = _title_key(title)
        difficulty = next((item for item in document.difficulties if item.slot == slot), None)
        if key not in requested or difficulty is None:
            continue
        if key in cases:
            raise ValueError(f"multiple MP3 charts match {title!r} in slot {slot}")
        cache_key = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:16]
        cases[key] = (title, audio, cache_key, difficulty, document.parse(difficulty))
    if requested - cases.keys():
        raise ValueError("held-out songs need a paired MP3 and the requested chart slot: "
                         + ", ".join(sorted(requested - cases.keys())))
    return [cases[key] for key in sorted(cases)]


def _reference_grid_coverage(reference, anchors, duration):
    _, candidate_times, _ = _timeline(reference.chart.tempo, reference.first or 0.0, duration)
    return {
        "exact_matches": matching_metrics(candidate_times, anchors, tolerance=1e-6)["matches"],
        "matches_within_25ms": matching_metrics(candidate_times, anchors, tolerance=LABEL_TOLERANCE)["matches"],
        "reference_anchors": len(anchors),
    }


def _profile(timed, duration):
    times = {beat: timed.audio_seconds(beat) for beat in {note.beat for note in timed.chart.notes}}
    notes = [note for note in timed.chart.notes if 0 <= times[note.beat] < duration]
    kinds = Counter()
    by_kind_and_bin = Counter()
    contacts_by_beat = defaultdict(list)
    ring_by_time = defaultdict(set)
    for note in notes:
        kind = type(note).__name__.lower()
        kinds[kind] += 1
        contacts_by_beat[note.beat].append(kind)
        time = times[note.beat]
        by_kind_and_bin[kind, int(time // 5)] += 1
        if isinstance(note, (Tap, Hold)):
            ring_by_time[time].add(note.button)
        elif isinstance(note, Slide) and note.head in {"star", "tap", "sudden"}:
            ring_by_time[time].add(note.start)
    shapes = Counter()
    shapes_by_segment_beats = defaultdict(Counter)
    for note in notes:
        if isinstance(note, Slide):
            for path in note.paths:
                for segment in path.segments:
                    shapes[segment.shape] += 1
                    duration_key = str(segment.length) if segment.length is not None else "shared"
                    shapes_by_segment_beats[segment.shape][duration_key] += 1
    chords = Counter()
    chords_by_bin = Counter()
    for beat, contacts in contacts_by_beat.items():
        if len(contacts) > 1:
            chord = "+".join(sorted(contacts))
            chords[chord] += 1
            chords_by_bin[chord, int(times[beat] // 5)] += 1
    anchors = sorted(times[beat] for beat in contacts_by_beat)
    paired_slide_heads = sorted(times[beat] for beat, contacts in contacts_by_beat.items()
                                if contacts == ["slide", "slide"])
    bins = Counter(int(seconds // 5) for seconds in anchors)
    rapid_pads = Counter()
    for previous, current in zip(anchors, anchors[1:]):
        if current - previous < 0.16:
            rapid_pads[int(current // 5)] += len(ring_by_time[previous] & ring_by_time[current])
    windows = range(math.ceil(duration / 5))
    return anchors, {"anchors": len(anchors), "notes": dict(kinds), "slide_shapes": dict(shapes),
                     "slide_shapes_by_segment_beats": {shape: dict(lengths)
                                                       for shape, lengths in shapes_by_segment_beats.items()},
                     "chords": sum(chords.values()), "chord_types": dict(chords),
                     "paired_slide_head_seconds": paired_slide_heads,
                     "anchors_per_five_seconds": [bins[i] for i in windows],
                     "rapid_ring_repeats": sum(rapid_pads.values()),
                     "rapid_ring_repeats_per_five_seconds": [rapid_pads[i] for i in windows],
                     "notes_per_five_seconds": {kind: [by_kind_and_bin[kind, i] for i in windows] for kind in kinds},
                     "chords_per_five_seconds": {chord: [chords_by_bin[chord, i] for i in windows] for chord in chords}}


def benchmark(corpus, library, cache, titles, *, slot=5, candidates=2, ffmpeg="ffmpeg", timing_method="trained"):
    if not corpus.is_dir():
        raise ValueError("paired corpus must be an existing directory")
    if timing_method not in {"auto", "trained", "audio_rules"}:
        raise ValueError("timing method must be auto, trained or audio_rules")
    examples, _, skipped, unpaired = _examples(corpus, cache, tuple(sorted({4, 5, slot})), ffmpeg)
    trained = timing_method != "audio_rules"
    requested, training, excluded = _partition(examples, titles, minimum_training_songs=3 if trained else 0)
    cases = _paired_charts(corpus, requested, slot)
    model = fit(training) if trained else None
    songs = []
    with TemporaryDirectory() as directory:
        model_path = Path(directory) / "model.json" if trained else None
        if model_path is not None:
            _write_json(model_path, model)
        for title, audio, key, difficulty, reference in cases:
            draft = compose(
                audio, title=title + " comparison draft", level=parse_level(difficulty.level), slot=slot,
                tempo=reference.chart.tempo, first=reference.first or 0.0, model=model_path, library=library,
                cache=cache / f"{key}-slot{slot}.npz", ffmpeg=ffmpeg, candidates=candidates,
                source_title=title, excluded_sources=excluded, automatic_timing=timing_method == "auto",
            )
            document = read_maidata(draft.text)
            generated = document.parse(document.difficulties[0])
            duration = draft.report["audio_duration_seconds"]
            ref_times, ref_profile = _profile(reference, duration)
            draft_times, draft_profile = _profile(generated, duration)
            ref_pairs = ref_profile["paired_slide_head_seconds"]
            draft_pairs = draft_profile["paired_slide_head_seconds"]
            songs.append({
                "title": title, "level": difficulty.level, "reference": ref_profile, "draft": draft_profile,
                "used_timing_method": draft.report["timing_method"],
                "timing_fallback": draft.report["timing_fallback"],
                "reference_grid_coverage": _reference_grid_coverage(reference, ref_times, duration),
                "timing_at_50ms": matching_metrics(draft_times, ref_times),
                "paired_slides_at_50ms": {
                    **matching_metrics(draft_pairs, ref_pairs),
                    "reference_with_any_draft_anchor": matching_metrics(draft_times, ref_pairs)["matches"],
                },
                "requested_anchors": draft.report["requested_anchors"],
                "trimmed_tail_anchors": draft.report["trimmed_tail_anchors"],
                "simai_round_trip_passed": draft.report["simai_round_trip_passed"],
            })
    return {"schema_version": 1, "slot": slot, "timing_method": timing_method,
            "training_song_groups": model["training_song_groups"] if model is not None else [],
            "excluded_sources": excluded, "skipped_pairs": skipped, "unpaired": unpaired, "songs": songs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hold-out", required=True, action="append", help="authored song title, repeat to hold out several")
    parser.add_argument("--slot", type=int, choices=range(1, 7), default=5)
    parser.add_argument("--candidates", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--timing-method", choices=("auto", "trained", "audio_rules"), default="trained")
    args = parser.parse_args()
    if args.out.resolve() == args.library.resolve():
        parser.error("report path must differ from the motif library")
    try:
        result = benchmark(args.corpus, args.library, args.cache, args.hold_out, slot=args.slot,
                           candidates=args.candidates, ffmpeg=args.ffmpeg, timing_method=args.timing_method)
        _write_json(args.out, result)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")
    print(f"Compared {len(result['songs'])} held-out charts. Report saved to {args.out}")


if __name__ == "__main__":
    main()

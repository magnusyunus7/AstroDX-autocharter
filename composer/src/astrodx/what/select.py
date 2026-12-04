"""Choose motifs across phrases with a bounded beam search."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from random import Random
from statistics import median

PHRASES = ("break", "pre-drop", "active")
BEAM_WIDTH = 8
SLIDE_AUDIO_WEIGHT = 0.55


@dataclass(frozen=True)
class Directive:
    start: float
    end: float
    phrase: str

    def __post_init__(self):
        if not (math.isfinite(self.start) and math.isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError("a phrase needs finite seconds with 0 <= start < end")
        if self.phrase not in PHRASES:
            raise ValueError(f"phrase must be one of {', '.join(PHRASES)}")


@dataclass(frozen=True)
class Choice:
    motif: dict
    cost: float
    rate: float
    metrics: dict

    @property
    def festival(self):
        return self.motif["family"] == "festival-slide"


@dataclass(frozen=True)
class State:
    cost: float
    indices: tuple[int, ...]
    previous: Choice | None
    run: int
    next_festival_bar: int = 0


def phrase_at(anchor, directives, fallback="active"):
    seconds = anchor["seconds"]
    return next((cue.phrase for cue in directives if cue.start <= seconds < cue.end),
                anchor.get("phrase", fallback))


def _contexts(window, directives, typical_density):
    anchors = window["anchors"]
    automatic = "break" if len(anchors) / window["span_bars"] <= 0.4 * typical_density else "active"
    return tuple(phrase_at(anchor, directives, automatic) for anchor in anchors)


def _choice(motif, anchors, phrases, target_level, when_scale, motif_scale, slide_support):
    occupied = []
    pending_heads = {}
    previous_buttons = set()
    previous_time = -1.0
    counts = Counter()
    groups = motif["gestures_by_anchor"]
    if len(groups) != len(anchors):
        raise ValueError("expected one gesture group per timing anchor")
    for anchor, group, phrase in zip(anchors, groups, phrases, strict=True):
        beat = anchor["beat_tick"] / when_scale
        seconds = anchor["seconds"]
        buttons = {(note.get("sensor_group"), note["ring_offset"]) for note in group}
        if seconds - previous_time < 0.16:
            counts["rapid_same_button_hits"] += len(buttons & previous_buttons)
        previous_time, previous_buttons = seconds, buttons
        occupied = [(start, end) for start, end in occupied if end > beat]
        counts["crowded_anchors"] += int(len(group) + sum(start <= beat for start, _ in occupied) > 2)
        techniques = len(group) - 1
        for gesture in group:
            if gesture["kind"] in {"tap", "touch"}:
                if gesture["kind"] == "touch":
                    counts["touches"] += 1
                continue
            techniques += 1
            if gesture.get("segments"):
                if phrase != "active":
                    return None
                counts["festival_slides"] += 1
            wait = gesture.get("wait_ticks", 0) / motif_scale
            length = gesture["duration_ticks"] / motif_scale
            occupied.append((beat + wait, beat + wait + length))
            if gesture["kind"] == "slide":
                if phrase == "active" and slide_support is not None and not gesture.get("segments"):
                    counts["slide_audio_support"] += slide_support(beat, seconds, wait, length)
                button = gesture["ring_offset"]
                counts["overlapping_slide_heads"] += int(pending_heads.get(button, -1) > beat)
                pending_heads[button] = beat + wait
        counts["technique_accents"] += techniques
        counts[f"{phrase.replace('-', '')}_technique_accents"] += techniques

    active = phrases.count("active")
    active_tech = counts["active_technique_accents"]
    fit = 3 * motif["mean_shift_beats"] + 0.2 * motif["max_shift_beats"]
    fit += 0.15 * abs(target_level - motif["example_source"]["level"])
    detail = 0.16 * max(0, 0.12 * active - active_tech) + 0.11 * max(0, active_tech - 0.42 * active)
    cost = fit + detail + 0.60 * counts["crowded_anchors"] + 0.22 * counts["rapid_same_button_hits"]
    cost += 0.35 * counts["overlapping_slide_heads"] + 0.85 * counts["break_technique_accents"]
    cost += 0.50 * counts["predrop_technique_accents"] - 1.05 * counts["festival_slides"]
    cost -= SLIDE_AUDIO_WEIGHT * min(1.6, counts["slide_audio_support"])
    return Choice(motif, cost, counts["technique_accents"] / len(anchors), dict(counts))


def _transition(previous, current, run, same_phrase):
    if previous is None:
        return 0
    repeat = 0.24 * max(0, run - 2)
    if not same_phrase:
        return repeat
    return repeat + 0.30 * max(0, abs(previous.rate - current.rate) - 0.18)


def _metrics(sequence):
    metrics = Counter()
    last = None
    run = 0
    for choice in sequence:
        if choice is None:
            last, run = None, 0
            continue
        identifier = choice.motif["motif_id"]
        run = run + 1 if last == identifier else 1
        last = identifier
        metrics["repetitions_after_two"] += int(run > 2)
        metrics.update(choice.metrics)
    return dict(metrics)


def select_patterns(retrieval: dict, directives=(), *, seed: int | None = None, slide_support=None) -> dict:
    """Select a pattern per matched window and preserve each WHEN anchor."""
    if retrieval.get("schema_version") != 1:
        raise ValueError("expected a version 1 retrieval")
    windows = retrieval["windows"]
    occupied = [len(w["anchors"]) / w["span_bars"] for w in windows if w["anchors"]]
    typical = median(occupied) if occupied else 0
    when_scale, motif_scale = retrieval["when_ticks_per_beat"], retrieval["motif_ticks_per_beat"]
    if when_scale <= 0 or motif_scale <= 0:
        raise ValueError("tick resolutions must be positive")
    level = retrieval["level"]
    contexts = [_contexts(window, directives, typical) for window in windows]
    candidates = [
        [choice for motif in window["alternatives"]
         if (choice := _choice(motif, window["anchors"], context, level, when_scale, motif_scale,
                               slide_support)) is not None]
        for window, context in zip(windows, contexts, strict=True)
    ]
    if seed is not None:
        random = Random(seed)
        candidates = [[replace(option, cost=option.cost + random.uniform(-0.30, 0.30))
                       for option in choices] for choices in candidates]
    beam = [State(0, (), None, 0)]
    previous_context, previous_end = (), None
    for window, options, context in zip(windows, candidates, contexts, strict=True):
        if not options:
            beam = [State(state.cost, state.indices + (-1,), None, 0, state.next_festival_bar)
                    for state in beam]
            previous_context, previous_end = (), None
            continue
        adjacent = previous_end == window["start_bar"]
        same_phrase = adjacent and previous_context[-1] == context[0]
        next_states = {}
        for state in beam:
            previous = state.previous if adjacent else None
            for index, option in enumerate(options):
                if option.festival and window["start_bar"] < state.next_festival_bar:
                    continue
                next_bar = (window["start_bar"] + window["span_bars"] + 2
                            if option.festival else state.next_festival_bar)
                repeated = previous is not None and previous.motif["motif_id"] == option.motif["motif_id"]
                run = state.run + 1 if repeated else 1
                cost = state.cost + option.cost + _transition(previous, option, run, same_phrase)
                key = (index, run, next_bar)
                old = next_states.get(key)
                if old is None or cost < old.cost:
                    next_states[key] = State(cost, state.indices + (index,), option, run, next_bar)
        beam = sorted(next_states.values(), key=lambda state: (state.cost, state.indices))[:BEAM_WIDTH]
        previous_context, previous_end = context, window["start_bar"] + window["span_bars"]

    choices = [options[index] if index >= 0 else None
               for options, index in zip(candidates, beam[0].indices, strict=True)]
    return {
        "schema_version": 1, "source": retrieval["source"], "level": level,
        "when_ticks_per_beat": when_scale, "motif_ticks_per_beat": motif_scale,
        "metrics": {"retrieval_first": _metrics(options[0] if options else None for options in candidates),
                    "selected": _metrics(choices)},
        "windows": [
            {"start_bar": window["start_bar"], "span_bars": window["span_bars"], "status": window["status"],
             "anchors": window["anchors"], "phrase_by_anchor": list(context),
             "selected": choice.motif if choice else None,
             "fallbacks": [option.motif for option in sorted(options, key=lambda item: item.cost)
                           if option is not choice and (not option.festival or choice.festival)]}
            for window, choice, context, options in zip(windows, choices, contexts, candidates, strict=True)
        ],
    }

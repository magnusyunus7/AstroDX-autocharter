"""Choose motifs across phrases with a bounded beam search."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from random import Random
from statistics import median

from astrodx.patterns.motifs import PATTERN_MEMORY_BARS, movement_signature
from astrodx.where.rules import CONTACT

PHRASES = ("break", "pre-drop", "active")
BEAM_WIDTH = 8
SLIDE_AUDIO_WEIGHT = 0.55
MOTIF_ADAPTATION_COST = 1.25
JOINED_MOTIF_COST = 0.12
TURN_ACCENT_MIN_GAP = 0.15
PATTERN_REUSE_COST = 0.17
MASTER_CHORD_RATE = 0.25
FAST_PAIR_SECONDS = 0.2
WIDE_JUMP_LEVEL = 13.5
WIDE_JUMP_RATE = 0.2
WIDE_JUMP_REWARD = 0.5
HOLD_SHARE_LEVEL = 13
HOLD_SHARE = 0.2
HOLD_EXCESS_COST = 0.45
# How three quick single hits in even time move, in the library's charts of 13+ to 14+: 22 to 30% roll on to the
# next button the same way, 27 to 36% go back and forth between two, 27% turn back to a third button, 7 to 10%
# keep their way in wider steps. More of the last two than that, and the hands have nothing to follow.
FLOW_SECONDS = 0.2
ROLL_RATE, TURN_RATE, LEAP_RATE = 0.3, 0.25, 0.08
ROLL_REWARD = 0.25
STRAY_COST = 0.3
# Rolls are short: two bars hold at most four hits in a row of them in 86% of cases, eight in 96%.
ROLL_LENGTH = 5
LONG_ROLL_COST = 0.3
# A slide that ends on a hit and has no tap to start it is turned back into a tap later on.
LOST_SLIDE_COST = 0.3
# A star hit again this soon is one blurred press; in a slower song the same pattern leaves time for both.
STAR_REPRESS_SECONDS, STAR_REPRESS_COST = 0.125, 1.0
# A phrase may say the same thing twice; after that it wears out.
WORN_PATTERN_USES, WORN_PATTERN_COST = 2, 1.0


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
    pattern: str | None = None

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
    recent_patterns: tuple[tuple[int, str], ...] = ()


def phrase_at(anchor, directives, fallback="active"):
    seconds = anchor["seconds"]
    return next((cue.phrase for cue in directives if cue.start <= seconds < cue.end),
                anchor.get("phrase", fallback))


def _contexts(window, directives, typical_density):
    anchors = window["anchors"]
    automatic = "break" if len(anchors) / window["span_bars"] <= 0.4 * typical_density else "active"
    return tuple(phrase_at(anchor, directives, automatic) for anchor in anchors)


def _choice(motif, anchors, phrases, target_level, when_scale, motif_scale, slide_support, hold_support, driving_ticks, chord_strength,
            steady=False):
    occupied = []
    pending_heads = {}
    previous_buttons = set()
    previous_lanes = []
    previous_time = -1.0
    counts = Counter()
    groups = motif["gestures_by_anchor"]
    if len(groups) != len(anchors):
        raise ValueError("expected one gesture group per timing anchor")
    audio_scale = min(1.0, max(0.40, 0.40 + 0.23 * (target_level - 10))) if target_level < 13 else 1.0
    for index, (anchor, group, phrase) in enumerate(zip(anchors, groups, phrases, strict=True)):
        beat = anchor["beat_tick"] / when_scale
        seconds = anchor["seconds"]
        driving = phrase == "active" and anchor["beat_tick"] in driving_ticks
        if driving:
            counts["driving_anchors"] += 1
        if phrase == "active":
            before = seconds - anchors[index - 1]["seconds"] if index else CONTACT
            after = anchors[index + 1]["seconds"] - seconds if index + 1 < len(anchors) else CONTACT
            if min(before, after) >= CONTACT:
                counts["active_chord_slots"] += 1
                counts["active_chords"] += len(group) == 2
                if len(group) == 2:
                    strength = chord_strength.get(anchor["beat_tick"], 0.0)
                    counts["chord_audio_support"] += min(1.0, max(0.0, strength - 1.0))
            if index and index + 1 < len(anchors) and min(before, after) >= 0.24:
                counts["spacious_slide_slots"] += 1
            counts["active_slides"] += sum(gesture["kind"] == "slide" for gesture in group)
        buttons = {(note.get("sensor_group"), note["ring_offset"]) for note in group}
        lanes = [note["ring_offset"] for note in group if note["kind"] != "touch"]
        if phrase == "active" and len(lanes) == 1 and len(previous_lanes) == 1 and seconds - previous_time < FAST_PAIR_SECONDS:
            counts["fast_pairs"] += 1
            jump = abs(lanes[0] - previous_lanes[0]) % 8
            counts["wide_jumps"] += min(jump, 8 - jump) >= 3
        previous_lanes = lanes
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
                    counts["driving_touches"] += driving
                continue
            techniques += 1
            if gesture.get("segments"):
                if phrase != "active":
                    return None
                counts["festival_slides"] += 1
            wait = gesture.get("wait_ticks", 0) / motif_scale
            length = gesture["duration_ticks"] / motif_scale
            occupied.append((beat + wait, beat + wait + length))
            if gesture["kind"] == "hold" and phrase == "active":
                counts["active_holds"] += 1
                if hold_support is not None:
                    counts["hold_audio_support"] += hold_support(beat, seconds, length)
            if gesture["kind"] == "slide":
                if phrase == "active" and slide_support is not None and not gesture.get("segments"):
                    support = audio_scale * slide_support(beat, seconds, wait, length)
                    counts["slide_audio_support"] += support
                    if gesture["shape"] == "V" and min(before, after) >= TURN_ACCENT_MIN_GAP:
                        counts["turning_audio_support"] += support
                button = gesture["ring_offset"]
                counts["overlapping_slide_heads"] += int(pending_heads.get(button, -1) > beat)
                pending_heads[button] = beat + wait
        counts["technique_accents"] += techniques
        counts[f"{phrase.replace('-', '')}_technique_accents"] += techniques

    active = phrases.count("active")
    active_tech = counts["active_technique_accents"]
    fit = 3 * motif["mean_shift_beats"] + 0.2 * motif["max_shift_beats"]
    fit += 0.15 * abs(target_level - motif["example_source"]["level"])
    if motif.get("joined_from"):
        fit += JOINED_MOTIF_COST
    detail = 0.16 * max(0, 0.12 * active - active_tech) + 0.11 * max(0, active_tech - 0.42 * active)
    cost = fit + detail + 0.60 * counts["crowded_anchors"] + 0.22 * counts["rapid_same_button_hits"]
    cost += 0.35 * counts["overlapping_slide_heads"] + 0.85 * counts["break_technique_accents"]
    cost += 0.50 * counts["predrop_technique_accents"] - 1.05 * counts["festival_slides"]
    cost -= SLIDE_AUDIO_WEIGHT * min(1.6, counts["slide_audio_support"])
    cost -= 0.30 * min(1.0, counts["turning_audio_support"])
    cost -= 0.65 * min(1.6, counts["hold_audio_support"])
    cost = _mix_cost(cost, target_level, active, counts)
    cost -= 0.29 * min(2.0, counts["chord_audio_support"])
    if steady:
        cost += _flow_cost(groups, anchors, counts)
        cost += STAR_REPRESS_COST * _star_represses(groups, anchors)
        cost += LOST_SLIDE_COST * _lost_slides(groups, anchors, when_scale, motif_scale)
    elif target_level >= WIDE_JUMP_LEVEL:
        # Master phrases move across the ring: about a fifth of quick single-hit
        # moves in authored charts jump three or more positions.
        cost -= WIDE_JUMP_REWARD * min(counts["wide_jumps"], WIDE_JUMP_RATE * counts["fast_pairs"])
    if target_level >= HOLD_SHARE_LEVEL:
        # Authored Master charts hold about a tenth of their hits; sustained audio
        # should not turn whole phrases into hold runs.
        cost += HOLD_EXCESS_COST * max(0, counts["active_holds"] - HOLD_SHARE * active)
    # Keep room for ring movement in closely spaced active phrases.
    if (target_level >= 13.5 and 4 <= active == len(anchors)
            and anchors[-1]["seconds"] - anchors[0]["seconds"] <= 0.28 * (active - 1)):
        cost += 0.72 * max(0, counts["active_holds"] - 0.25 * active)
        cost += 0.46 * max(0, counts["touches"] - 0.25 * active)
    driving = counts["driving_anchors"]
    if driving >= max(3, 0.65 * active):
        cost += 0.33 * max(0, counts["driving_touches"] - 0.30 * driving)
    if motif.get("playable_on_its_own") is False:
        cost += MOTIF_ADAPTATION_COST
    pattern = None
    if active >= 4 and active == len(anchors):
        # Library gestures are already normalized for rotation and mirroring.
        # Source timing and note flags can differ while the movement is the same.
        pattern = movement_signature(groups)
    return Choice(motif, cost, counts["technique_accents"] / len(anchors), dict(counts), pattern)


def _flow_cost(groups, anchors, counts):
    """Favor runs a hand can follow: rolls around the ring and trills over zigzags and uneven leaps."""
    lanes = [group[0]["ring_offset"] if len(group) == 1 and group[0]["kind"] != "touch" else None for group in groups]
    seconds = [anchor["seconds"] for anchor in anchors]
    rolling = 0
    for at in range(len(lanes) - 2):
        rolling, before = 0, rolling
        first, second, third = lanes[at:at + 3]
        gaps = seconds[at + 1] - seconds[at], seconds[at + 2] - seconds[at + 1]
        if None in (first, second, third) or max(gaps) > FLOW_SECONDS or abs(gaps[0] - gaps[1]) > 0.01:
            continue
        counts["quick_triples"] += 1
        step, following = (second - first + 4) % 8 - 4, (third - second + 4) % 8 - 4
        if step == following and abs(step) == 1:
            counts["rolls"] += 1
            rolling = before + 1
            counts["long_roll_hits"] += rolling + 2 > ROLL_LENGTH
        elif first != third and step and following:
            # straight across the ring is no direction
            counts["leaps" if step * following > 0 and -4 not in (step, following) else "turns"] += 1
    triples = counts["quick_triples"]
    stray = max(0, counts["turns"] - TURN_RATE * triples) + max(0, counts["leaps"] - LEAP_RATE * triples)
    return (STRAY_COST * stray + LONG_ROLL_COST * counts["long_roll_hits"]
            - ROLL_REWARD * min(counts["rolls"], ROLL_RATE * triples))


def _star_represses(groups, anchors):
    """Stars whose button the next hit presses again too soon to tell the two apart."""
    return sum(after["seconds"] - star["seconds"] < STAR_REPRESS_SECONDS
               and bool({note["ring_offset"] for note in group if note["kind"] == "slide"}
                        & {note["ring_offset"] for note in following if note["kind"] != "touch"})
               for star, after, group, following in zip(anchors, anchors[1:], groups, groups[1:]))


def _lost_slides(groups, anchors, when_scale, motif_scale):
    """Slides of a motif that end on a hit without a tap on their star's button as they start to move."""
    lanes = {round(anchor["beat_tick"] * motif_scale / when_scale):
             {note["ring_offset"] for note in group if note["kind"] != "touch"}
             for anchor, group in zip(anchors, groups)}
    lost = 0
    for anchor, group in zip(anchors, groups):
        for note in group:
            if note["kind"] == "slide" and not note.get("segments"):
                start = round(anchor["beat_tick"] * motif_scale / when_scale) + note.get("wait_ticks", 0)
                lost += bool(lanes.get(start + note["duration_ticks"])) and note["ring_offset"] not in lanes.get(start, ())
    return lost


def _mix_cost(cost, level, active, counts):
    # Authored charts at easier levels give chords more space. Reward rhythmically
    # reachable chords and preserve room for slides where the reference mix supports them.
    # Authored Master charts from 13+ to 14+ keep about a quarter of their hits
    # as chords, so the allowance stops shrinking at that rate.
    chord_rate = min(0.42, max(MASTER_CHORD_RATE, 0.42 - 0.052 * (level - 10)))
    chord_target = min(counts["active_chord_slots"], chord_rate * active)
    chord_weight = max(0.15, 0.44 - 0.10 * (level - 10))
    slide_target = active * (0.18 if 13.5 <= level < 14 else 0.13)
    if level >= 12:
        # Give rhythmically spaced, audible slides room without setting a count for rests.
        slide_target += min(0.35 * counts["spacious_slide_slots"], counts["slide_audio_support"])
    slides = counts["active_slides"]
    slide_weight = 0.43 if level >= 12 else 0.26
    cost -= chord_weight * min(counts["active_chords"], chord_target)
    cost -= slide_weight * min(slides, slide_target)
    if level < 12:
        cost += 0.09 * max(0, slides - slide_target)
    elif level < 13.5:
        # Keep slide-heavy phrases from displacing holds and pairs at these levels.
        cost += 0.30 * max(0, slides - slide_target)
    return cost


def _transition(previous, current, run, same_phrase):
    if previous is None:
        return 0
    repeat = 0.24 * max(0, run - 2)
    if not same_phrase:
        return repeat
    return repeat + 0.30 * max(0, abs(previous.rate - current.rate) - 0.18)


def _metrics(sequence, windows):
    metrics = Counter()
    last = None
    run = 0
    last_pattern_end = {}
    for choice, window in zip(sequence, windows, strict=True):
        if choice is None:
            last, run = None, 0
            continue
        identifier = choice.motif["motif_id"]
        run = run + 1 if last == identifier else 1
        last = identifier
        metrics["repetitions_after_two"] += int(run > 2)
        if choice.pattern is not None:
            start = window["start_bar"]
            last_end = last_pattern_end.get(choice.pattern)
            metrics["recent_pattern_reuses"] += int(last_end is not None and start - last_end < PATTERN_MEMORY_BARS)
            last_pattern_end[choice.pattern] = start + window["span_bars"]
        metrics.update(choice.metrics)
    return dict(metrics)


def select_patterns(retrieval: dict, directives=(), *, seed: int | None = None, slide_support=None,
                    hold_support=None, driving_ticks=frozenset(), chord_strength=None, steady=False) -> dict:
    """Select a pattern per matched window and preserve each WHEN anchor. `steady` prefers runs that flow."""
    if retrieval.get("schema_version") != 1:
        raise ValueError("expected a version 1 retrieval")
    chord_strength = chord_strength or {}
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
                               slide_support, hold_support, driving_ticks, chord_strength, steady)) is not None]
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
            beam = [replace(state, indices=state.indices + (-1,), previous=None, run=0)
                    for state in beam]
            previous_context, previous_end = (), None
            continue
        adjacent = previous_end == window["start_bar"]
        same_phrase = adjacent and previous_context[-1] == context[0]
        next_states = {}
        end_bar = window["start_bar"] + window["span_bars"]
        for state in beam:
            previous = state.previous if adjacent else None
            recent = tuple(entry for entry in state.recent_patterns if
                           window["start_bar"] - entry[0] < PATTERN_MEMORY_BARS)
            uses = Counter(pattern for _, pattern in recent)
            for index, option in enumerate(options):
                if option.festival and window["start_bar"] < state.next_festival_bar:
                    continue
                next_bar = end_bar + 2 if option.festival else state.next_festival_bar
                repeated = previous is not None and previous.motif["motif_id"] == option.motif["motif_id"]
                run = state.run + 1 if repeated else 1
                cost = state.cost + option.cost + _transition(previous, option, run, same_phrase)
                history = recent
                if option.pattern is not None:
                    cost += PATTERN_REUSE_COST * uses[option.pattern]
                    if steady:
                        cost += WORN_PATTERN_COST * max(0, uses[option.pattern] + 1 - WORN_PATTERN_USES)
                    history += ((end_bar, option.pattern),)
                key = (index, run, next_bar, history)
                old = next_states.get(key)
                if old is None or cost < old.cost:
                    next_states[key] = State(cost, state.indices + (index,), option, run, next_bar, history)
        beam = sorted(next_states.values(), key=lambda state: (state.cost, state.indices))[:BEAM_WIDTH]
        previous_context, previous_end = context, window["start_bar"] + window["span_bars"]

    choices = [options[index] if index >= 0 else None
               for options, index in zip(candidates, beam[0].indices, strict=True)]
    return {
        "schema_version": 1, "source": retrieval["source"], "level": level,
        "when_ticks_per_beat": when_scale, "motif_ticks_per_beat": motif_scale,
        "metrics": {"retrieval_first": _metrics((options[0] if options else None for options in candidates), windows),
                    "selected": _metrics(choices, windows)},
        "windows": [
            {"start_bar": window["start_bar"], "span_bars": window["span_bars"], "status": window["status"],
             "anchors": window["anchors"], "phrase_by_anchor": list(context),
             "selected": choice.motif if choice else None,
             "fallbacks": [option.motif for option in sorted(options, key=lambda item: item.cost)
                           if option is not choice and (not option.festival or choice.festival)]}
            for window, choice, context, options in zip(windows, choices, contexts, candidates, strict=True)
        ],
    }

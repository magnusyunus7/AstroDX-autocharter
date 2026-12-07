
"""Fit original slide techniques to existing timing anchors."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import islice, product

from astrodx.chart.ir import Path, Segment, Slide

from .rules import CONTACT, EPSILON, SHORT_SLIDE, SLIDE_HAND_RECOVERY


@dataclass(frozen=True)
class Technique:
    name: str
    beats: tuple[Fraction, ...]


def _tap(button):
    return {"kind": "tap", "ring_offset": button % 8}


def _slide(start, end, shape, wait, duration, scale):
    return {"kind": "slide", "ring_offset": start % 8, "end_ring_offset": end % 8,
            "shape": shape, "wait_ticks": wait * scale, "duration_ticks": duration * scale}


def _filler(count, pads):
    return [[_tap(pads[i % len(pads)])] for i in range(count)]


def _continuous(anchors, timing, boundary, scale):
    by_beat = {beat: i for i, (beat, _) in enumerate(anchors)}
    for i, (beat, start) in enumerate(anchors):
        for step in (Fraction(1), Fraction(3, 4), Fraction(5, 4), Fraction(3, 2)):
            seconds = float(step) * 60 / timing.chart.bpm_at(beat)
            if not 0.24 <= seconds <= 0.65:
                continue
            variants = (
                ((2, 5, 7), ("cw", "cw", "cw"), (1, 3, 4)),
                ((3, 1, 5), ("cw", "ccw", "-"), (4, 6, 7)),
                ((4, 6, 2), ("-", "cw", "-"), (1, 3, 7)),
            )
            shift = (int(beat // 4) + i) % len(variants)
            for length in (3, 2):
                beats = tuple(beat + j * step for j in range(length))
                if start + (length + 1) * seconds > boundary + EPSILON or any(b not in by_beat for b in beats):
                    continue
                if any(abs(anchors[by_beat[b]][1] - (start + j * seconds)) > EPSILON
                       or timing.chart.bpm_at(b) != timing.chart.bpm_at(beat) for j, b in enumerate(beats)):
                    continue
                for turns, shapes, taps in variants[shift:] + variants[:shift]:
                    groups = _filler(len(anchors), taps)
                    for b, source, end, shape in zip(beats, (0, *turns), turns, shapes):
                        groups[by_beat[b]] = [_slide(source, end, shape, step, step, scale)]
                    yield Technique("continuous", beats), groups


def _umiyuri(anchors, timing, boundary, scale):
    for i in range(len(anchors) - 2):
        for size in (6, 3):
            cluster = anchors[i:i + size]
            if len(cluster) != size:
                continue
            cells = [cluster[j:j + 3] for j in range(0, size, 3)]
            if any(not (Fraction(1, 3) <= middle - start == launch - middle <= Fraction(3, 4))
                   for ((start, _), (middle, _), (launch, _)) in cells):
                continue
            if any(not 0.115 <= later[1] - earlier[1] <= 0.38
                   for cell in cells for earlier, later in zip(cell, cell[1:])):
                continue
            for shape, paths in (
                ("^", ((1, 2, 0, 4), (6, 5, 7, 3))),
                ("-", ((0, 1, 7, 3), (4, 3, 5, 7))),
                ("^", ((2, 3, 1, 5), (7, 6, 0, 4))),
            ):
                groups = _filler(len(anchors), (0, 7, 1, 6))
                for j, (((beat, time), (_, _), (launch, hit)), positions) in enumerate(zip(cells, paths)):
                    start, middle, launch_tap, end = positions
                    wait = launch - beat
                    seconds_per_beat = 60 / timing.chart.bpm_at(beat)
                    duration = Fraction(1, 2) if timing.chart.bpm_at(beat) >= 120 else Fraction(1, 4)
                    if abs(time + float(wait) * seconds_per_beat - hit) > EPSILON or (
                        hit + float(duration) * seconds_per_beat > boundary + EPSILON
                    ):
                        break
                    k = i + j * 3
                    groups[k:k + 3] = [[_slide(start, end, shape, wait, duration, scale)],
                                       [_tap(middle)], [_tap(launch_tap)]]
                else:
                    yield Technique("umiyuri", tuple(beat for beat, _ in cluster)), groups


def technique_options(name, anchors, timing, boundary, scale):
    variants = _continuous if name == "continuous" else _umiyuri
    return islice(variants(anchors, timing, boundary, scale), 18)


def paired_slide_cells(beat, step=1, duration=SHORT_SLIDE):
    """Offer mirrored, opposing routes with staggered body travel."""
    shapes = (
        ((0, 2), (0, 3), (1, -3)),
        ((0, 2), (0, 3), (2, 2)),
        ((0, 2), (0, 3), (2, 3)),
        ((0, 2), (0, 3), (0, -3)),
    )
    waits = (Fraction(5, 6), Fraction(11, 12), Fraction(23, 24))
    for shape, rotation, mirror in product(shapes, range(4), (1, -1)):
        notes = []
        for i, ((head, route), wait) in enumerate(zip(shape, waits, strict=True)):
            for pad in (head, head + 4):
                start = (rotation + pad * mirror) % 8 + 1
                end = (rotation + (pad + route) * mirror) % 8 + 1
                notes.append(Slide(beat + Fraction(i * step, 3), start,
                                   (Path((Segment("-", end, length=duration),), wait * step),)))
        yield tuple(notes)


def preserve_surroundings(technique, anchors, filler, original, timing, scale):
    """Keep existing gestures outside the technique's active time."""
    technique_beats = set(technique.beats)
    first = next(i for i, (beat, _) in enumerate(anchors) if beat == technique.beats[0])
    shift = original[first][0]["ring_offset"] - filler[first][0]["ring_offset"]
    start = anchors[first][1]
    last_hit = max(seconds for beat, seconds in anchors if beat in technique_beats)
    last_slide = max(
        seconds + (slide["wait_ticks"] + slide["duration_ticks"]) * 60 / (scale * timing.chart.bpm_at(beat))
        for (beat, seconds), group in zip(anchors, filler, strict=True)
        if beat in technique_beats for slide in group if slide["kind"] == "slide"
    )
    end = max(last_hit + CONTACT, last_slide + SLIDE_HAND_RECOVERY)
    groups = []
    kept = False
    for (_, seconds), original_group, filler_group in zip(anchors, original, filler, strict=True):
        if seconds + CONTACT <= start or seconds >= end:
            groups.append(original_group)
            kept = True
        else:
            groups.append([
                {key: (value + shift) % 8 if key in {"ring_offset", "end_ring_offset"} else value
                 for key, value in gesture.items()}
                for gesture in filler_group
            ])
    return groups if kept else filler

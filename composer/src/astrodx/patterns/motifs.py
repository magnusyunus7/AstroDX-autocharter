"""Read short, rotation- and mirror-invariant motifs from the chart IR."""

import json
from dataclasses import dataclass
from itertools import groupby

from astrodx.chart.ir import GRID, Hold, Slide, Tap, Touch, valid_grand_v

BAR_TICKS = 4 * GRID
SIMPLE_SLIDES = {"-", "^", "v", "cw", "ccw", "V"}
MIRROR = {"cw": "ccw", "ccw": "cw"}
PATTERN_MEMORY_BARS = 10


def movement_signature(groups) -> str:
    """Compare normalized library movement independently of note flags."""
    return json.dumps([
        [{key: value for key, value in gesture.items() if key != "flags"} for gesture in group]
        for group in groups
    ], sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, order=True)
class Gesture:
    kind: str
    button: int
    duration: int = 0
    end: int = -1
    shape: str = ""
    wait: int = 0
    flags: str = ""
    segments: tuple[tuple[str, int, int], ...] = ()
    sensor_group: str = ""
    mid: int = -1

    @property
    def tail(self) -> int:
        return self.wait + self.duration

    def relative(self, origin: int, direction: int) -> "Gesture":
        start = (direction * (self.button - origin)) % 8
        if self.sensor_group == "C":
            start = 0
        elif direction == -1 and self.sensor_group in {"D", "E"}:
            start = (start + 1) % 8
        end = -1 if self.end < 0 else (direction * (self.end - origin)) % 8
        shape = self.shape if direction == 1 else MIRROR.get(self.shape, self.shape)
        segments = tuple((kind if direction == 1 else MIRROR.get(kind, kind),
                          (direction * (button - origin)) % 8, duration)
                         for kind, button, duration in self.segments)
        mid = -1 if self.mid < 0 else (direction * (self.mid - origin)) % 8
        return Gesture(self.kind, start, self.duration, end, shape, self.wait, self.flags,
                       segments, self.sensor_group, mid)

    def record(self) -> dict:
        item = {"kind": self.kind, "ring_offset": self.button}
        if self.sensor_group:
            item["sensor_group"] = self.sensor_group
        if self.flags:
            item["flags"] = self.flags
        if self.duration:
            item["duration_ticks"] = self.duration
        if self.kind == "slide":
            item.update({"end_ring_offset": self.end, "shape": self.shape, "wait_ticks": self.wait})
        if self.mid >= 0:
            item["mid_ring_offset"] = self.mid
        if self.segments:
            item["segments"] = [{"shape": shape, "end_ring_offset": end, "duration_ticks": duration or None}
                                for shape, end, duration in self.segments]
        return item


@dataclass(frozen=True)
class Motif:
    span_bars: int
    ticks: tuple[int, ...]
    gestures: tuple[tuple[Gesture, ...], ...]

    @property
    def family(self) -> str:
        if any(gesture.segments for group in self.gestures for gesture in group):
            return "festival-slide"
        if any(gesture.shape == "V" for group in self.gestures for gesture in group):
            return "turn-slide"
        types = {gesture.kind for group in self.gestures for gesture in group}
        if "slide" in types:
            return "slide"
        if "hold" in types:
            return "hold"
        if any(len(group) == 2 for group in self.gestures):
            return "pair"
        if len(self.ticks) >= 4:
            return "stream"
        return "tap"

    def record(self) -> list[list[dict]]:
        return [[gesture.record() for gesture in group] for group in self.gestures]


def _gesture(note) -> Gesture | None:
    if note.sub:
        return None
    if isinstance(note, Touch):
        group = note.sensor[0]
        button = int(note.sensor[1]) if group != "C" else 0
        return Gesture("touch", button, flags="f" * note.fw + "x" * note.ex, sensor_group=group)
    if not isinstance(note, (Tap, Hold, Slide)):
        return None
    flags = "b" * note.brk + "x" * note.ex
    if isinstance(note, Tap):
        return Gesture("tap", note.button, flags=flags) if not note.star else None
    if isinstance(note, Hold):
        return Gesture("hold", note.button, max(1, round(note.length * GRID)), flags=flags) if note.length > 0 else None
    if isinstance(note, Slide) and note.head == "star" and len(note.paths) == 1:
        path = note.paths[0]
        if len(path.segments) not in (1, 2) or path.wait < 0:
            return None
        previous = note.start
        segments = []
        for segment in path.segments:
            if segment.shape == "V" and (len(path.segments) != 1
                                          or not valid_grand_v(previous, segment.mid, segment.end)):
                return None
            if (segment.shape not in SIMPLE_SLIDES or segment.end == previous
                    or (segment.length is not None and segment.length <= 0)):
                return None
            duration = max(1, round(segment.length * GRID)) if segment.length is not None else 0
            segments.append((segment.shape, segment.end, duration))
            previous = segment.end
        shape, end, duration = segments[-1]
        if duration:
            return Gesture("slide", note.start, sum(leg[2] for leg in segments), end, shape,
                           round(path.wait * GRID), flags + "B" * path.brk,
                           tuple(segments) if len(segments) == 2 else (),
                           mid=path.segments[0].mid if shape == "V" else -1)
    return None


def _notes_by_bar(chart) -> dict:
    bars = {}
    for bar, notes in groupby(chart.notes, key=lambda note: note.beat // 4):
        bars[bar] = tuple(notes)
    return bars


def _extract(notes, first_bar: int, span: int) -> Motif | None:
    if not notes:
        return None
    origin_beat = first_bar * 4
    ticks, groups = [], []
    for beat, group in groupby(notes, key=lambda note: note.beat):
        tick = round((beat - origin_beat) * GRID)
        if tick < 0 or tick >= span * BAR_TICKS or (ticks and tick <= ticks[-1]):
            return None
        gestures = tuple(_gesture(note) for note in group)
        if len(gestures) > 2 or any(g is None for g in gestures):
            return None
        if len({(g.sensor_group, g.button) for g in gestures}) != len(gestures) or any(tick + g.tail > span * BAR_TICKS for g in gestures):
            return None
        ticks.append(tick)
        groups.append(gestures)
    if len(groups) > 24 * span or sum(bool(g.segments) for group in groups for g in group) > 1:
        return None
    first_directional_group = next((tuple(g for g in group if g.sensor_group != "C")
                                    for group in groups if any(g.sensor_group != "C" for g in group)),
                                   groups[0])
    origins = {button for g in first_directional_group
               for button in ((g.button - 1, g.button) if g.sensor_group in {"D", "E"} else (g.button,))}
    normal = min(
        tuple(tuple(sorted(g.relative(origin, direction) for g in gestures)) for gestures in groups)
        for origin in origins for direction in (-1, 1)
    )
    return Motif(span, tuple(ticks), normal)


def extract_motifs(chart):
    """Return (start bar, motif) pairs from occupied one- and two-bar windows."""
    bars = _notes_by_bar(chart)
    for bar, notes in bars.items():
        one = _extract(notes, bar, 1)
        if one is not None:
            yield bar, one
        if neighbor := bars.get(bar + 1):
            two = _extract(notes + neighbor, bar, 2)
            if two is not None:
                yield bar, two

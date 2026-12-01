"""Read short, rotation- and mirror-invariant motifs from the chart IR."""

from dataclasses import dataclass
from itertools import groupby

from astrodx.chart.ir import GRID, Hold, Slide, Tap

BAR_TICKS = 4 * GRID
SIMPLE_SLIDES = {"-", "^", "v", "cw", "ccw"}
MIRROR = {"cw": "ccw", "ccw": "cw"}


@dataclass(frozen=True, order=True)
class Gesture:
    kind: str
    button: int
    duration: int = 0
    end: int = -1
    shape: str = ""
    wait: int = 0
    flags: str = ""

    @property
    def tail(self) -> int:
        return self.wait + self.duration

    def relative(self, origin: int, direction: int) -> "Gesture":
        start = (direction * (self.button - origin)) % 8
        end = -1 if self.end < 0 else (direction * (self.end - origin)) % 8
        shape = self.shape if direction == 1 else MIRROR.get(self.shape, self.shape)
        return Gesture(self.kind, start, self.duration, end, shape, self.wait, self.flags)

    def record(self) -> dict:
        item = {"kind": self.kind, "ring_offset": self.button}
        if self.flags:
            item["flags"] = self.flags
        if self.duration:
            item["duration_ticks"] = self.duration
        if self.kind == "slide":
            item.update({"end_ring_offset": self.end, "shape": self.shape, "wait_ticks": self.wait})
        return item


@dataclass(frozen=True)
class Motif:
    span_bars: int
    ticks: tuple[int, ...]
    gestures: tuple[tuple[Gesture, ...], ...]

    @property
    def family(self) -> str:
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
    if note.sub or not isinstance(note, (Tap, Hold, Slide)):
        return None
    flags = "b" * note.brk + "x" * note.ex
    if isinstance(note, Tap):
        return Gesture("tap", note.button, flags=flags) if not note.star else None
    if isinstance(note, Hold):
        return Gesture("hold", note.button, max(1, round(note.length * GRID)), flags=flags) if note.length > 0 else None
    if isinstance(note, Slide) and note.head == "star" and len(note.paths) == 1:
        path = note.paths[0]
        if len(path.segments) != 1 or path.wait < 0:
            return None
        segment = path.segments[0]
        if segment.length and segment.length > 0 and segment.shape in SIMPLE_SLIDES and segment.end != note.start:
            return Gesture("slide", note.start, max(1, round(segment.length * GRID)), segment.end,
                           segment.shape, round(path.wait * GRID), flags + "B" * path.brk)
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
        if len({g.button for g in gestures}) != len(gestures) or any(tick + g.tail > span * BAR_TICKS for g in gestures):
            return None
        ticks.append(tick)
        groups.append(gestures)
    if len(groups) > 24 * span:
        return None
    normal = min(
        tuple(tuple(sorted(g.relative(origin.button, direction) for g in gestures)) for gestures in groups)
        for origin in groups[0] for direction in (-1, 1)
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

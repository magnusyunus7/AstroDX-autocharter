"""Move, rotate, and mirror whole notes, so a phrase can be reused elsewhere in a chart."""

from dataclasses import replace
from fractions import Fraction

from astrodx.chart.ir import Hold, Slide, Tap, Touch, TouchHold

# Left-right mirror: button b faces 9 - b, so turning directions swap.
MIRROR_SHAPES = {"cw": "ccw", "ccw": "cw", "p": "q", "q": "p", "pp": "qq", "qq": "pp", "s": "z", "z": "s"}


def _button(button, rotation, mirror):
    if mirror:
        button = 9 - button
    return (button - 1 + rotation) % 8 + 1


def _sensor(sensor, rotation, mirror):
    if sensor == "C":
        return sensor
    group, index = sensor[0], int(sensor[1:])
    if group in "AB":
        return f"{group}{_button(index, rotation, mirror)}"
    # D1 and E1 sit between buttons 8 and 1, so their mirror image keeps the index 1.
    if mirror:
        index = (9 - index) % 8 + 1
    return f"{group}{(index - 1 + rotation) % 8 + 1}"


def transform_note(note, *, rotation: int = 0, mirror: bool = False, shift: Fraction = Fraction(0)):
    """The same note `shift` beats later, rotated clockwise by `rotation` buttons after an optional mirror."""
    beat = note.beat + shift
    if isinstance(note, (Tap, Hold)):
        return replace(note, beat=beat, button=_button(note.button, rotation, mirror))
    if isinstance(note, (Touch, TouchHold)):
        return replace(note, beat=beat, sensor=_sensor(note.sensor, rotation, mirror))
    if isinstance(note, Slide):
        paths = []
        for path in note.paths:
            segments = tuple(
                replace(segment, shape=MIRROR_SHAPES.get(segment.shape, segment.shape) if mirror else segment.shape,
                        end=_button(segment.end, rotation, mirror),
                        mid=None if segment.mid is None else _button(segment.mid, rotation, mirror))
                for segment in path.segments
            )
            paths.append(replace(path, segments=segments))
        return replace(note, beat=beat, start=_button(note.start, rotation, mirror), paths=tuple(paths))
    raise TypeError(f"unsupported note {type(note).__name__}")


def transform_notes(notes, **kwargs):
    return [transform_note(note, **kwargs) for note in notes]


def scale_note(note, factor: Fraction):
    """The same note with every time and length multiplied by `factor` (beats from zero).

    A phrase charted at half our tempo, scaled by 2, keeps its timing in seconds."""
    beat = note.beat * factor
    if isinstance(note, (Tap, Touch)):
        return replace(note, beat=beat)
    if isinstance(note, (Hold, TouchHold)):
        return replace(note, beat=beat, length=note.length * factor)
    if isinstance(note, Slide):
        paths = tuple(replace(path, wait=path.wait * factor,
                              segments=tuple(replace(segment, length=None if segment.length is None
                                                     else segment.length * factor)
                                             for segment in path.segments))
                      for path in note.paths)
        return replace(note, beat=beat, paths=paths)
    raise TypeError(f"unsupported note {type(note).__name__}")

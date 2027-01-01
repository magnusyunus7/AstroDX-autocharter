"""Choose the route of an added slide the way authored charts do.

Weights measured on 50,989 simple slides of 1,191 authored charts (levels 13 to 14.9, one- and two-bar
patterns). What tells most about a charter's route is how common it is and the slide before it: 55% repeat or
mirror that one, where chance gives 18%. Hits at the launch and the landing sit on the side the star does not
sweep. Where the run of taps before the star was heading makes no difference.
"""

from bisect import bisect_left, bisect_right
from fractions import Fraction
from math import log
from random import Random

from astrodx.chart.ir import Hold, Slide, Tap

MIRRORED = {"cw": "ccw", "ccw": "cw", "-": "-", "^": "^"}
# (buttons clockwise, shape): share of slides, for travel up to half a beat and from one beat on.
SHORT_ROUTES = {(3, "-"): 15.5, (-3, "-"): 15.5, (4, "-"): 30, (2, "-"): 6.5, (-2, "-"): 6.5, (3, "cw"): 6.5,
                (-3, "ccw"): 6.5, (3, "^"): 2.5, (-3, "^"): 2.5, (2, "cw"): 1.2, (-2, "ccw"): 1.2}
LONG_ROUTES = {(3, "cw"): 8, (-3, "ccw"): 8, (4, "cw"): 7.5, (-4, "ccw"): 7.5, (5, "cw"): 5, (-5, "ccw"): 5,
               (3, "-"): 4, (-3, "-"): 4, (3, "^"): 3.5, (-3, "^"): 3.5, (4, "-"): 6}
ANSWER_BEATS = 2                   # a slide answers another whose star is this close
SAME, MIRROR, OTHER = 2.7, 4.0, 0.45
THIRTY_SECOND = Fraction(1, 8)     # beats


def _signed(step):
    return (step + 3) % 8 - 3      # -3 to 4


def route_of(slide):
    """(buttons clockwise, shape) of a slide with one plain segment, or None."""
    segments = slide.paths[0].segments if slide.paths else ()
    if len(segments) != 1 or segments[0].shape not in MIRRORED:
        return None
    step, shape = (segments[0].end - slide.start) % 8, segments[0].shape
    return (step if shape == "cw" else step - 8 if shape == "ccw" else _signed(step)), shape


def _mirror(route):
    step, shape = route
    return (4 if step == 4 and shape == "-" else -step), MIRRORED[shape]


def _side(start, route, button):
    """Where a button lies: "end", "swept" (between start and end along the star's way), "far", or None."""
    step, shape = route
    if (button - start - step) % 8 == 0:
        return "end"
    if button == start or (shape == "-" and step == 4):
        return None
    along = (button - start) % 8 if step > 0 else (start - button) % 8
    return "swept" if along < abs(step) else "far"


def _buttons(notes, low, high):
    return [note.start if isinstance(note, Slide) else note.button for note in notes
            if isinstance(note, (Tap, Hold, Slide)) and low <= note.beat <= high]


def ranked_routes(beat, start, wait, travel, others):
    """Routes for a star on `start` at `beat`, best first. The draw is fixed by the beat and the button."""
    draw = Random(f"{beat} {start}")
    launch, landing = beat + wait, beat + wait + travel
    answers = [(route, abs(note.beat - beat)) for note in others
               if isinstance(note, Slide) and 0 < abs(note.beat - beat) <= ANSWER_BEATS
               and (route := route_of(note)) is not None]
    nearest = min((gap for _, gap in answers), default=None)
    answers = [route for route, gap in answers if gap == nearest]
    at_launch = _buttons(others, launch, launch)
    at_landing = _buttons(others, landing - THIRTY_SECOND, landing + THIRTY_SECOND)
    soon = min((note.beat for note in others if isinstance(note, (Tap, Hold, Slide))
                and landing + THIRTY_SECOND < note.beat <= landing + Fraction(1, 2)), default=None)
    following = _buttons(others, soon, soon) if soon is not None else []
    ranked = []
    for route, share in (SHORT_ROUTES if travel <= Fraction(1, 2) else LONG_ROUTES).items():
        weight = share
        for other in answers:
            weight *= MIRROR if _mirror(other) == route else SAME if other == route else OTHER
        for button in at_launch:
            weight *= {"swept": 0.3, "end": 0.75, "far": 1.4}.get(_side(start, route, button), 1)
        for button in at_landing:
            weight *= {"swept": 0.2, "end": 0.01, "far": 1.7}.get(_side(start, route, button), 1)
        for button in following:
            weight *= {0: 0.35, 2: 1.3}.get(abs(_signed(button - start - route[0])), 1)
        # The largest log weight plus Gumbel noise draws each route in proportion to its weight.
        ranked.append((log(weight) - log(-log(draw.uniform(1e-9, 1 - 1e-9))), route))
    return [route for _, route in sorted(ranked, reverse=True)]


def star_preference(beat, landing, hits):
    """How well a slide fits here: stars sit on beats, and most slides end between two hits."""
    score = 1.25 if beat.denominator == 1 else 1.0
    return score * 0.5 if any(abs(hit - landing) <= THIRTY_SECOND for hit in hits) else score


def group_preference(beat, stars):
    """Slides come in groups of two to four, a beat or two apart. `beat` and the sorted `stars` are floats."""
    near = stars[bisect_left(stars, beat - 4.001):bisect_right(stars, beat + 4.001)]
    score = 1.4 if any(abs(abs(star - beat) - gap) < 0.001 for star in near for gap in (1, 2)) else 1.0
    return score * 0.7 if len(near) >= 4 else score

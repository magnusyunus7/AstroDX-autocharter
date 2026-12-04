"""Approximate hand reach and slide coverage on the Simai touch surface."""

from collections import defaultdict
from functools import lru_cache
from math import cos, dist, pi, sin

from astrodx.chart.ir import SENSORS

# Fractions of the playfield radius. These approximate sensor regions and give
# a slide hand clearance around the path, including shared ring contacts.
RADII = {"A": 0.92, "B": 0.58, "D": 0.94, "E": 0.76}
CLEARANCE = 0.29
SAMPLES = 40


def _point(index, radius=1):
    angle = (index + 0.5) * pi / 4
    return radius * sin(angle), -radius * cos(angle)


@lru_cache(maxsize=None)
def point(button, sensor=None):
    if sensor == "C":
        return 0.0, 0.0
    if sensor is None:
        return _point(button)
    return _point(int(sensor[1]) - 1 - (0.5 if sensor[0] in {"D", "E"} else 0),
                  RADII[sensor[0]])


def _straight(a, b, progress):
    return tuple(start + progress * (end - start) for start, end in zip(a, b))


def _slide_point(shape, source, target, progress):
    clockwise = (target - source) % 8
    if shape in {"cw", "ccw", "^"}:
        span = clockwise if shape == "cw" or (shape == "^" and clockwise < 4) else clockwise - 8
        return _point(source + span * progress)
    if shape == "v":
        endpoint = source if progress < 0.5 else target
        return _point(endpoint, abs(1 - 2 * progress))
    return _straight(_point(source), _point(target), progress)


@lru_cache(maxsize=None)
def slide_touch_ranges(shape, source, target):
    """Return the part of a swipe that can splash each sensor it crosses."""
    hits = defaultdict(list)
    sensors = [(sensor, point(0, sensor)) for sensor in SENSORS]
    for index in range(SAMPLES + 1):
        progress = index / SAMPLES
        location = _slide_point(shape, source, target, progress)
        for sensor, position in sensors:
            if dist(location, position) <= CLEARANCE:
                hits[sensor].append(progress)
    margin = 1 / SAMPLES
    return tuple((sensor, max(0, min(times) - margin), min(1, max(times) + margin))
                 for sensor, times in hits.items())

"""Allow short tap repeats and limit longer runs to clear rhythmic accents."""

from collections import deque
from fractions import Fraction
from itertools import groupby

from astrodx.chart.ir import Tap

MIN_ACCENTED_RUN = 4
MAX_RUN = 6


def tap_groups(notes):
    start = 0
    for _, group in groupby(notes, key=lambda note: note.beat):
        stop = start + sum(1 for _ in group)
        yield start, stop
        start = stop


def tap_history(notes):
    """Keep only the recent single taps that can extend the next run."""
    notes = notes[-2 * MAX_RUN:]
    recent = deque(maxlen=2 * MAX_RUN)
    for start, stop in tap_groups(notes):
        if stop - start == 1 and isinstance(notes[start], Tap):
            recent.append(notes[start])
        else:
            recent.clear()
    return recent


def repeat_allowed(tap, recent, accented_beats):
    """One intervening tap is allowed within a repeated-lane run."""
    chain = [tap.beat]
    skipped = False
    for earlier in reversed(recent):
        if chain[-1] - earlier.beat > 1:
            break
        if earlier.button != tap.button:
            if skipped:
                break
            skipped = True
            continue
        chain.append(earlier.beat)
        skipped = False
        if len(chain) > MAX_RUN:
            return False
    if len(chain) < MIN_ACCENTED_RUN:
        return True
    newest = chain[:MIN_ACCENTED_RUN]
    steps = [a - b for a, b in zip(newest, newest[1:])]
    return max(steps) - min(steps) <= Fraction(1, 12) and all(beat in accented_beats for beat in newest)

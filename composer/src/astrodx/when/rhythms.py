"""Whole two-bar rhythms of authored charts: where a phrase runs, where it breathes, which beats it leaves empty.

Choosing the best-ranked positions one by one puts a hit on nearly every beat. Authored charts leave the beat
itself bare about one time in six: a run, then nothing, then a hit off the beat. So rhythms are taken whole."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

UNIT_BARS = 2
BAR_BEATS = 4
LIBRARY_BEAT = 192              # ticks per beat in the motif library
FEELS = (4, 3)                  # places per beat: straight sixteenths, triplets
LEVEL_BELOW, LEVEL_ABOVE = 0.6, 0.3
# What a rhythm is worth: how well its hits sit on the attacks (a correlation, at most 1), how close it comes to
# the hits the bars ask for, how common it is among charts, how much of it the phrase has played already, and
# whether the phrase ends in a breath, plus its own shape.
COUNT_COST = 4.0
BAR_COUNT_COST = 0.3            # the same for each bar of a pair, which may lean on one another
UNEVEN = 2.5                    # bars whose hits differ by more than this factor do not share a rhythm
COMMON_REWARD = 0.03
REPEAT_REWARD = 0.2
BREATH_REWARD = 0.25
# In real charts of 13+ and 14 a beat has no hit on itself in 16% of cases, in the usual bar of 6 to 8 hits.
BARE_SHARE, BARE_REWARD = 0.2, 0.7
# All eight beats alike is a wall: 4% of two-bar rhythms, never more than one in five at any number of hits.
WALL_COST = 0.3
# Neighbouring sixteenths (or triplets) for each hit, by hits per bar. More than that is a burst out of nowhere.
RUN_HITS = (5.0, 7.0, 9.0, 11.0, 13.0, 15.0)
RUN_PAIRS = (0.04, 0.14, 0.32, 0.58, 0.74, 0.93)
BURST_COST = 0.03


@dataclass(frozen=True)
class Rhythms:
    """Per feel (places per beat): one row of hits per distinct rhythm of two bars, and the log of its uses."""
    hits: dict
    common: dict


def load_rhythms(library: Path, level: float) -> Rhythms:
    """The rhythms of charts near `level`, those that keep to sixteenths or to triplets."""
    connection = sqlite3.connect(library.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT m.rhythm, COUNT(DISTINCT o.song_key) FROM motif m JOIN occurrence o ON o.motif_id = m.id"
            " WHERE m.bars = ? AND o.level BETWEEN ? AND ? GROUP BY m.rhythm",
            (UNIT_BARS, level - LEVEL_BELOW, level + LEVEL_ABOVE)).fetchall()
    finally:
        connection.close()
    hits, common = {}, {}
    for places in FEELS:
        step = LIBRARY_BEAT // places
        found = [(np.frombuffer(blob, dtype="<u2") // step, songs) for blob, songs in rows
                 if not (np.frombuffer(blob, dtype="<u2") % step).any()]
        table = np.zeros((len(found), UNIT_BARS * BAR_BEATS * places), dtype=bool)
        for row, (at, _) in enumerate(found):
            table[row, at] = True
        hits[places] = table
        common[places] = np.log(np.array([songs for _, songs in found], dtype=float))
    return Rhythms(hits, common)


def _one_bar(table, common):
    """The single bars that two-bar rhythms are made of."""
    half = table.shape[1] // 2
    rows = np.concatenate([table[:, :half], table[:, half:]])
    bars, at = np.unique(rows, axis=0, return_inverse=True)
    return bars, np.log(np.bincount(at.ravel(), weights=np.exp(np.concatenate([common, common]))))


def _shape_reward(table, feel, bars):
    """How a rhythm is built, whatever the music: bare beats and breaths for it, walls and stray bursts against."""
    beats = table.reshape(len(table), -1, feel)
    bare = (~beats[:, :, 0]).mean(axis=1)
    wall = (beats == beats[:, :1]).all(axis=(1, 2))
    count = table.sum(axis=1)
    pairs = (table[:, 1:] & table[:, :-1]).sum(axis=1)
    burst = np.maximum(0, pairs - 2 - count * np.interp(count / bars, RUN_HITS, RUN_PAIRS))
    return BARE_REWARD * np.minimum(bare, BARE_SHARE) - WALL_COST * wall - BURST_COST * burst


def _fit(table, attacks, open_places):
    """Correlation of each rhythm's hits with the attacks over the places that may be hit."""
    hits = table & open_places
    count = hits.sum(axis=1)
    total = int(open_places.sum())
    strength = np.where(open_places, attacks, 0.0)
    mean = strength.sum() / max(1, total)
    spread = np.sqrt(np.where(open_places, (attacks - mean) ** 2, 0.0).sum())
    within = np.sqrt(np.maximum(1e-9, count * (1 - count / max(1, total))))
    return (hits @ strength - count * mean) / (within * max(spread, 1e-9)), count


def _units(budgets, feels, phrases):
    """Pairs of bars from the start of each phrase, as (first bar, bars, ends its phrase).

    Bars of one pair that ask for very different numbers of hits, or differ in feel, stand alone."""
    bar = 0
    while bar < len(budgets):
        last = bar + 1 == len(budgets) or phrases[bar + 1] != phrases[bar]
        if last:
            yield bar, 1, True
            bar += 1
            continue
        end = bar + 2 == len(budgets) or phrases[bar + 2] != phrases[bar]
        low, high = sorted(budgets[bar:bar + 2])
        if feels[bar] == feels[bar + 1] and (high < 0.5 or low > high / UNEVEN):
            yield bar, 2, end
        else:
            yield bar, 1, False
            yield bar + 1, 1, end
        bar += 2


def choose_rhythms(rhythms, feels, attacks, open_places, budgets, phrases):
    """Hits of every bar as rows of places, or None for a bar that no rhythm suits.

    For each bar: its feel (places per beat), the strength of the attacks at its places, which places may be hit,
    the hits it should get, and its phrase. Two bars of a phrase share one authored rhythm."""
    chosen = [None] * len(budgets)
    singles, played = {}, []
    for bar, span, ends in _units(budgets, feels, phrases):
        if bar and phrases[bar] != phrases[bar - 1]:
            played = []
        feel = feels[bar]
        half = BAR_BEATS * feel
        want = np.asarray(budgets[bar:bar + span], dtype=float)
        if want.sum() < 0.5:
            for offset in range(span):
                chosen[bar + offset] = np.zeros(half, dtype=bool)
            continue
        table, common = rhythms.hits[feel], rhythms.common[feel]
        places = np.concatenate(open_places[bar:bar + span])
        if not len(table) or not places.any():
            continue
        if span == 1:
            if feel not in singles:
                singles[feel] = _one_bar(table, common)
            table, common = singles[feel]
        fit, count = _fit(table, np.concatenate(attacks[bar:bar + span]), places)
        score = fit - COUNT_COST * np.log(np.maximum(count, 0.5) / want.sum()) ** 2 + COMMON_REWARD * common
        if span == 2:
            each = (table & places).reshape(len(table), 2, half).sum(axis=2)
            score -= BAR_COUNT_COST * (np.log(np.maximum(each, 0.5) / np.maximum(want, 0.5)) ** 2).sum(axis=1)
        score += _shape_reward(table, feel, span)
        before = next((row for row in reversed(played) if len(row) == table.shape[1]), None)
        if before is not None:
            score += REPEAT_REWARD * (table & before).sum(axis=1) / np.maximum(1, (table | before).sum(axis=1))
        if ends:
            score += BREATH_REWARD * ~table[:, -feel:].any(axis=1)
        best = table[int(np.argmax(score))]
        played.append(best)
        for offset in range(span):
            chosen[bar + offset] = best[offset * half:(offset + 1) * half] & open_places[bar + offset]
    return chosen

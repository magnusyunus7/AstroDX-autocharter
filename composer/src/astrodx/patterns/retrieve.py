"""Fit relative motifs to a WHEN plan while retaining all timing anchors."""

import json
import math
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from astrodx.chart.ir import GRID
from astrodx.dataset.audit import _title_key

from .library import LIBRARY_VERSION
from .motifs import BAR_TICKS
from .starter import StarterPatterns

LEVEL_RADIUS = 1.0
LEVEL_ABOVE = 0.3      # patterns from harder charts make the level harder: at most this far above
MAX_MEAN_SHIFT = 0.20
MAX_SINGLE_SHIFT = 0.60
HALF_TIME_BPM = 90
MOTIF_MMAP_BYTES = 512 * 1024 * 1024


class Retrieval:
    def __init__(self, connection, level: float, excluded, festival):
        self.connection = connection
        self.level = level
        self.festival = festival
        self.excluded = tuple(sorted({_title_key(name) for name in excluded if name.strip()}))
        self.index = {}
        restriction = " AND song_key NOT IN (" + ",".join("?" for _ in self.excluded) + ")"
        self.restriction = restriction if self.excluded else ""

    def _candidates(self, span: int, count: int):
        key = (span, count)
        if key not in self.index:
            sql = (
                "SELECT m.id, m.family, m.rhythm, MIN(ABS(o.level - ?)), COUNT(DISTINCT o.song_key)"
                " FROM motif m JOIN occurrence o ON o.motif_id = m.id"
                " WHERE m.bars = ? AND m.moments = ? AND o.level BETWEEN ? AND ?"
                + ("" if self.festival else " AND m.family NOT IN ('festival-slide', 'continuous-slide')")
                + self.restriction + " GROUP BY m.id"
            )
            bindings = (self.level, span, count, self.level - LEVEL_RADIUS, self.level + LEVEL_ABOVE, *self.excluded)
            rows = self.connection.execute(sql, bindings).fetchall()
            rhythms = np.empty((0, count), dtype=np.int16)
            if rows:
                rhythms = np.stack([np.frombuffer(row[2], dtype="<u2") for row in rows]).astype(np.int16)
            self.index[key] = ([tuple(row[i] for i in (0, 1, 3, 4)) for row in rows], rhythms)
        return self.index[key]

    def _example(self, identifier):
        sql = (
            "SELECT title, level FROM occurrence WHERE motif_id = ? AND level BETWEEN ? AND ?"
            + self.restriction + " ORDER BY ABS(level - ?), frequency DESC, song_key LIMIT 1"
        )
        return self.connection.execute(
            sql, (identifier, self.level - LEVEL_RADIUS, self.level + LEVEL_ABOVE, *self.excluded, self.level)
        ).fetchone()

    def find(self, span: int, target_ticks: tuple[int, ...], top: int) -> list[dict]:
        if len(target_ticks) > 24 * span:
            return []
        candidates, rhythms = self._candidates(span, len(target_ticks))
        if not candidates:
            return []
        difference = np.abs(rhythms - np.asarray(target_ticks))
        means = difference.mean(axis=1) / GRID
        peaks = difference.max(axis=1) / GRID
        feasible = np.flatnonzero((means <= MAX_MEAN_SHIFT) & (peaks <= MAX_SINGLE_SHIFT))
        order = sorted(feasible, key=lambda i: (means[i], candidates[i][2], peaks[i], -candidates[i][3], candidates[i][0]))
        results = []
        festival = []
        quota = min(3, top - 1) if self.festival else 0
        reserved = {"slide": min(4, top // 4)}
        if top >= 8 and self.level >= 12 and any(candidates[i][1] == "turn-slide" for i in order):
            reserved["turn-slide"] = 1
        if top >= 8 and any(candidates[i][1] == "hold" for i in order):
            reserved["hold"] = 1
        by_family = {family: [] for family in reserved}
        for index in order:
            identifier, family, _, supporting_songs = candidates[index]
            is_festival = family == "festival-slide"
            if is_festival:
                if len(festival) >= quota:
                    continue
            elif len(results) >= top and len(by_family.get(family, ())) >= reserved.get(family, 0):
                continue
            payload, = self.connection.execute("SELECT gestures FROM motif WHERE id = ?", (identifier,)).fetchone()
            gestures = json.loads(payload)
            if not fits_window(gestures, target_ticks, span):
                continue
            title, level = self._example(identifier)
            item = {
                "motif_id": identifier, "family": family,
                "mean_shift_beats": round(float(means[index]), 5),
                "max_shift_beats": round(float(peaks[index]), 5),
                "supporting_songs": supporting_songs, "example_source": {"title": title, "level": level},
                "source_pattern_ticks": rhythms[index].tolist(), "gestures_by_anchor": gestures,
            }
            if is_festival:
                festival.append(item)
            else:
                if len(results) < top:
                    results.append(item)
                if family in reserved and len(by_family[family]) < reserved[family]:
                    by_family[family].append(item)
            if len(results) == top and len(festival) == quota and all(
                len(by_family[family]) == count for family, count in reserved.items()
            ):
                break
        if not results:
            return []
        # Preserve the strongest match and a few rhythm-compatible slide options.
        capacity = top - len(festival)
        shortlist = results[:capacity]
        for family, options in by_family.items():
            missing = max(0, len(options) - sum(item["family"] == family for item in shortlist))
            if not missing:
                continue
            available = [item for item in options if item not in shortlist][:missing]
            replaceable = [i for i in reversed(range(1, len(shortlist))) if shortlist[i]["family"] not in reserved]
            for index, item in zip(replaceable, available):
                shortlist.pop(index)
                shortlist.append(item)
        return shortlist + festival


def fits_window(gestures, ticks, span: int) -> bool:
    """Check that moving the starts keeps durations inside the target and preserves stationary holds."""
    if len(gestures) != len(ticks):
        return False
    holds = {}
    for tick, group in zip(ticks, gestures):
        for gesture in group:
            contact = (gesture.get("sensor_group"), gesture["ring_offset"])
            duration = gesture.get("duration_ticks", 0)
            wait = gesture.get("wait_ticks", 0)
            previous_release = holds.get(contact)
            if (tick < 0 or (previous_release is not None and tick <= previous_release)
                    or tick + duration + wait > span * BAR_TICKS):
                return False
            if gesture["kind"] == "hold":
                holds[contact] = tick + duration
    return True


def _group_plan(plan):
    if plan.get("schema_version") != 1:
        raise ValueError("expected a version 1 WHEN timing plan")
    scale = plan["ticks_per_beat"]
    if not isinstance(scale, int) or isinstance(scale, bool) or scale <= 0:
        raise ValueError("invalid WHEN beat resolution")
    bars = defaultdict(list)
    for entry in plan["bar_budgets"]:
        bar = entry["bar"]
        if not isinstance(bar, int) or isinstance(bar, bool) or bar < 0:
            raise ValueError("WHEN bar indices must be nonnegative integers")
        bars[bar]
    last_tick, last_time = -1, -1.0
    for moment in plan["moments"]:
        tick, seconds = moment["beat_tick"], moment["seconds"]
        if (not isinstance(tick, int) or isinstance(tick, bool) or tick <= last_tick
                or not math.isfinite(seconds) or seconds <= last_time or seconds < 0):
            raise ValueError("WHEN moments must increase in both chart ticks and audio seconds")
        bar = tick // (4 * scale)
        anchor = {"beat_tick": tick, "seconds": seconds}
        if "phrase" in moment:
            anchor["phrase"] = moment["phrase"]
        bars[bar].append(anchor)
        last_tick, last_time = tick, seconds
    return scale, bars


def _half_time_motifs(lookup, offsets, top):
    """Fit two donor bars into a slow chart bar without moving the chart's hits."""
    for motif in lookup.find(2, tuple(2 * tick for tick in offsets), top):
        groups = []
        for group in motif["gestures_by_anchor"]:
            scaled = []
            for gesture in group:
                item = gesture.copy()
                if "wait_ticks" in item:
                    item["wait_ticks"] = item["wait_ticks"] // 2
                if "duration_ticks" in item:
                    item["duration_ticks"] = max(1, item["duration_ticks"] // 2)
                if item.get("segments"):
                    item["segments"] = [
                        {**part, "duration_ticks": max(1, part["duration_ticks"] // 2)}
                        if part["duration_ticks"] is not None else part.copy() for part in item["segments"]
                    ]
                    item["duration_ticks"] = sum(part["duration_ticks"] or 0 for part in item["segments"])
                scaled.append(item)
            groups.append(scaled)
        if fits_window(groups, offsets, 1):
            yield {
                **motif, "gestures_by_anchor": groups, "source_bars_per_target_bar": 2,
                "source_pattern_ticks": [tick / 2 for tick in motif["source_pattern_ticks"]],
                "mean_shift_beats": motif["mean_shift_beats"] / 2,
                "max_shift_beats": motif["max_shift_beats"] / 2,
            }


def _has_playable_touch_passage(motifs):
    return any(motif["playable_on_its_own"] and sum(
        gesture["kind"] == "touch" for group in motif["gestures_by_anchor"] for gesture in group
    ) >= 4 for motif in motifs)


def _playable_slide(motif):
    return motif.get("playable_on_its_own", False) and any(
        gesture["kind"] == "slide" for group in motif["gestures_by_anchor"] for gesture in group
    )


def _join_slide_options(left, right, offsets, anchors, anchor_scale, check_window):
    """Join independently playable bars and verify hand movement across their boundary."""
    special = {"festival-slide", "continuous-slide"}
    left = [motif for motif in left if motif["family"] not in special and _playable_slide(motif)][:3]
    right = [motif for motif in right if motif["family"] not in special and _playable_slide(motif)][:3]
    options = []
    for first, second in product(left, right):
        groups = first["gestures_by_anchor"] + second["gestures_by_anchor"]
        if not fits_window(groups, offsets, 2):
            continue
        first_share = len(first["gestures_by_anchor"]) / len(groups)
        first_source, second_source = first["example_source"], second["example_source"]
        sources = [first["motif_id"], second["motif_id"]]
        motif = {
            "motif_id": f"joined/{sources[0]}/{sources[1]}",
            "family": "slide",
            "joined_from": sources,
            "mean_shift_beats": (first_share * first["mean_shift_beats"]
                                 + (1 - first_share) * second["mean_shift_beats"]),
            "max_shift_beats": max(first["max_shift_beats"], second["max_shift_beats"]),
            "supporting_songs": min(first["supporting_songs"], second["supporting_songs"]),
            "example_source": {
                "title": f'{first_source["title"]} + {second_source["title"]}',
                "level": (first_source["level"] + second_source["level"]) / 2,
            },
            "source_pattern_ticks": first["source_pattern_ticks"] + [
                tick + BAR_TICKS for tick in second["source_pattern_ticks"]
            ],
            "gestures_by_anchor": groups,
        }
        if check_window([motif], anchors, anchor_scale):
            options.append(motif)
            if len(options) == 3:
                break
    return options


def _pair_on_grid(phrase_grid, bar):
    """Whether a two-bar window may start at `bar`: on an even bar of its phrase, not across a phrase line."""
    if not phrase_grid:
        return True
    lines = phrase_grid[0]
    line = max((value for value in lines if value <= bar), default=0)
    return (bar - line) % 2 == 0 and bar + 1 not in lines


def retrieve(database: Path | None, plan: dict, excluded=(), top: int = 3, *, festival=False, tempo=(), check_window=None,
             phrase_grid=None) -> dict:
    """Motif windows over the plan's bars. With `phrase_grid` (phrase lines, section starts) two-bar windows keep
    to the phrases, so a pattern never changes in the middle of a two-bar group."""
    level = float(plan["level"])
    if not math.isfinite(level) or level <= 0:
        raise ValueError("expected a positive finite WHEN difficulty")
    if database is not None and not database.is_file():
        raise ValueError("motif library file does not exist")
    if database is None and festival:
        raise ValueError("festival slides require a festival motif library")
    input_scale, bars = _group_plan(plan)
    if not bars:
        raise ValueError("WHEN plan has no bars")
    windows, counts, selected_families = [], Counter(), Counter()
    starts = sorted(bars)
    tempo_beats = [beat for beat, _ in tempo]
    tempo_switch_ticks = [
        beat * input_scale for (_, previous), (beat, bpm) in zip(tempo, tempo[1:])
        if not math.isclose(previous, bpm, rel_tol=1e-6)
    ]
    connection = None if database is None else sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if connection is None:
            lookup = StarterPatterns(level)
        else:
            # Reuse the OS file cache while scanning large read-only motif libraries.
            connection.execute(f"PRAGMA mmap_size = {MOTIF_MMAP_BYTES}")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (1, 2, 3, 4, LIBRARY_VERSION):
                raise ValueError("unsupported motif library version")
            if festival and version < 3:
                raise ValueError("festival slides require rebuilding the motif library")
            lookup = Retrieval(connection, level, [str(plan.get("source", "")), *excluded], festival)
        i = 0
        queued = None
        while i < len(starts):
            bar = starts[i]
            anchors = bars[bar]
            picks, queued = queued or [], None
            span = 1
            checked = bool(picks) and check_window is not None
            if anchors and not picks:
                offsets = tuple(round(Fraction(x["beat_tick"] - bar * 4 * input_scale, input_scale) * GRID)
                                for x in anchors)
                tempo_index = bisect_right(tempo_beats, bar * 4) - 1
                if (tempo_index >= 0 and tempo[tempo_index][1] < HALF_TIME_BPM
                        and (tempo_index + 1 == len(tempo) or tempo_beats[tempo_index + 1] >= (bar + 1) * 4)):
                    faster = list(_half_time_motifs(lookup, offsets, (top + 1) // 2))
                    if faster:
                        remaining = top - len(faster)
                        picks = (lookup.find(1, offsets, remaining) if remaining else []) + faster
                if (not picks and i + 1 < len(starts) and starts[i + 1] == bar + 1 and bars[bar + 1]
                        and _pair_on_grid(phrase_grid, bar)):
                    upcoming = bars[bar + 1]
                    left_active = anchors[-1].get("phrase", "active") == "active"
                    right_active = upcoming[0].get("phrase", "active") == "active"
                    separates_tempos = any(
                        anchors[-1]["beat_tick"] < tick <= upcoming[0]["beat_tick"]
                        for tick in tempo_switch_ticks
                    )
                    next_anchors = anchors + upcoming
                    combined_offsets = tuple(round(Fraction(x["beat_tick"] - bar * 4 * input_scale, input_scale) * GRID)
                                             for x in next_anchors)
                    longer = lookup.find(2, combined_offsets, top)
                    if longer and (left_active != right_active or separates_tempos):
                        left = lookup.find(1, offsets, top)
                        right_offsets = tuple(offset - BAR_TICKS for offset in combined_offsets[len(anchors):])
                        right = lookup.find(1, right_offsets, top)
                        if left and right:
                            if check_window is not None:
                                check_window(left, anchors, input_scale)
                                check_window(right, upcoming, input_scale)
                            if check_window is None or all(
                                any(motif.get("playable_on_its_own", False) for motif in side) for side in (left, right)
                            ):
                                # Split this pair in place so later two-bar
                                # windows keep their original alignment.
                                picks, queued = left, right
                                checked = check_window is not None
                    if longer and not picks:
                        checked = check_window is not None
                        if checked:
                            has_sustain = check_window(longer, next_anchors, input_scale)
                            has_touch_passage = _has_playable_touch_passage(longer)
                            if (level >= 13 and not has_touch_passage and not any(map(_playable_slide, longer))
                                    and all(anchor.get("phrase", "active") == "active" for anchor in next_anchors)):
                                left = lookup.find(1, offsets, top)
                                right_offsets = tuple(offset - BAR_TICKS for offset in combined_offsets[len(anchors):])
                                right = lookup.find(1, right_offsets, top)
                                if (left and right and check_window(left, anchors, input_scale)
                                        and check_window(right, upcoming, input_scale)):
                                    joined = _join_slide_options(
                                        left, right, combined_offsets, next_anchors, input_scale, check_window,
                                    )
                                    longer.extend(joined)
                                    has_sustain |= bool(joined)
                            if not has_sustain and not has_touch_passage:
                                shorter = lookup.find(1, offsets, top)
                                if check_window(shorter, anchors, input_scale):
                                    picks = shorter
                        if not picks:
                            picks, anchors, span = longer, next_anchors, 2
                if not picks:
                    picks = lookup.find(1, offsets, top)
            if check_window is not None and picks and not checked:
                check_window(picks, anchors, input_scale)
            status = "matched" if picks else ("timing_only" if anchors else "rest")
            counts[f"{status}_windows"] += 1
            if picks:
                counts["matched_anchors"] += len(anchors)
                counts[f"matched_{span}_bar_windows"] += 1
                selected_families[picks[0]["family"]] += 1
            windows.append({
                "start_bar": bar, "span_bars": span, "status": status,
                "anchors": anchors, "alternatives": picks,
            })
            i += span
    finally:
        if connection is not None:
            connection.close()
    counts["total_anchors"] = len(plan["moments"])
    return {
        "schema_version": 1, "source": plan.get("source"), "level": level,
        "when_ticks_per_beat": input_scale, "motif_ticks_per_beat": GRID,
        "excluded_song_keys": list(lookup.excluded),
        "counts": dict(counts), "selected_families": dict(selected_families), "windows": windows,
    }

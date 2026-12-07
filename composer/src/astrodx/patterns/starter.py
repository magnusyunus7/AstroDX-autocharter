"""Original ring patterns for installs without a local chart corpus."""

from itertools import cycle, islice, pairwise

from astrodx.chart.ir import GRID

from .motifs import BAR_TICKS


class StarterPatterns:
    excluded = ()

    def __init__(self, level):
        self.level = level

    def find(self, span, ticks, top):
        if span != 1 or not ticks:
            return []
        result = []

        def add(name, family, groups):
            result.append({
                "motif_id": f"starter/{name}", "family": family, "mean_shift_beats": 0.0,
                "max_shift_beats": 0.0, "supporting_songs": 0,
                "example_source": {"title": "Built-in patterns", "level": self.level},
                "source_pattern_ticks": list(ticks), "gestures_by_anchor": groups,
            })

        paths = (
            (0, 1, 2, 3, 4, 5, 6, 7),
            (0, 7, 1, 6, 2, 5, 3, 4),
            (0, 2, 1, 3, 5, 7, 6, 4),
        )
        taps = [
            [[{"kind": "tap", "ring_offset": lane}] for lane in islice(cycle(path), len(ticks))]
            for path in paths
        ]
        for i, groups in enumerate(taps):
            add(f"tap-{i}", "tap", groups)
        resting = [i for i, (left, right) in enumerate(pairwise((*ticks, BAR_TICKS))) if right - left >= GRID // 2]
        for phase, groups in enumerate(taps):
            if len(ticks) >= 3:
                chord_step = 4 if self.level < 13 else 5
                pairs = [
                    row + [{"kind": "tap", "ring_offset": (row[0]["ring_offset"] + 4) % 8}]
                    if (i + phase) % chord_step == 0 else row
                    for i, row in enumerate(groups)
                ]
                add(f"pair-{phase}", "chord", pairs)
            if resting:
                holds = groups.copy()
                i = resting[phase % len(resting)]
                gap = (ticks[i + 1] if i + 1 < len(ticks) else BAR_TICKS) - ticks[i]
                length = GRID if gap >= GRID + GRID // 4 else GRID // 4
                holds[i] = [{**groups[i][0], "kind": "hold", "duration_ticks": length}]
                add(f"hold-{phase}", "hold", holds)
            if len(ticks) >= 4 and self.level >= 11:
                touch = groups.copy()
                for i in range(phase, len(groups), 5):
                    touch[i] = [{"kind": "touch", "sensor_group": "C", "ring_offset": 0}]
                add(f"touch-{phase}", "touch", touch)
        launches = [i for i, beat in enumerate(ticks)
                    if beat <= BAR_TICKS - GRID * 3 // 2
                    and (i + 1 == len(ticks) or ticks[i + 1] - beat >= GRID // 4)]
        if launches:
            for phase, (groups, shape, distance) in enumerate(zip(taps, ("-", "^", "cw"), (2, 3, 3), strict=True)):
                slides = groups.copy()
                heads = launches[phase % len(launches)::5]
                for i in heads:
                    lane = groups[i][0]["ring_offset"]
                    slides[i] = [{"kind": "slide", "ring_offset": lane, "shape": shape,
                                  "end_ring_offset": (lane + distance) % 8,
                                  "wait_ticks": GRID, "duration_ticks": GRID // 2}]
                add(f"slide-{phase}", "slide", slides)
                if len(ticks) < 4:
                    continue
                mixed = slides.copy()
                # Give each slide body its own space before adding a chord or sustain.
                free = [i for i, beat in enumerate(ticks) if i not in heads
                        and all(not ticks[head] + GRID <= beat <= ticks[head] + GRID * 3 // 2
                                for head in heads)]
                if not free:
                    continue
                i = free[-1]
                lane = groups[i][0]["ring_offset"]
                mixed[i] = [*groups[i], {"kind": "tap", "ring_offset": (lane + 4) % 8}]
                available_holds = [j for j in resting if j in free and j != i]
                if available_holds:
                    j = available_holds[phase % len(available_holds)]
                    mixed[j] = [{**groups[j][0], "kind": "hold", "duration_ticks": GRID // 4}]
                add(f"mixed-{phase}", "slide", mixed)
                if self.level < 12:
                    continue
                # Keep an inward accent away from the slide sweep and adjacent hits.
                touch_slots = [
                    j for j in free
                    if 0 < j < len(ticks) - 1
                    and len(mixed[j]) == 1 and mixed[j][0]["kind"] == "tap"
                    and min(ticks[j] - ticks[j - 1], ticks[j + 1] - ticks[j]) >= GRID // 2
                    and all(not ticks[head] + 3 * GRID // 4 <= ticks[j] <= ticks[head] + 7 * GRID // 4
                            for head in heads)
                ]
                if touch_slots:
                    j = max(touch_slots, key=lambda j: min(ticks[j] - ticks[j - 1], ticks[j + 1] - ticks[j]))
                    variation = mixed.copy()
                    variation[j] = [{"kind": "touch", "sensor_group": "B", "ring_offset": mixed[j][0]["ring_offset"]}]
                    add(f"mixed-touch-{phase}", "slide", variation)
        return sorted(result, key=lambda motif: 0 if motif["family"] == "slide" else 1)[:top]

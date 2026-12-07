"""Typed entry point for reading and verifying one maidata difficulty."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from itertools import pairwise
from math import isfinite

from .ir import ChartData, same_notes
from .parse import ParseError, parse_chart
from .write import WriteError, write_chart


@dataclass(frozen=True)
class Difficulty:
    slot: int
    level: str
    body: str


@dataclass(frozen=True)
class Maidata:
    source_text: str
    title: str
    first: float | None
    whole_bpm: float | None
    difficulties: tuple[Difficulty, ...]

    def parse(self, difficulty: Difficulty, *, repair: bool = False) -> "TimedChart":
        chart, issues = parse_chart(difficulty.body, self.whole_bpm, repair=repair)
        if chart.tempo[0][0] != 0 or any(not isfinite(bpm) or bpm <= 0 for _, bpm in chart.tempo):
            raise ParseError("tempo map requires a positive finite BPM from beat zero")
        return TimedChart(chart, self.first, dict(issues.count))

    def export_difficulty(self, difficulty: Difficulty, timed: "TimedChart") -> str:
        """Write one playable difficulty with its title, level, and audio offset."""
        header = [f"&title={self.title}", f"&lv_{difficulty.slot}={difficulty.level}"]
        if timed.first is not None:
            header.append(f"&first={float(timed.first)!r}")
        return "\n".join(header + [f"&inote_{difficulty.slot}=", timed.roundtrip(), ""])


@dataclass(frozen=True)
class TimedChart:
    chart: ChartData
    first: float | None
    issues: dict[str, int]

    def audio_seconds(self, beat: Fraction) -> float:
        """Map chart beats to the audio timeline using &first and the tempo map."""
        return (self.first or 0.0) + self.chart.seconds(beat)

    @cached_property
    def _tempo_audio_times(self) -> tuple[float, ...]:
        origin = self.first or 0.0
        times = [origin]
        elapsed = 0.0
        for (beat, bpm), (next_beat, _) in pairwise(self.chart.tempo):
            elapsed += float(next_beat - beat) * 60.0 / bpm
            times.append(origin + elapsed)
        return tuple(times)

    def bpm_at_audio_time(self, seconds: float) -> float:
        """Return the tempo in effect at this point on the audio timeline."""
        index = max(0, bisect_right(self._tempo_audio_times, seconds) - 1)
        return self.chart.tempo[index][1]

    def roundtrip(self) -> str:
        """Export the supported event semantics and verify the result."""
        body = write_chart(self.chart)
        decoded, _ = parse_chart(body)
        if decoded.tempo != self.chart.tempo or not same_notes(decoded.notes, self.chart.notes):
            raise WriteError("round-trip changed the tempo map or note semantics")
        return body


def _number(fields: dict[str, str], name: str) -> float | None:
    value = fields.get(name, "").strip()
    if not value:
        return None
    try:
        result = float(value)
    except ValueError as exc:
        raise ParseError(f"invalid &{name}: {value!r}") from exc
    if not isfinite(result) or (name == "wholebpm" and result <= 0):
        raise ParseError(f"invalid &{name}: {value!r}")
    return result


def read_maidata(source: str) -> Maidata:
    fields: dict[str, str] = {}
    key: str | None = None
    parts: list[str] = []
    for line in source.lstrip("\ufeff").splitlines():
        if line.startswith("&") and "=" in line:
            if key is not None:
                fields[key] = "\n".join(parts)
            key, value = line[1:].split("=", 1)
            if key in fields:
                raise ParseError(f"duplicate maidata field &{key}")
            parts = [value]
        elif key is not None and key.startswith("inote_"):
            parts.append(line)
    if key is not None:
        fields[key] = "\n".join(parts)
    difficulties = []
    for name, body in fields.items():
        if name.startswith("inote_") and name[6:].isdigit():
            slot = int(name[6:])
            if slot in range(1, 8) and body.strip():
                difficulties.append(Difficulty(slot, fields.get(f"lv_{slot}", "").strip(), body))
    return Maidata(
        source, fields.get("title", "").strip(), _number(fields, "first"),
        _number(fields, "wholebpm"), tuple(sorted(difficulties, key=lambda item: item.slot)),
    )

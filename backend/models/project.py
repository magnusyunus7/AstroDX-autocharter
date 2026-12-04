"""Project metadata, saved as data/projects/<id>/project.json."""
from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
from typing import Optional

from pydantic import BaseModel, Field


class TempoChange(BaseModel):
    beat: str = Field(min_length=1, max_length=64)
    bpm: float = Field(gt=0, le=1000)


class Timing(BaseModel):
    bpm: float
    first: float = 0.0          # seconds from audio start to bar 1 beat 1
    confirmed: bool = False     # True once the user locks it in the music bar
    tempo_map: list[TempoChange] | None = None

    def chart_tempo(self) -> list[tuple[Fraction, float]]:
        if self.tempo_map is None:
            return [(Fraction(0), self.bpm)]
        return [(Fraction(point.beat), point.bpm) for point in self.tempo_map]


class Project(BaseModel):
    id: str
    created: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    source_name: str            # original upload filename
    title: str
    artist: str = ""
    duration: float             # seconds, from the decoded audio
    jacket: Optional[str] = None  # "bg.jpg" / "bg.png" inside the project folder
    timing: Optional[Timing] = None
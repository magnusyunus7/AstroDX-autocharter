"""Import or confirm timing for a project."""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend import storage
from backend.api.projects import get_project_or_404
from backend.models.project import Project, TempoChange, Timing

router = APIRouter(tags=["timing"])
MAX_MAIDATA_BYTES = 4 * 1024 * 1024


class TimingIn(BaseModel):
    bpm: float = Field(gt=0, le=1000)
    first: float = Field(allow_inf_nan=False)
    confirmed: bool = True
    tempo_map: list[TempoChange] | None = Field(default=None, min_length=1, max_length=2000)


def _checked_timing(body: TimingIn, duration: float) -> Timing:
    if body.first >= duration:
        raise ValueError(f"offset {body.first:.3f}s is past the end of the song")
    if body.tempo_map is None:
        if body.bpm <= 10 or body.first < 0:
            raise ValueError("constant timing requires BPM above 10 and a nonnegative offset")
        return Timing(bpm=round(body.bpm, 4), first=round(body.first, 4), confirmed=body.confirmed)

    previous = None
    previous_bpm = body.bpm
    marker_time = body.first
    points = []
    for point in body.tempo_map:
        try:
            beat = Fraction(point.beat)
            beat_value = float(beat)
        except (ValueError, ZeroDivisionError, OverflowError):
            raise ValueError("tempo changes must use valid beat positions") from None
        if previous is None:
            if beat != 0 or point.bpm != body.bpm:
                raise ValueError("the tempo map must start at beat zero with the initial BPM")
        elif beat_value <= previous:
            raise ValueError("tempo changes must be in increasing beat order")
        else:
            marker_time += (beat_value - previous) * (60 / previous_bpm)
        if not isfinite(marker_time) or not isfinite(60 / point.bpm):
            raise ValueError("tempo changes must use finite audio times")
        previous, previous_bpm = beat_value, point.bpm
        points.append(TempoChange(beat=str(beat), bpm=point.bpm))
    return Timing(bpm=body.bpm, first=body.first, confirmed=body.confirmed, tempo_map=points)


@router.post("/projects/{pid}/timing/import")
def import_timing(pid: str, maidata: UploadFile = File(...), slot: int | None = Form(None)) -> Timing:
    p = get_project_or_404(pid)
    if slot is not None and not 1 <= slot <= 7:
        raise HTTPException(400, "choose a chart slot from 1 to 7")
    raw = maidata.file.read(MAX_MAIDATA_BYTES + 1)
    if len(raw) > MAX_MAIDATA_BYTES:
        raise HTTPException(413, "maidata must be 4 MB or smaller")
    try:
        from astrodx.audio.timing import chart_timing_text
    except ImportError as error:
        raise HTTPException(503, "install the composer package before importing timing") from error
    try:
        first, tempo = chart_timing_text(raw.decode("utf-8-sig"), slot)
        body = TimingIn(bpm=tempo[0][1], first=first or 0.0, confirmed=False,
                        tempo_map=[TempoChange(beat=str(beat), bpm=bpm) for beat, bpm in tempo])
        return _checked_timing(body, p.duration)
    except (ValueError, OverflowError) as error:
        raise HTTPException(422, str(error)) from None


@router.put("/projects/{pid}/timing")
def put_timing(pid: str, body: TimingIn) -> Project:
    p = get_project_or_404(pid)
    try:
        p.timing = _checked_timing(body, p.duration)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    storage.save_project(p)
    return p

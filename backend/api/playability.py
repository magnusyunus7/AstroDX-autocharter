"""Check the last generated chart against official ones, and watch it being played.

The checks and the player simulator live in autochart/ and work on any simai chart.  The player page is
player/index.html, opened as /player/?song=<project id>; it talks to the /playthrough routes below.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from backend import config, storage
from backend.api.generate import _export, _save_json, _saved
from backend.api.projects import get_project_or_404
from backend.export.astrodx import safe_name

router = APIRouter(tags=["playability"])
REPORT_VERSION = 1          # raise when autochart/playability.py starts to say something else


def _chart(pid: str):
    """(project, saved draft, notes, first) of the last generated chart."""
    from autochart import playability

    project = get_project_or_404(pid)
    saved = _saved(pid)
    if not saved or "maidata" not in saved:
        raise HTTPException(404, "generate a chart first")
    notes, first, _ = playability.read(saved["maidata"], saved["slot"])
    return project, saved, notes, first


def _report(pid: str) -> dict:
    from autochart import playability

    project, saved, notes, first = _chart(pid)
    folder = storage.project_dir(pid)
    cache = folder / "playability.json"
    key = [REPORT_VERSION, saved["draft_id"]]
    if cache.is_file():
        try:
            kept = json.loads(cache.read_text(encoding="utf-8"))
            if kept.get("key") == key:
                return kept["report"]
        except (ValueError, KeyError):
            pass                                    # a damaged cache is simply made again
    report = playability.report(notes, saved["level"], str(folder / "track.mp3"), first)
    report = json.loads(json.dumps(report, default=playability.plain))
    _save_json(cache, {"key": key, "report": report})
    return report


@router.get("/projects/{pid}/playability")
def playability_report(pid: str) -> dict:
    return _report(pid)


@router.get("/projects/{pid}/playthrough")
def playthrough(pid: str) -> dict:
    """What the player page shows, in the shape player_app.py also uses."""
    from autochart import playback, simai

    project, saved, notes, first = _chart(pid)
    report = _report(pid)
    bpm = project.timing.bpm if project.timing else notes[0].get("bpm", 120.0) if notes else 120.0
    info = {"bpm": bpm, "offset": first, "duration": project.duration, "artist": project.artist, "level": saved["level"],
            "notes": len(notes), "counts": simai.count_notes(notes), "sources": [], "n_sources": 0,
            "est_level": report.get("estimate"), "play": report.get("checks")}
    return {"state": "done", "id": pid, "title": saved["title"], "info": info, "notes": playback.page_notes(notes, info),
            "video": False, "adx_name": safe_name(saved["title"]) + ".adx"}


@router.get("/projects/{pid}/playthrough/audio")
def playthrough_audio(pid: str):
    get_project_or_404(pid)
    return FileResponse(storage.project_dir(pid) / "track.mp3", media_type="audio/mpeg")


@router.get("/projects/{pid}/playthrough/picture")
def playthrough_picture(pid: str):
    project = get_project_or_404(pid)
    if not project.jacket:
        raise HTTPException(404, "no jacket")
    return FileResponse(storage.project_dir(pid) / project.jacket)


@router.get("/projects/{pid}/playthrough/adx")
def playthrough_adx(pid: str):
    return _export(pid, ".adx")


@router.post("/projects/{pid}/playthrough/film/{step}")
async def film(pid: str, step: str, request: Request) -> dict:
    """A playthrough drawn by the browser, sent in pieces and turned into an mp4 on this machine."""
    from autochart import playback

    project = get_project_or_404(pid)
    work = storage.project_dir(pid) / "film"
    if step in ("start", "frames", "sound"):
        data = await request.body()
        await run_in_threadpool(playback.film_step, work, step, data)
        return {"ok": True}
    if step != "finish":
        raise HTTPException(404, "unknown step")
    if not (work / "film.h264").is_file() or not (work / "hits.wav").is_file():
        raise HTTPException(409, "send the pictures and the sound first")
    out = storage.project_dir(pid) / "played.mp4"
    try:
        await run_in_threadpool(playback.finish_film, work, storage.project_dir(pid) / "track.mp3", out, config.FFMPEG)
    except (OSError, RuntimeError) as error:
        raise HTTPException(422, f"could not write the video: {error}") from error
    return {"ok": True, "name": safe_name(project.title) + " (played).mp4", "size": out.stat().st_size}


@router.get("/projects/{pid}/playthrough/film")
def played(pid: str):
    project = get_project_or_404(pid)
    out = storage.project_dir(pid) / "played.mp4"
    if not out.is_file():
        raise HTTPException(404, "save the playthrough as a video first")
    return FileResponse(out, media_type="video/mp4", filename=safe_name(project.title) + " (played).mp4")

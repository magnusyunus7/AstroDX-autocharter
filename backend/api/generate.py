"""Generate a draft from confirmed timing, preview it, and export the current result."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import uuid
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.background import BackgroundTask

from backend import config, engines, storage
from backend.api import sections
from backend.api.projects import get_project_or_404
from backend.export.astrodx import export_level, safe_name, with_artist

router = APIRouter(tags=["generate"])
SLOTS = {4: "Expert", 5: "Master", 6: "Re:Master"}
LEVELS = ("10", "10+", "11", "11+", "12", "12+", "13", "13+", "14", "14+", "15")


class DensityRange(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    begin: float = Field(ge=0, le=2)
    finish: float = Field(ge=0, le=2)


class GenerateIn(BaseModel):
    engine: Literal["composer", "autochart"] = "composer"
    level: str = "13+"
    slot: int = 5
    timing_method: Literal["auto", "trained", "audio_rules"] = "auto"
    festival: bool = False
    slide_patterns: bool = False
    use_sections: bool = False
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    density_ranges: list[DensityRange] = Field(default_factory=list)


class FeedbackIn(BaseModel):
    draft_id: str
    seconds: float = Field(ge=0, allow_inf_nan=False)
    note: str = Field(min_length=1, max_length=1000)


class SavedFeedback(FeedbackIn):
    seed: int
    slot: int
    level: str
    draft_available: bool = False


def _gen_path(pid: str) -> Path:
    return storage.project_dir(pid) / "generated.json"


def _saved(pid):
    f = _gen_path(pid)
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _public(saved):
    return {name: value for name, value in saved.items() if name not in {"maidata", "trace", "timing_snapshot"}}


def _uses_project_timing(project, saved):
    timing = project.timing
    if "timing_snapshot" in saved:
        return timing is not None and timing.model_dump(mode="json") == saved["timing_snapshot"]
    report = saved.get("report", {})
    if "tempo_map" not in report or "first_seconds" not in report:
        return True
    return (timing is not None and timing.confirmed and timing.first == report["first_seconds"]
            and [[str(beat), bpm] for beat, bpm in timing.chart_tempo()] == report["tempo_map"])


def _save_json(destination: Path, record: dict):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as handle:
        path = Path(handle.name)
        try:
            json.dump(record, handle, ensure_ascii=False)
        except BaseException:
            handle.close()
            path.unlink(missing_ok=True)
            raise
    try:
        os.replace(path, destination)
    finally:
        path.unlink(missing_ok=True)


@router.get("/generation-setup")
def generation_setup() -> dict[str, bool]:
    return {
        "composer_installed": find_spec("astrodx") is not None,
        "motif_library": config.MOTIF_LIBRARY.is_file(),
        "festival_library": config.FESTIVAL_LIBRARY.is_file(),
        "trained_timing": config.COMPOSER_MODEL.is_file(),
    }


@router.get("/engines")
def list_engines() -> dict:
    missing = engines.needs()
    return {"composer": {"ready": find_spec("astrodx") is not None, "levels": LEVELS, "missing": []},
            "autochart": {"ready": not missing, "levels": engines.LEVELS, "missing": missing}}


def _generate_with_autochart(pid: str, p, body: GenerateIn) -> dict:
    from astrodx.chart.maidata import read_maidata
    from astrodx.compose.pipeline import _preview

    if body.level not in engines.LEVELS:
        raise HTTPException(400, f"the autochart engine makes levels {', '.join(engines.LEVELS)}")
    if missing := engines.needs():
        raise HTTPException(503, f"build the pattern library first (docs/ENGINE.md): {', '.join(missing)} missing in data/")
    if len(p.timing.chart_tempo()) > 1:
        raise HTTPException(422, "the autochart engine needs one constant BPM here; use the composer for this song")
    if body.festival or body.slide_patterns or body.use_sections or body.density_ranges:
        raise HTTPException(422, "Festival slides, technical patterns, sections and phrase pacing belong to the composer; turn them off or choose it")
    try:
        text, report = engines.generate(storage.project_dir(pid) / "track.mp3", title=p.title, level=body.level, slot=body.slot,
                                        bpm=p.timing.bpm, first=p.timing.first, seed=body.seed or 0)
        document = read_maidata(text)
        difficulty, = document.difficulties
        preview = _preview(document.parse(difficulty))
    except (OSError, ValueError, LookupError, TypeError, RuntimeError) as error:
        raise HTTPException(422, str(error)) from error
    return {"notes": preview, "report": report, "maidata": text, "trace": report, "sections": None}


@router.post("/projects/{pid}/generate")
def generate_chart(pid: str, body: GenerateIn) -> dict:
    p = get_project_or_404(pid)
    if body.level not in LEVELS:
        raise HTTPException(400, f"level must be one of {LEVELS}")
    if body.slot not in SLOTS:
        raise HTTPException(400, f"slot must be one of {list(SLOTS)}")
    if not p.timing or not p.timing.confirmed:
        raise HTTPException(400, "confirm the timing first")
    if any(not (item.start < item.end <= p.duration) for item in body.density_ranges):
        raise HTTPException(422, "density ranges must start and end inside the song, in that order")
    if body.engine == "autochart":
        return _keep(pid, p, body, _generate_with_autochart(pid, p, body))
    library = config.FESTIVAL_LIBRARY if body.festival else config.MOTIF_LIBRARY
    if body.festival and not library.is_file():
        raise HTTPException(503, "build the festival slide motif library before enabling this option")
    if not library.is_file():
        library = None
    model = None
    if body.timing_method != "audio_rules":
        if config.COMPOSER_MODEL.is_file():
            model = config.COMPOSER_MODEL
        elif body.timing_method == "trained":
            raise HTTPException(503, "choose Automatic or Audio rules, or install the trained timing model")
    try:
        from astrodx.compose.pipeline import compose
        from astrodx.when.data import parse_level
    except ImportError as error:
        raise HTTPException(503, "install the composer package before generating") from error

    folder = storage.project_dir(pid)
    ramps = [(item.start, item.end, item.begin, item.finish) for item in body.density_ranges]
    paced, source = {}, None
    if body.use_sections:
        paced = sections.compose_arguments(pid, p, parse_level(body.level))
        source = paced.pop("source")
        paced["density_ramps"] = [*paced["density_ramps"], *ramps]      # your phrase pacing still wins
    else:
        paced["density_ramps"] = ramps
    try:
        draft = compose(folder / "track.mp3", title=p.title, level=parse_level(body.level), slot=body.slot,
                        tempo=p.timing.chart_tempo(), first=p.timing.first,
                        model=model, library=library,
                        cache=folder / "composer-features.npz", ffmpeg=config.FFMPEG, seed=body.seed or 0,
                        festival=body.festival, slide_patterns=body.slide_patterns,
                        automatic_timing=body.timing_method == "auto", **paced)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, RuntimeError) as error:
        raise HTTPException(422, str(error)) from error
    return _keep(pid, p, body, {"notes": draft.preview, "report": draft.report, "maidata": draft.text,
                                "trace": draft.trace, "sections": source})


def _keep(pid: str, p, body: GenerateIn, draft: dict) -> dict:
    """Save a finished draft, unless the song changed while it was being made."""
    latest = get_project_or_404(pid)
    if (latest.title, latest.timing) != (p.title, p.timing):
        raise HTTPException(409, "title or timing changed during generation; generate again")
    report = draft["report"]
    stats = {"notes": report["note_count"],
             "nps": report["note_count"] / report["audio_duration_seconds"]}
    result = {"draft_id": uuid.uuid4().hex, "title": p.title, "level": body.level, "engine": body.engine,
              "slot": body.slot, "timing_method": body.timing_method, "festival": body.festival, "slide_patterns": body.slide_patterns,
              "sections": draft["sections"], "seed": report["seed"], "stats": stats,
              "density_ranges": [item.model_dump() for item in body.density_ranges],
              "notes": draft["notes"], "report": report, "maidata": draft["maidata"], "trace": draft["trace"],
              "timing_snapshot": p.timing.model_dump(mode="json")}
    _save_json(_gen_path(pid), result)
    return _public(result)


@router.get("/projects/{pid}/generated")
def last_generated(pid: str):
    project = get_project_or_404(pid)
    result = _saved(pid)
    return _public(result) if result is not None and _uses_project_timing(project, result) else None


@router.get("/projects/{pid}/generation-report")
def generation_report(pid: str):
    get_project_or_404(pid)
    result = _saved(pid)
    if not result or "trace" not in result:
        raise HTTPException(404, "generate a draft first")
    return result["trace"]


def _feedback_path(pid: str) -> Path:
    return storage.project_dir(pid) / "generation-feedback.jsonl"


def _reviewed_draft_path(folder: Path, draft_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", draft_id):
        raise ValueError("invalid draft id")
    return folder / "reviewed-drafts" / (draft_id + ".json")


def _draft_available(folder: Path, draft_id: str) -> bool:
    try:
        return _reviewed_draft_path(folder, draft_id).is_file()
    except ValueError:
        return False


@router.get("/projects/{pid}/generation-feedback")
def list_generation_feedback(pid: str) -> list[SavedFeedback]:
    get_project_or_404(pid)
    try:
        lines = _feedback_path(pid).read_bytes().split(b"\n")
    except FileNotFoundError:
        return []
    folder = storage.project_dir(pid)
    notes = []
    for line in reversed(lines):
        if not line:
            continue
        try:
            entry = SavedFeedback.model_validate_json(line)
        except ValidationError:
            # An interrupted append can leave an incomplete record.
            continue
        entry.draft_available = _draft_available(folder, entry.draft_id)
        notes.append(entry)
    return notes


@router.post("/projects/{pid}/generation-feedback")
def generation_feedback(pid: str, body: FeedbackIn):
    project = get_project_or_404(pid)
    result = _saved(pid)
    if not result or result.get("draft_id") != body.draft_id:
        raise HTTPException(409, "the draft changed; reload it before saving feedback")
    note = body.note.strip()
    if not note or body.seconds > project.duration:
        raise HTTPException(400, "enter a note and a timestamp inside the song")
    snapshot = _reviewed_draft_path(storage.project_dir(pid), body.draft_id)
    if not snapshot.is_file():
        snapshot.parent.mkdir(exist_ok=True)
        _save_json(snapshot, {"title": result["title"], "seed": result["seed"],
                              "maidata": with_artist(result["maidata"], project.artist)})
    data = {"draft_id": body.draft_id, "seconds": round(body.seconds, 3), "note": note,
            "seed": result["seed"], "slot": result["slot"], "level": result["level"]}
    line = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
    with _feedback_path(pid).open("a+b") as out:
        if out.tell():
            out.seek(-1, os.SEEK_END)
            if out.read(1) != b"\n":
                line = b"\n" + line
        out.write(line)
    return {**data, "draft_available": True}


def _pack_export(folder: Path, title: str, maidata: str, jacket: str | None, extension: str):
    from astrodx.where.__main__ import pack

    with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as handle:
        path = Path(handle.name)
    try:
        pack(path, title, folder / "track.mp3", maidata, folder / jacket if jacket else None)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return FileResponse(path, media_type="application/zip", filename=safe_name(title) + extension,
                        background=BackgroundTask(path.unlink, missing_ok=True))


def _load_reviewed_draft(folder: Path, draft_id: str) -> dict:
    try:
        return json.loads(_reviewed_draft_path(folder, draft_id).read_text(encoding="utf-8"))
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "this draft has no saved chart") from None


@router.get("/projects/{pid}/reviewed-drafts/{draft_id}")
def reviewed_draft_preview(pid: str, draft_id: str):
    from astrodx.chart.maidata import read_maidata
    from astrodx.compose.pipeline import _preview

    get_project_or_404(pid)
    saved = _load_reviewed_draft(storage.project_dir(pid), draft_id)
    document = read_maidata(saved["maidata"])
    difficulty, = document.difficulties
    timed = document.parse(difficulty)
    tempo = timed.chart.tempo
    timing = {"bpm": tempo[0][1], "first": timed.first or 0.0,
              "tempo_map": [{"beat": str(beat), "bpm": bpm} for beat, bpm in tempo] if len(tempo) > 1 else None}
    return {"draft_id": draft_id, "seed": saved["seed"], "level": difficulty.level,
            "timing": timing, "notes": _preview(timed)}


@router.get("/projects/{pid}/reviewed-drafts/{draft_id}/export.adx")
def export_reviewed_draft(pid: str, draft_id: str):
    project = get_project_or_404(pid)
    folder = storage.project_dir(pid)
    saved = _load_reviewed_draft(folder, draft_id)
    name = f'{saved["title"]} - Seed {saved["seed"]} - {draft_id[:8]}'
    return _pack_export(folder, name, saved["maidata"], project.jacket, ".adx")


def _export(pid, extension):
    p = get_project_or_404(pid)
    folder = storage.project_dir(pid)
    result = _saved(pid)
    if result and "maidata" in result:
        if not _uses_project_timing(p, result):
            raise HTTPException(409, "timing changed since generation; generate a new chart")
        return _pack_export(folder, result["title"], with_artist(result["maidata"], p.artist),
                            p.jacket, extension)
    if not (folder / "maidata.txt").is_file():
        raise HTTPException(404, "generate a chart first")
    text = with_artist((folder / "maidata.txt").read_text(encoding="utf-8"), p.artist)
    paths = export_level(config.EXPORTS_DIR, p.title, text,
                         folder / "track.mp3", folder / p.jacket if p.jacket else None)
    return FileResponse(paths["zip"], media_type="application/zip", filename=safe_name(p.title) + extension)


@router.get("/projects/{pid}/export.zip")
def export_zip(pid: str):
    return _export(pid, ".zip")


@router.get("/projects/{pid}/export.adx")
def export_adx(pid: str):
    return _export(pid, ".adx")

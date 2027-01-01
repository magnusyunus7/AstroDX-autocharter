"""Song sections: a first draft from the analyzer, your corrections, and the pacing they give a chart.

    sections-analysis.json   what the analyzer found, with the timing it was run on
    sections.json            your sections, once you change the draft
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import config, storage
from backend.api.projects import get_project_or_404

router = APIRouter(tags=["sections"])
NAMES = ("intro", "break", "low", "mid", "build", "high", "peak", "outro")
COMPOSER = config.ROOT / "composer"
_busy = threading.Lock()          # one analysis at a time: it needs the whole GPU
_jobs: dict[str, dict] = {}       # pid -> {"state": "running" | "failed", "message": str}


class Section(BaseModel):
    name: str
    start_bar: int = Field(ge=0)


class SectionsIn(BaseModel):
    sections: list[Section] = Field(min_length=1, max_length=400)


def _analysis_path(pid: str) -> Path:
    return storage.project_dir(pid) / "sections-analysis.json"


def _yours_path(pid: str) -> Path:
    return storage.project_dir(pid) / "sections.json"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _timing_key(project):
    timing = project.timing
    if timing is None or not timing.confirmed:
        return None
    tempo = timing.chart_tempo()
    if len(tempo) != 1:             # the analyzer reads bars off one constant BPM
        return None
    return {"bpm": tempo[0][1], "first": timing.first}


def setup() -> dict[str, bool]:
    """What the analyzer needs, and whether each is in place."""
    data = config.COMPOSER_DATA
    return {"intensity_model": (data / "intensity-model.npz").is_file(),
            "mert": (data / "mert" / "MERT-v1-95M" / "config.json").is_file(),
            "structure": (data / "allinone").is_dir(),
            "hype_model": (data / "hype-model.pkl").is_file()}


def analysis_command(audio: Path, bpm: float, first: float, level: float, out: Path) -> list[str]:
    return [sys.executable, "-X", "utf8", "-m", "astrodx.compose.sections", f"{audio}@{bpm}@{first}",
            "--level", str(level), "--ffmpeg", config.FFMPEG, "--json", str(out)]


def _environment():
    env = dict(os.environ)
    env.setdefault("HF_HOME", str(config.COMPOSER_DATA / "mert" / ".hf"))
    env.setdefault("TORCH_HOME", str(config.COMPOSER_DATA / "demucs"))
    return env


def _analyse(pid: str, key: dict, run=subprocess.run):
    folder = storage.project_dir(pid)
    raw = folder / "sections-analysis.tmp.json"
    try:
        done = run(analysis_command(folder / "track.mp3", key["bpm"], key["first"], 14.0, raw), cwd=COMPOSER,
                   env=_environment(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0 or not raw.is_file():
            lines = [line for line in (done.stderr or "").splitlines() if line.strip()]
            raise RuntimeError(lines[-1] if lines else "the analyzer stopped without a result")
        found = json.loads(raw.read_text(encoding="utf-8"))[0]
        result = {"timing": key,
                  "bar_starts": [bar["start"] for bar in found["bars"]],
                  "fake_quiet": [n for n, bar in enumerate(found["bars"]) if bar.get("fake_quiet")],
                  "sections": [{"name": s["name"], "start_bar": s["start_bar"]} for s in found["sections"]]}
        _analysis_path(pid).write_text(json.dumps(result), encoding="utf-8")
        _jobs.pop(pid, None)
    except Exception as error:      # shown on the page; the server keeps running
        _jobs[pid] = {"state": "failed", "message": str(error)}
    finally:
        raw.unlink(missing_ok=True)
        _busy.release()


def _state(pid: str, project) -> dict:
    job = _jobs.get(pid)
    analysis = _read(_analysis_path(pid))
    key = _timing_key(project)
    if analysis is not None and analysis["timing"] != key:
        analysis = None             # the grid moved: bars no longer mean the same thing
    yours = _read(_yours_path(pid)) if analysis is not None else None
    if yours is not None and yours.get("timing") != key:
        yours = None
    state = job["state"] if job else "ready" if analysis is not None else "none"
    out = {"state": state, "message": job.get("message", "") if job else "", "names": NAMES,
           "can_analyse": key is not None, "setup": setup()}
    if analysis is not None:
        out.update(bar_starts=analysis["bar_starts"], fake_quiet=analysis["fake_quiet"],
                   draft=analysis["sections"], yours=yours["sections"] if yours else None)
    return out


@router.get("/projects/{pid}/sections")
def get_sections(pid: str) -> dict:
    return _state(pid, get_project_or_404(pid))


@router.post("/projects/{pid}/sections/analyse")
def analyse_sections(pid: str) -> dict:
    project = get_project_or_404(pid)
    key = _timing_key(project)
    if key is None:
        raise HTTPException(400, "confirm the timing first; sections need one constant BPM")
    missing = [name for name, present in setup().items() if not present and name != "hype_model"]
    if missing:
        raise HTTPException(503, "the analyzer's models are not installed: " + ", ".join(missing))
    if not _busy.acquire(blocking=False):
        raise HTTPException(409, "another song is being analysed; try again when it finishes")
    _jobs[pid] = {"state": "running", "message": ""}
    threading.Thread(target=_analyse, args=(pid, key), daemon=True).start()
    return _state(pid, project)


@router.put("/projects/{pid}/sections")
def put_sections(pid: str, body: SectionsIn) -> dict:
    project = get_project_or_404(pid)
    analysis = _read(_analysis_path(pid))
    key = _timing_key(project)
    if analysis is None or analysis["timing"] != key:
        raise HTTPException(409, "analyse the sections first")
    count = len(analysis["bar_starts"])
    starts = [item.start_bar for item in body.sections]
    if any(item.name not in NAMES for item in body.sections):
        raise HTTPException(422, f"section names must be among {NAMES}")
    if starts[0] != 0 or any(a >= b for a, b in zip(starts, starts[1:])) or starts[-1] >= count:
        raise HTTPException(422, "sections must start at bar 0 and go on in order inside the song")
    _yours_path(pid).write_text(json.dumps({
        "timing": key, "sections": [item.model_dump() for item in body.sections]}), encoding="utf-8")
    return _state(pid, project)


@router.delete("/projects/{pid}/sections")
def reset_sections(pid: str) -> dict:
    """Go back to the analyzer's draft."""
    project = get_project_or_404(pid)
    _yours_path(pid).unlink(missing_ok=True)
    return _state(pid, project)


def labelling(pid: str, project) -> dict | None:
    """The sections to chart by (yours, else the draft) in the form the composer's pacing reads."""
    state = _state(pid, project)
    if "draft" not in state:
        return None
    return {"bar_starts": state["bar_starts"], "bar_count": len(state["bar_starts"]),
            "sections": state["yours"] or state["draft"], "source": "yours" if state["yours"] else "draft"}


def compose_arguments(pid: str, project, level: float) -> dict:
    """Extra arguments for compose() that pace a chart by the project's sections."""
    from astrodx.compose.sections import level_notes_per_second, section_breathers, section_pacing, section_phrase_grid

    stored = labelling(pid, project)
    if stored is None:
        raise HTTPException(409, "analyse the sections first, or turn off pacing by sections")
    windows, ramps = section_pacing(stored)
    data = config.COMPOSER_DATA
    snapshot = data / "mert" / "MERT-v1-95M"
    for key, value in _environment().items():
        if key in ("HF_HOME", "TORCH_HOME"):
            os.environ.setdefault(key, value)
    extra = {"section_windows": windows, "section_breathers": partial(section_breathers, stored, level),
             "section_ramps": ramps, "phrase_grid": section_phrase_grid(stored),
             "section_shares": level_notes_per_second(level), "source": stored["source"]}
    if (snapshot / "config.json").is_file():
        extra["mert_model"] = snapshot
        if (data / "phrase-index.npz").is_file():
            extra["phrase_index"] = data / "phrase-index.npz"
    if (data / "intensity-model.npz").is_file():
        extra["intensity_model"] = data / "intensity-model.npz"
    return extra

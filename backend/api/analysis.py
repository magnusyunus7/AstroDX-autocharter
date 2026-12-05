"""Audio timing analysis and review suggestions."""
from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from backend import storage
from backend.api.projects import get_project_or_404
from backend.audio import loader, tempo

router = APIRouter(tags=["analysis"])


def _analysis_path(pid: str):
    return storage.project_dir(pid) / "analysis.json"


def load_analysis(pid: str) -> dict:
    f = _analysis_path(pid)
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}


def save_analysis(pid: str, data: dict) -> None:
    _analysis_path(pid).write_text(json.dumps(data, indent=2), encoding="utf-8")


@router.post("/projects/{pid}/detect-timing")
def detect_timing(pid: str, force: bool = False, separate: bool = True) -> dict:
    """Detect BPM/offset (takes a few seconds; cached in analysis.json).
    Re-runs when forced, when the detector version changed, or when a
    different mode is asked for. Never touches the project's confirmed
    timing: the UI decides what to apply."""
    get_project_or_404(pid)
    data = load_analysis(pid)
    cached = data.get("timing")
    if (cached and not force and cached.get("version") == tempo.VERSION
            and cached.get("separate", True) == separate):
        return cached
    samples, sr = loader.read_wav(storage.ensure_analysis_wav(pid))
    result = tempo.detect(samples, sr, separate=separate).to_dict()
    data["timing"] = result
    save_analysis(pid, data)
    return result


@router.post("/projects/{pid}/detect-passage-tempo")
def detect_passage_tempo(pid: str, start: Annotated[float, Query(ge=0, allow_inf_nan=False)],
                         end: Annotated[float, Query(gt=0, allow_inf_nan=False)]) -> dict:
    """Estimate BPM inside an audio range without saving project timing."""
    project = get_project_or_404(pid)
    if end > project.duration or end - start < 5:
        raise HTTPException(422, "choose a passage of at least 5 seconds inside the song")
    samples, sr = loader.read_wav(storage.ensure_analysis_wav(pid))
    result = tempo.detect(samples[round(start * sr):round(end * sr)], sr, separate=False, passage=True)
    return {"start": start, "end": end, "bpm": result.bpm, "confidence": result.confidence["tempo"],
            "candidates": [{"bpm": item.bpm, "relation": item.relation} for item in result.candidates]}


@router.post("/projects/{pid}/suggest-tempo-changes")
def suggest_tempo_changes(pid: str) -> dict[str, list[tempo.TempoChangeSuggestion]]:
    """Find likely BPM change ranges without editing the project's timing map."""
    get_project_or_404(pid)
    samples, sr = loader.read_wav(storage.ensure_analysis_wav(pid))
    return {"suggestions": tempo.suggest_changes(samples, sr)}

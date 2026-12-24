"""Playability report, player page and engine choice, through the API."""
import json
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from autochart import corpus, playability
from backend import config, engines, storage
from backend.app import app

pytestmark = pytest.mark.skipif(shutil.which(config.FFMPEG) is None, reason="ffmpeg missing")


@pytest.fixture(autouse=True)
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(config, "MOTIF_LIBRARY", tmp_path / "none.sqlite3")
    monkeypatch.setattr(config, "COMPOSER_MODEL", tmp_path / "none.json")
    monkeypatch.setattr(corpus, "DATA", str(tmp_path / "data"))


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def song(client, tmp_path):
    """A 40 s project with confirmed timing."""
    track = tmp_path / "track.mp3"
    subprocess.run([config.FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "aevalsrc='sin(2*PI*220*t)*exp(-12*mod(t\\,0.25))*(0.2+0.6*gt(t\\,20))':d=40:s=22050", str(track)], check=True)
    with track.open("rb") as f:
        pid = client.post("/api/projects", files={"audio": ("track.mp3", f, "audio/mpeg")}, data={"title": "Pulse", "artist": "Nobody"}).json()["id"]
    r = client.put(f"/api/projects/{pid}/timing", json={"bpm": 120, "first": 0.5, "confirmed": True})
    assert r.status_code == 200, r.text
    return pid


def generate(client, pid, **body):
    return client.post(f"/api/projects/{pid}/generate", json={"level": "13", "timing_method": "audio_rules", **body})


def test_report_and_player_for_a_generated_chart(client, song, monkeypatch):
    for route in ("playability", "playthrough", "playthrough/adx"):
        assert client.get(f"/api/projects/{song}/{route}").status_code == 404
    draft = generate(client, song)
    assert draft.status_code == 200, draft.text
    assert draft.json()["engine"] == "composer"

    report = client.get(f"/api/projects/{song}/playability")
    assert report.status_code == 200, report.text
    report = report.json()
    assert report["notes"] == draft.json()["stats"]["notes"] and report["first"] == 0.5
    assert report["checks"]["rows"] and report["sound"]["follows"] <= 1

    page = client.get(f"/api/projects/{song}/playthrough").json()
    assert page["title"] == "Pulse" and page["info"]["offset"] == 0.5 and page["info"]["play"] == report["checks"]
    heads = [n for n in page["notes"] if not n.get("nh")]
    # both apps put every note at the same moment, and the simulator gives each one a hand
    assert sorted({round(n["t"], 2) for n in heads}) == sorted({round(n["t"], 2) for n in draft.json()["notes"]})
    assert {n.get("h") for n in heads} <= {0, 1, None} and sum("h" in n for n in heads) > 0.9 * len(heads)

    # the report is kept with its draft and made again for the next one
    monkeypatch.setattr(playability, "report", lambda *a, **k: pytest.fail("the kept report should have been used"))
    assert client.get(f"/api/projects/{song}/playability").json() == report
    monkeypatch.setattr(playability, "report", lambda notes, *a, **k: {"notes": -1})
    generate(client, song, seed=3)
    assert client.get(f"/api/projects/{song}/playability").json() == {"notes": -1}


def test_player_page_and_its_files(client, song):
    page = client.get(f"/player/?song={song}")
    assert page.status_code == 200 and "Watch it played" in page.text
    assert client.get("/player/film.js").status_code == 200
    generate(client, song)
    assert client.get(f"/api/projects/{song}/playthrough/audio").content == (storage.project_dir(song) / "track.mp3").read_bytes()
    assert client.get(f"/api/projects/{song}/playthrough/picture").status_code == 404
    assert client.get(f"/api/projects/{song}/playthrough/adx").content[:2] == b"PK"


def test_playthrough_video(client, song, tmp_path):
    base = f"/api/projects/{song}/playthrough/film"
    assert client.get(base).status_code == 404
    assert client.post(base + "/finish").status_code == 409
    assert client.post(base + "/other").status_code == 404
    pictures, hits = tmp_path / "p.h264", tmp_path / "h.wav"
    subprocess.run([config.FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=60:d=1", "-c:v", "libx264", str(pictures)], check=True)
    subprocess.run([config.FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1", str(hits)], check=True)
    data = pictures.read_bytes()
    for step, part in (("start", data[:500]), ("frames", data[500:]), ("sound", hits.read_bytes())):
        assert client.post(f"{base}/{step}", content=part).status_code == 200
    done = client.post(base + "/finish")
    assert done.status_code == 200, done.text
    assert done.json()["name"] == "Pulse (played).mp4"
    assert client.get(base).content[4:8] == b"ftyp"
    assert not any((storage.project_dir(song) / "film").iterdir())


def test_autochart_engine_says_what_it_needs(client, song, tmp_path, monkeypatch):
    listed = client.get("/api/engines").json()
    assert listed["composer"]["ready"] and not listed["autochart"]["ready"]
    assert listed["autochart"]["missing"] == ["corpus.pkl", "library.pkl", "placement.pkl"]
    r = generate(client, song, engine="autochart")
    assert r.status_code == 503 and "docs/ENGINE.md" in r.json()["detail"]
    assert generate(client, song, engine="autochart", level="12").status_code == 400

    monkeypatch.setattr(engines, "needs", lambda: [])
    assert generate(client, song, engine="autochart", festival=True).status_code == 422
    asked = {}

    def fake(track, **options):
        asked.update(options)
        return "&title=Pulse\n&first=0.5\n&lv_4=13\n&inote_4=(120){4}1,2/7,3h[4:1],,\nE\n", {
            "engine": "autochart", "seed": 5, "note_count": 4, "audio_duration_seconds": 40.0, "note_types": {"tap": 3, "hold": 1}, "candidates": [{}]}

    monkeypatch.setattr(engines, "generate", fake)
    r = generate(client, song, engine="autochart", seed=5, slot=4)
    assert r.status_code == 200, r.text
    assert asked == {"title": "Pulse", "level": "13", "slot": 4, "bpm": 120.0, "first": 0.5, "seed": 5}
    assert [n["t"] for n in r.json()["notes"]] == [0.5, 1.0, 1.5] and r.json()["engine"] == "autochart"
    assert client.get(f"/api/projects/{song}/generated").json()["seed"] == 5
    assert len(client.get(f"/api/projects/{song}/playthrough").json()["notes"]) == 4
    assert client.get(f"/api/projects/{song}/export.adx").status_code == 200


def test_saved_report_of_an_older_version_is_made_again(client, song):
    generate(client, song)
    kept = storage.project_dir(song) / "playability.json"
    kept.write_text("{broken", encoding="utf-8")
    assert client.get(f"/api/projects/{song}/playability").status_code == 200
    assert json.loads(kept.read_text(encoding="utf-8"))["report"]["notes"]

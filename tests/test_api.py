"""API tests via FastAPI's TestClient (needs httpx). Generates audio with ffmpeg."""
import shutil
import subprocess
from fractions import Fraction

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.app import app

pytestmark = pytest.mark.skipif(shutil.which(config.FFMPEG) is None, reason="ffmpeg missing")


@pytest.fixture(autouse=True)
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECTS_DIR", tmp_path / "projects")


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mp3(tmp_path):
    p = tmp_path / "track.mp3"
    subprocess.run([config.FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=3", str(p)], check=True)
    return p


def upload(client, mp3, **form):
    with mp3.open("rb") as f:
        return client.post("/api/projects", files={"audio": ("track.mp3", f, "audio/mpeg")}, data=form)


def test_upload_get_patch_delete(client, mp3):
    r = upload(client, mp3, title="RONDØ", artist="Ashrount")
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["title"] == "RONDØ" and p["artist"] == "Ashrount"
    pid = p["id"]

    assert client.get(f"/api/projects/{pid}").json()["id"] == pid
    assert [x["id"] for x in client.get("/api/projects").json()] == [pid]

    r = client.patch(f"/api/projects/{pid}", json={"title": "New"})
    assert r.json()["title"] == "New" and r.json()["artist"] == "Ashrount"
    assert client.patch(f"/api/projects/{pid}", json={"title": "  "}).status_code == 400

    assert client.delete(f"/api/projects/{pid}").status_code == 200
    assert client.get(f"/api/projects/{pid}").status_code == 404


def test_upload_without_title_uses_filename_not_temp_folder(client, mp3):
    p = upload(client, mp3).json()
    assert p["title"] == "track"  # generic name: user edits it in the UI


def test_audio_routes(client, mp3):
    pid = upload(client, mp3).json()["id"]
    r = client.get(f"/api/projects/{pid}/track.mp3")
    assert r.status_code == 200 and r.content == mp3.read_bytes()
    meta = client.get(f"/api/projects/{pid}/peaks.json").json()
    peaks = client.get(f"/api/projects/{pid}/peaks").content
    assert len(peaks) == meta["count"] * 2
    assert client.get(f"/api/projects/{pid}/jacket").status_code == 404


def test_bad_uploads(client, tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("hi")
    with bad.open("rb") as f:
        assert client.post("/api/projects", files={"audio": ("x.txt", f)}).status_code == 400
    fake = tmp_path / "fake.mp3"
    fake.write_bytes(b"not audio at all")
    with fake.open("rb") as f:
        assert client.post("/api/projects", files={"audio": ("fake.mp3", f)}).status_code == 400
    assert client.get("/api/projects/nope").status_code == 404
    assert client.get("/api/projects/..%2Fetc").status_code == 404


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "AstroDX autocharter" in r.text
    assert r.headers["cache-control"] == "no-store"
    assert client.get("/js/main.js").status_code == 200


@pytest.mark.parametrize("first", [0.1234, -0.022])
def test_timing_save_and_validate(client, mp3, first):
    pid = upload(client, mp3).json()["id"]
    assert client.get(f"/api/projects/{pid}").json()["timing"] is None
    r = client.put(f"/api/projects/{pid}/timing", json={"bpm": 314, "first": first})
    assert r.status_code == 200
    t = client.get(f"/api/projects/{pid}").json()["timing"]
    assert t == {"bpm": 314.0, "first": first, "confirmed": True, "tempo_map": None}
    for bad in ({"bpm": 0, "first": 0}, {"bpm": 10, "first": -1}, {"bpm": 120, "first": 99}):
        assert client.put(f"/api/projects/{pid}/timing", json=bad).status_code in (400, 422)


def test_import_tempo_map_requires_confirmation_and_preserves_exact_markers(client, mp3):
    pid = upload(client, mp3).json()["id"]
    route = f"/api/projects/{pid}/timing"
    chart = b"&first=-0.125\n&inote_4=(160){4}1,2,\nE\n&inote_5=(120){8}1,,,\n(90)3,,,\nE"
    files = {"maidata": ("maidata.txt", chart)}
    imported = client.post(f"{route}/import", files=files)
    assert imported.status_code == 200, imported.text
    expected = [{"beat": "0", "bpm": 120.0}, {"beat": "3/2", "bpm": 90.0}]
    proposed = imported.json()
    assert proposed == {"bpm": 120, "first": -0.125, "confirmed": False, "tempo_map": expected}
    assert client.get(f"/api/projects/{pid}").json()["timing"] is None
    assert client.post(f"{route}/import", files=files, data={"slot": "4"}).json()["bpm"] == 160
    assert client.post(f"{route}/import", files=files, data={"slot": "6"}).status_code == 422
    for malformed in (expected[::-1], [expected[0], {**expected[1], "beat": "1/0"}]):
        assert client.put(route, json={**proposed, "tempo_map": malformed}).status_code == 400
    confirmed = client.put(route, json={**proposed, "confirmed": True})
    assert confirmed.status_code == 200, confirmed.text
    assert client.get(f"/api/projects/{pid}").json()["timing"] == {**proposed, "confirmed": True}


def test_detect_timing_route(client, tmp_path):
    from tools.make_test_song import make, write_mp3
    mp3 = tmp_path / "d.mp3"
    write_mp3(make(150, 1.0, 24, seed=2), mp3)
    pid = upload(client, mp3).json()["id"]
    r = client.post(f"/api/projects/{pid}/detect-timing")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["bpm"] == 150 and abs(d["first"] - 1.0) < 0.005
    assert d["candidates"][0]["relation"] == "chosen"
    # cached, and the project's own timing is untouched
    assert client.post(f"/api/projects/{pid}/detect-timing").json() == d
    assert client.get(f"/api/projects/{pid}").json()["timing"] is None


def test_detect_passage_tempo_only_reads_the_requested_section(client, tmp_path, monkeypatch):
    import numpy as np

    from backend.api import analysis

    audio = tmp_path / "passage.mp3"
    subprocess.run([config.FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "sine=frequency=440:duration=12", str(audio)], check=True)
    project = upload(client, audio).json()
    route = f"/api/projects/{project['id']}"
    timing = client.put(route + "/timing", json={"bpm": 120, "first": 0}).json()["timing"]
    cached = {"timing": {"bpm": 120, "version": analysis.tempo.VERSION}}
    analysis.save_analysis(project["id"], cached)
    samples = np.arange(1200, dtype=np.float32)
    monkeypatch.setattr(analysis.loader, "read_wav", lambda _: (samples, 100))

    def detect(selected, sample_rate, *, separate, passage):
        assert passage and not separate
        np.testing.assert_array_equal(selected, samples[250:1000])
        assert sample_rate == 100
        return analysis.tempo.TimingResult(
            bpm=157, first=0.1, beat_phase=0.1,
            candidates=[analysis.tempo.Candidate(157, 3.9, "chosen")],
            confidence={"tempo": 0.7},
        )

    monkeypatch.setattr(analysis.tempo, "detect", detect)
    measure = route + "/detect-passage-tempo"
    assert client.post(measure, params={"start": 2.5, "end": 4}).status_code == 422
    assert client.post(measure, params={"start": 2.5, "end": 14}).status_code == 422
    measured = client.post(measure, params={"start": 2.5, "end": 10})
    assert measured.status_code == 200, measured.text
    assert measured.json() == {"start": 2.5, "end": 10, "bpm": 157, "confidence": 0.7,
                               "candidates": [{"bpm": 157, "relation": "chosen"}]}
    assert client.get(route).json()["timing"] == timing
    assert analysis.load_analysis(project["id"]) == cached


def test_suggest_tempo_changes_preserves_saved_timing(client, mp3, monkeypatch):
    from backend.api import analysis

    project = upload(client, mp3).json()
    route = f"/api/projects/{project['id']}"
    saved = client.put(route + "/timing", json={"bpm": 120, "first": 0}).json()["timing"]
    monkeypatch.setattr(analysis.tempo, "suggest_changes",
                        lambda y, sr: [analysis.tempo.TempoChangeSuggestion(0.5, 1.5, 120, 157)])

    response = client.post(route + "/suggest-tempo-changes")
    assert response.status_code == 200, response.text
    assert response.json() == {"suggestions": [{"start": 0.5, "end": 1.5, "before_bpm": 120, "after_bpm": 157}]}
    assert client.get(route).json()["timing"] == saved


def test_generation_setup_reports_optional_files_independently(client, tmp_path, monkeypatch):
    from backend.api import generate

    model = tmp_path / "trained.json"
    motifs = tmp_path / "motifs.sqlite3"
    festival = tmp_path / "festival.sqlite3"
    monkeypatch.setattr(generate, "find_spec", lambda _: object())
    monkeypatch.setattr(config, "COMPOSER_MODEL", model)
    monkeypatch.setattr(config, "MOTIF_LIBRARY", motifs)
    monkeypatch.setattr(config, "FESTIVAL_LIBRARY", festival)
    route = "/api/generation-setup"

    motifs.touch()
    assert client.get(route).json() == {
        "composer_installed": True, "motif_library": True, "festival_library": False, "trained_timing": False,
    }
    model.touch()
    festival.touch()
    assert client.get(route).json() == {
        "composer_installed": True, "motif_library": True, "festival_library": True, "trained_timing": True,
    }


def test_fresh_install_generates_and_exports_with_starter_patterns(client, mp3, tmp_path, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile

    from astrodx.chart.maidata import read_maidata

    monkeypatch.setattr(config, "COMPOSER_MODEL", tmp_path / "missing-model.json")
    monkeypatch.setattr(config, "MOTIF_LIBRARY", tmp_path / "missing-library.sqlite3")
    route = f"/api/projects/{upload(client, mp3).json()['id']}"
    confirmed = client.put(route + "/timing", json={"bpm": 120, "first": 0, "confirmed": True})
    assert confirmed.is_success, confirmed.text
    generated = client.post(route + "/generate", json={"level": "13+", "slot": 5})
    assert generated.is_success, generated.text
    assert generated.json()["report"]["pattern_source"] == "starter"
    exported = client.get(route + "/export.adx")
    assert exported.is_success, exported.text
    with ZipFile(BytesIO(exported.content)) as archive:
        audio = next(name for name in archive.namelist() if name.endswith("/track.mp3"))
        chart = next(name for name in archive.namelist() if name.endswith("/maidata.txt"))
        assert archive.read(audio) == mp3.read_bytes()
        document = read_maidata(archive.read(chart).decode("utf-8"))
    difficulty, = document.difficulties
    assert difficulty.level == "13+"
    assert document.parse(difficulty).chart.notes


def test_generate_trained_without_model(client, tmp_path, monkeypatch):
    """An explicit trained request needs a model even when other modes are available."""
    monkeypatch.setattr(config, "COMPOSER_MODEL", tmp_path / "missing-model.json")
    library = tmp_path / "patterns.sqlite3"
    library.touch()
    monkeypatch.setattr(config, "MOTIF_LIBRARY", library)
    from tools.make_test_song import make, write_mp3
    mp3 = tmp_path / "g.mp3"
    write_mp3(make(150, 1.0, 16, seed=7), mp3)
    pid = upload(client, mp3).json()["id"]
    assert client.post(f"/api/projects/{pid}/generate", json={"level": "14"}).status_code == 400  # timing
    client.put(f"/api/projects/{pid}/timing", json={"bpm": 150, "first": 1.0})
    assert client.post(f"/api/projects/{pid}/generate", json={"level": "99"}).status_code == 400
    failed = client.post(f"/api/projects/{pid}/generate", json={"timing_method": "trained"})
    assert failed.status_code == 503
    assert "Audio rules" in failed.json()["detail"]
    assert client.get(f"/api/projects/{pid}/generated").json() is None
    assert client.get(f"/api/projects/{pid}/export.zip").status_code == 404


def test_old_project_with_section_levels_still_loads(client, mp3):
    """project.json files written before C0 have a section_levels field."""
    import json
    from backend import storage
    pid = upload(client, mp3).json()["id"]
    f = storage.project_dir(pid) / "project.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["section_levels"] = {"12": "peak"}
    f.write_text(json.dumps(d), encoding="utf-8")
    r = client.get(f"/api/projects/{pid}")
    assert r.status_code == 200 and "section_levels" not in r.json()


@pytest.mark.parametrize(("timing_method", "has_model", "used_model"), [
    ("trained", True, True), ("audio_rules", True, False),
    ("auto", True, True), (None, False, False),
])
def test_compose_preview_report_feedback_and_adx(client, mp3, tmp_path, monkeypatch,
                                                timing_method, has_model, used_model):
    import io
    import zipfile

    from astrodx.compose import pipeline
    from backend import storage

    model = tmp_path / "model.json"
    library = tmp_path / "patterns.sqlite3"
    if has_model:
        model.touch()
    library.touch()
    monkeypatch.setattr(config, "COMPOSER_MODEL", model)
    monkeypatch.setattr(config, "MOTIF_LIBRARY", library)
    report = {"note_count": 1, "audio_duration_seconds": 3.0, "seed": 0}
    draft = pipeline.Draft(
        "&title=Preview test\n&first=0\n&lv_5=13+\n&inote_5=(120){8}1,,,(90){8},\nE",
        [{"t": 0.0, "end": 0.0, "buttons": [1], "kinds": ["tap"], "break": False}],
        report, {"report": report, "when": {"moments": []}},
    )
    def compose_with_tempo(*args, **kwargs):
        assert kwargs["model"] == (model if used_model else None)
        assert kwargs["automatic_timing"] is (timing_method in (None, "auto"))
        assert kwargs["tempo"] == [(Fraction(0), 120), (Fraction(3, 2), 90)]
        assert kwargs["density_ramps"] == [(0.5, 1.5, 0.0, 1.75)]
        if kwargs["seed"]:
            reroll_report = {**report, "seed": kwargs["seed"]}
            return pipeline.Draft(draft.text.replace("{8}1,", "{8}2,"),
                                  [{**draft.preview[0], "buttons": [2]}], reroll_report,
                                  {**draft.trace, "report": reroll_report})
        return draft

    monkeypatch.setattr(pipeline, "compose", compose_with_tempo)

    pid = upload(client, mp3, title="Preview test").json()["id"]
    timing = {"bpm": 120, "first": 0, "tempo_map": [{"beat": "0", "bpm": 120}, {"beat": "3/2", "bpm": 90}]}
    assert client.put(f"/api/projects/{pid}/timing", json=timing).status_code == 200
    route = f"/api/projects/{pid}/generate"
    pacing = {"start": 0.5, "end": 1.5, "begin": 0.0, "finish": 1.75}
    invalid = client.post(route, json={"density_ranges": [{**pacing, "start": 2.0}]})
    assert invalid.status_code == 422
    assert client.post(route, json={"density_ranges": [{**pacing, "finish": 2.01}]}).status_code == 422
    request = {"level": "13+", "density_ranges": [pacing]}
    if timing_method is not None:
        request["timing_method"] = timing_method
    generated = client.post(route, json=request)
    assert generated.status_code == 200, generated.text
    current = generated.json()
    assert current["notes"] == draft.preview
    assert current["density_ranges"] == [pacing]
    assert current["timing_method"] == (timing_method or "auto")
    assert "trace" not in current and "maidata" not in current
    assert client.get(f"/api/projects/{pid}/generated").json() == current
    assert client.get(f"/api/projects/{pid}/generation-report").json() == draft.trace
    feedback = f"/api/projects/{pid}/generation-feedback"
    assert client.get(feedback).json() == []
    assert client.post(feedback, json={"draft_id": "old", "seconds": 1, "note": "Test"}).status_code == 409
    first_note = client.post(feedback, json={"draft_id": current["draft_id"], "seconds": 1,
                                             "note": "Drop lands \u2028 good accent"})
    assert first_note.status_code == 200
    assert client.get(feedback).json() == [first_note.json()]
    downloaded = client.get(f"/api/projects/{pid}/export.adx")
    assert downloaded.status_code == 200
    assert "Preview%20test.adx" in downloaded.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(downloaded.content)) as bundle:
        assert bundle.read("Preview test/maidata.txt").decode("utf-8") == draft.text
        assert bundle.read("Preview test/track.mp3") == mp3.read_bytes()

    assert client.patch(f"/api/projects/{pid}", json={"artist": "音楽家 / Composer"}).status_code == 200
    updated = client.get(f"/api/projects/{pid}/export.adx")
    assert updated.status_code == 200
    with zipfile.ZipFile(io.BytesIO(updated.content)) as bundle:
        expected = draft.text.replace("&title=Preview test\n", "&title=Preview test\n&artist=音楽家 / Composer\n")
        assert bundle.read("Preview test/maidata.txt").decode("utf-8") == expected

    assert client.put(f"/api/projects/{pid}/timing", json={**timing, "first": 0.125}).status_code == 200
    assert client.get(f"/api/projects/{pid}/generated").json() is None
    stale = client.get(f"/api/projects/{pid}/export.adx")
    assert stale.status_code == 409 and "timing changed" in stale.json()["detail"]
    assert client.put(f"/api/projects/{pid}/timing", json=timing).status_code == 200
    assert client.get(f"/api/projects/{pid}/generated").json() == current

    rerolled = client.post(route, json={**request, "seed": 1}).json()
    assert rerolled["draft_id"] != current["draft_id"]
    second_note = client.post(feedback, json={"draft_id": rerolled["draft_id"], "seconds": 1.5,
                                              "note": "Try this version"})
    assert second_note.status_code == 200
    history = storage.project_dir(pid) / "generation-feedback.jsonl"
    with history.open("ab") as out:
        out.write(b'{"note":"\xe2')
    assert client.put(f"/api/projects/{pid}/timing", json={**timing, "first": 0.125}).status_code == 200
    assert client.get(f"/api/projects/{pid}/generated").json() is None
    assert client.get(feedback).json() == [second_note.json(), first_note.json()]
    assert first_note.json()["draft_available"] and second_note.json()["draft_available"]

    def reviewed(draft_id):
        return client.get(f"/api/projects/{pid}/reviewed-drafts/{draft_id}/export.adx")

    def preview(draft_id):
        return client.get(f"/api/projects/{pid}/reviewed-drafts/{draft_id}")

    earlier = preview(current["draft_id"])
    later = preview(rerolled["draft_id"])
    assert earlier.status_code == later.status_code == 200
    assert earlier.json() == {"draft_id": current["draft_id"], "seed": 0, "level": "13+",
                              "timing": {"bpm": 120, "first": 0, "tempo_map": timing["tempo_map"]},
                              "notes": current["notes"]}
    assert later.json() == {"draft_id": rerolled["draft_id"], "seed": 1, "level": "13+",
                            "timing": {"bpm": 120, "first": 0, "tempo_map": timing["tempo_map"]},
                            "notes": rerolled["notes"]}
    assert preview("f" * 32).status_code == 404
    assert preview("unknown").status_code == 404

    first_export = reviewed(current["draft_id"])
    second_export = reviewed(rerolled["draft_id"])
    assert first_export.status_code == second_export.status_code == 200
    assert f'Seed%200%20-%20{current["draft_id"][:8]}' in first_export.headers["content-disposition"]
    assert f'Seed%201%20-%20{rerolled["draft_id"][:8]}' in second_export.headers["content-disposition"]
    for export, expected_chart in [(first_export, draft.text), (second_export, expected.replace("{8}1,", "{8}2,"))]:
        with zipfile.ZipFile(io.BytesIO(export.content)) as bundle:
            assert bundle.testzip() is None
            chart_path = next(name for name in bundle.namelist() if name.endswith("/maidata.txt"))
            assert bundle.read(chart_path).decode("utf-8") == expected_chart
            assert bundle.read(chart_path.replace("maidata.txt", "track.mp3")) == mp3.read_bytes()
    assert reviewed("f" * 32).status_code == 404
    assert reviewed("unknown").status_code == 404

    assert client.put(f"/api/projects/{pid}/timing", json=timing).status_code == 200
    recovered = client.post(feedback, json={"draft_id": rerolled["draft_id"], "seconds": 2,
                                             "note": "Saved after recovery"})
    assert recovered.status_code == 200
    assert client.get(feedback).json() == [recovered.json(), second_note.json(), first_note.json()]


def test_sections_draft_fix_and_reset(client, mp3):
    import json

    from backend import storage
    from backend.api import sections

    pid = upload(client, mp3).json()["id"]
    assert client.get(f"/api/projects/{pid}/sections").json()["can_analyse"] is False
    assert client.post(f"/api/projects/{pid}/sections/analyse").status_code == 400
    assert client.put(f"/api/projects/{pid}/timing", json={"bpm": 120.0, "first": 0.0, "confirmed": True}).status_code == 200
    state = client.get(f"/api/projects/{pid}/sections").json()
    assert state["state"] == "none" and state["can_analyse"] is True
    body = {"sections": [{"name": "intro", "start_bar": 0}]}
    assert client.put(f"/api/projects/{pid}/sections", json=body).status_code == 409    # nothing analysed yet

    (storage.project_dir(pid) / "sections-analysis.json").write_text(json.dumps({
        "timing": {"bpm": 120.0, "first": 0.0}, "bar_starts": [2.0 * n for n in range(8)], "fake_quiet": [],
        "sections": [{"name": "intro", "start_bar": 0}, {"name": "peak", "start_bar": 4}]}), encoding="utf-8")
    state = client.get(f"/api/projects/{pid}/sections").json()
    assert state["state"] == "ready" and state["yours"] is None and len(state["draft"]) == 2

    fixed = {"sections": [{"name": "low", "start_bar": 0}, {"name": "build", "start_bar": 2}, {"name": "peak", "start_bar": 4}]}
    assert client.put(f"/api/projects/{pid}/sections", json=fixed).json()["yours"] == fixed["sections"]
    for bad in ([{"name": "low", "start_bar": 1}], [{"name": "loud", "start_bar": 0}],
                [{"name": "low", "start_bar": 0}, {"name": "mid", "start_bar": 8}]):
        assert client.put(f"/api/projects/{pid}/sections", json={"sections": bad}).status_code == 422
    project = storage.load_project(pid)
    stored = sections.labelling(pid, project)
    assert stored["source"] == "yours" and stored["bar_count"] == 8

    assert client.delete(f"/api/projects/{pid}/sections").json()["yours"] is None
    assert sections.labelling(pid, project)["source"] == "draft"
    # a new grid makes the old bars meaningless
    client.put(f"/api/projects/{pid}/timing", json={"bpm": 121.0, "first": 0.0, "confirmed": True})
    assert client.get(f"/api/projects/{pid}/sections").json()["state"] == "none"
    assert client.post(f"/api/projects/{pid}/generate", json={"use_sections": True}).status_code == 409

"""The autochart engine's checks on a bare clone: no data/ folder, only the files in autochart/models/."""
import ast
import importlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from autochart import check, corpus, energy, feel, playability, simai, spins

ROOT = Path(__file__).resolve().parent.parent
MODULES = {p.stem for p in (ROOT / "autochart").glob("*.py")} - {"__init__", "__main__"}


@pytest.fixture(autouse=True)
def bare(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "DATA", str(tmp_path / "data"))


def chart(*bars):
    return simai.parse_chart("(120)" + "\n".join(bars) + "\nE")[0]


LIGHT = "{4}1,5,2,6,"
HEAVY = "{16}1,8,2,7,1,8,2,7,3,6,4,5,3,6,4/5,,"
SONG = [LIGHT] * 12 + ["{8}1/8,3,2/7,4,1/8,5,3h[4:1],,", "{4}1-5[4:1],,8,2,"] * 6 + [HEAVY] * 12


def names_used(path):
    """(module, attribute) for every autochart module a file imports by name and reads something from."""
    tree, seen = ast.parse(path.read_text(encoding="utf-8")), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module == "autochart" or (node.level == 1 and not node.module)):
            seen.update({alias.asname or alias.name: alias.name for alias in node.names if alias.name in MODULES})
    stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    stored |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in seen and node.value.id not in stored:
            yield seen[node.value.id], node.attr


@pytest.mark.parametrize("folder", ["autochart", "tools", "backend/api"])
def test_everything_a_module_calls_in_another_exists(folder):
    """feel.py once lost a dozen functions other modules used; the generator crashed and the checker skipped them."""
    lost = {f"{path.name}: {module}.{name}" for path in (ROOT / folder).glob("*.py") for module, name in names_used(path)
            if not hasattr(importlib.import_module("autochart." + module), name)}
    assert not lost


def test_models_come_from_data_first_then_from_the_repository(tmp_path):
    shipped = Path(corpus.find("feel_ref.json"))
    assert shipped.parent.name == "models" and shipped.is_file()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "feel_ref.json").write_text("{}")
    assert Path(corpus.find("feel_ref.json")).parent.name == "data"
    assert Path(corpus.find("library.pkl")).parent.name == "data"      # not shipped: named where it has to be built


def test_report_on_a_bare_clone_names_what_it_could_not_check():
    report = playability.report(chart(*SONG), "13+", first=1.5)
    assert 5 < report["estimate"] < 16 and 10 < report["plays_like"] < 16
    assert len(report["checks"]["rows"]) > 30
    assert report["checks"]["outside_ref"]["median"] < 5            # 5.5 with the three placement rows a bare clone lacks
    assert [x["part"] for x in report["skipped"]] == ["checks: note placement"]
    json.dumps(report, default=playability.plain)
    assert any("Not checked: checks: note placement" in line for line in playability.lines(report))


def test_a_check_that_breaks_is_reported(monkeypatch):
    before = check.report(chart(*SONG), "13")
    assert any(row["key"] == "share_212" for row in before["rows"])
    monkeypatch.delattr(feel, "presses")
    after = check.report(chart(*SONG), "13")
    assert not any(row["key"] == "share_212" for row in after["rows"])
    assert "tilt, repeats, slide chains" in [x["part"] for x in after["missing"]]


@pytest.mark.parametrize("level, compared", [("10", "13"), ("13+", "13+"), ("15", "15")])
def test_levels_without_references_say_what_they_were_compared_with(level, compared):
    report = playability.report(chart(*SONG), level)
    assert report["compared_with"] == compared
    assert ("tiring" in [x["part"] for x in report["skipped"]]) == (level == "15")      # too few popular 15s


def test_empty_chart():
    assert playability.report([], "13")["skipped"][0]["part"] == "everything"


@pytest.mark.parametrize("after, transfer", [("3/7", True), ("5", False)])
def test_transfer_spin_is_a_spin_with_a_pair_right_after(after, transfer):
    notes = chart("{32}1,2,3,4,,," + after + "," * 26, "{4}1,8,1,8,")
    found, = spins.spins(notes)
    assert found["seq"] == [1, 2, 3, 4]
    assert bool(found["end"] or found["next"]) == transfer
    assert len(spins.transfers(notes)) == transfer


def song(path, loud_bars):
    """120 BPM: soft bars with one quiet click a beat, loud ones with noise bursts on every 16th."""
    sr, rng, out = 22050, np.random.default_rng(1), []
    for loud in loud_bars:
        bar = 0.01 * np.sin(2 * np.pi * 220 * np.arange(2 * sr) / sr)
        for hit in range(16 if loud else 4):
            a = hit * len(bar) // (16 if loud else 4)
            bar[a:a + 900] += (0.7 if loud else 0.05) * rng.standard_normal(900) * np.linspace(1, 0, 900)
        out.append(bar)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(np.concatenate(out), -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def test_load_is_compared_with_the_music(tmp_path):
    shape = [False] * 12 + [True] * 12
    track = song(tmp_path / "song.wav", shape)
    follows = energy.compare(chart(*[HEAVY if loud else LIGHT for loud in shape]), track, 0.0)
    against = energy.compare(chart(*[LIGHT if loud else HEAVY for loud in shape]), track, 0.0)
    assert follows["r"] > 0.8 and follows["ratio"] > 2 and not energy.steps(follows)
    assert against["r"] < -0.8 and against["ratio"] < 0.6
    (bar, rises, before, after), = energy.steps(against)
    assert bar == 12 and rises and before > after
    assert energy.compare(chart(LIGHT, LIGHT), track, 0.0) is None


def test_load_counts_pairs_and_traces():
    edges = np.array([0.0, 2.0])
    single, pair = (energy.load(chart(bar), edges)[0] for bar in ("{4}1,5,2,6,", "{4}1/8,5/4,2/7,6/3,"))
    assert pair == pytest.approx(2 * single)
    assert energy.load(chart("{4}1-5[4:1],,,,"), edges)[0] == pytest.approx((1 + 1) / 2)

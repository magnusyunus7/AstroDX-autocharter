"""Build an importable AstroDX ZIP from a verified spatial arrangement."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import zipfile
from fractions import Fraction
from math import isfinite
from pathlib import Path

import numpy as np

from astrodx.audio.command import FEATURE_VERSION
from astrodx.chart.ir import same_notes
from astrodx.chart.maidata import Difficulty, Maidata, read_maidata

from .layout import arrange
from .rules import musical_end


def _audio_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def from_cache(path, audio):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
        duration = float(metadata["duration_seconds"])
        cutoff = musical_end(archive["frame_seconds"], archive["rms"], duration)
    identity = metadata["identity"]
    if identity["feature_version"] != FEATURE_VERSION:
        raise ValueError("the timing cache version is unsupported")
    if audio.suffix.lower() != ".mp3" or identity["audio_sha256"] != _audio_hash(audio):
        raise ValueError("supply the same MP3 used to create the timing cache")
    tempo = [(Fraction(beat), float(bpm)) for beat, bpm in identity["tempo_map"]]
    return tempo, float(identity["first_seconds"]), duration, cutoff


def level_text(level):
    if not isfinite(level) or level <= 0:
        raise ValueError("expected a positive finite chart level")
    return f"{int(level)}+" if level % 1 == 0.5 else f"{level:g}"


def export_text(title, slot, level, timed):
    title = " ".join(title.split())
    if not title or not 1 <= slot <= 6:
        raise ValueError("provide a level title and a difficulty slot from 1 to 6")
    level = level_text(level)
    document = Maidata("", title, timed.first, None, ())
    text = document.export_difficulty(Difficulty(slot, level, ""), timed)
    decoded = read_maidata(text)
    [difficulty] = decoded.difficulties
    check = decoded.parse(difficulty)
    if (decoded.title != title or decoded.first != timed.first or difficulty.slot != slot
            or difficulty.level != level or check.chart.tempo != timed.chart.tempo
            or not same_notes(check.chart.notes, timed.chart.notes)):
        raise ValueError("maidata verification changed its chart or metadata")
    return text


def pack(path, title, audio, text, jacket=None):
    if path.suffix.lower() not in {".zip", ".adx"}:
        raise ValueError("choose a .adx or .zip output path")
    folder = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title).strip(" .")[:80] or "AstroDX draft"
    if folder.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                                        *(f"LPT{i}" for i in range(1, 10))}:
        folder += " - AstroDX"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{folder}/maidata.txt", text)
            archive.write(audio, f"{folder}/track.mp3", compress_type=zipfile.ZIP_STORED)
            if jacket:
                extension = jacket.suffix.lower()
                if extension not in {".png", ".jpg", ".jpeg"}:
                    raise ValueError("jacket must be PNG or JPEG")
                archive.write(jacket, f"{folder}/bg" + (".png" if extension == ".png" else ".jpg"))
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise ValueError("AstroDX ZIP failed its integrity check")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what_plan", type=Path)
    parser.add_argument("timing_cache", type=Path, help="Phase 1 .npz for the same audio")
    parser.add_argument("audio", type=Path, help="the original MP3")
    parser.add_argument("--title", help="draft title displayed in AstroDX")
    parser.add_argument("--slot", type=int, choices=range(1, 7), default=5)
    parser.add_argument("--out", required=True, type=Path, help="AstroDX .adx or .zip archive")
    parser.add_argument("--report", type=Path, help="arrangement diagnostics JSON")
    args = parser.parse_args()
    try:
        inputs = {path.resolve() for path in (args.what_plan, args.timing_cache, args.audio)}
        if args.out.resolve() in inputs or (args.report and args.report.resolve() in inputs | {args.out.resolve()}):
            raise ValueError("keep the output paths separate from the inputs")
        plan = json.loads(args.what_plan.read_text(encoding="utf-8"))
        title = " ".join((args.title or f'{plan["source"]} - AstroDX draft').split())
        if not title:
            raise ValueError("provide a nonempty chart title")
        tempo, first, duration, cutoff = from_cache(args.timing_cache, args.audio)
        timed, diagnostic = arrange(plan, tempo, first, duration, song_end=cutoff)
        text = export_text(title, args.slot, float(plan["level"]), timed)
        pack(args.out, title, args.audio, text)
        report = {
            "title": title, "level": level_text(float(plan["level"])), "slot": args.slot,
            "tempo_map": [[str(beat), bpm] for beat, bpm in tempo], "first_seconds": first,
            "simai_round_trip_passed": True, **diagnostic,
        }
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key != "adjustments"}, ensure_ascii=False))
        print(f'{len(diagnostic["adjustments"])} arrangement adjustments', file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.exit(1, f"WHERE failed: {error}\n")


if __name__ == "__main__":
    main()

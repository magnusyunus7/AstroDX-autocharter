"""Build a corpus manifest without modifying the source songs."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

from astrodx.chart.maidata import read_maidata

from .alignment import SAMPLE_RATE, assess, decode_audio, onset_envelope, write_trace


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _title_key(title: str) -> str:
    title = unicodedata.normalize("NFKC", title).casefold().strip()
    title = re.sub(r"\s*\[(?:dx|std)\]\s*$", "", title)
    return " ".join(title.split())


def assign_splits(songs: list[dict]) -> None:
    """Keep chart versions, exact audio duplicates and declared aliases together."""
    parents = list(range(len(songs)))
    owners: dict[tuple[str, str], int] = {}

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, song in enumerate(songs):
        for family, key in (
            ("title", _title_key(song["title"])),
            ("audio", song["audio_sha256"]),
            ("alias", song["song_group"]),
        ):
            if key:
                first = owners.setdefault((family, key), index)
                parents[root(index)] = root(first)

    groups: dict[int, list[dict]] = {}
    for index, song in enumerate(songs):
        groups.setdefault(root(index), []).append(song)
    for group in groups.values():
        aliases = sorted(song["song_group"] for song in group if song["song_group"])
        group_key = "alias:" + aliases[0] if aliases else "title:" + min(
            _title_key(song["title"]) for song in group
        )
        digest = hashlib.sha256(group_key.encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100
        split = "test" if bucket < 5 else "validation" if bucket < 10 else "train"
        for song in group:
            song["split_group"] = digest[:16]
            song["split"] = split


def _audit_chart(document, difficulty, envelope, duration, *, repair: bool, trace_path) -> dict:
    result = {"slot": difficulty.slot, "level": difficulty.level}
    try:
        timed = document.parse(difficulty, repair=repair)
    except (ValueError, OverflowError) as exc:
        return {**result, "status": "parse_error", "error": str(exc)}
    if not timed.chart.notes:
        return {**result, "status": "empty_chart", "issues": timed.issues}
    try:
        exported = read_maidata(document.export_difficulty(difficulty, timed))
        if exported.first != document.first or exported.difficulties[0].level != difficulty.level:
            raise ValueError("round-trip changed maidata metadata")
    except (ValueError, OverflowError) as exc:
        return {**result, "status": "roundtrip_error", "error": str(exc), "issues": timed.issues}

    tempo = timed.chart.tempo
    result = {
        **result,
        "status": "roundtrip_pass",
        "note_count": len(timed.chart.notes),
        "issues": timed.issues,
        "tempo_map": [{"beat": str(beat), "bpm": bpm} for beat, bpm in tempo],
        "alignment_status": "needs_audio" if envelope is None else "needs_review",
    }
    if envelope is not None:
        beats = sorted({note.beat for note in timed.chart.notes})
        times = [timed.audio_seconds(beat) for beat in beats]
        result["alignment"] = assess(envelope, times, duration, max(bpm for _, bpm in tempo))
        result["alignment"]["offset_provided"] = timed.first is not None
        if trace_path is not None:
            beat_times = [timed.audio_seconds(Fraction(beat)) for beat in range(int(beats[-1]) + 1)]
            tempo_times = [timed.audio_seconds(beat) for beat, _ in tempo]
            write_trace(trace_path, envelope, times, beat_times, tempo_times)
            result["trace_file"] = trace_path.name
    return result


def audit(root: Path, *, ffmpeg: str, source: str, license_name: str,
          aliases: dict[str, str], repair: bool = False,
          trace_dir: Path | None = None, trace_level: str = "13+") -> dict:
    songs = []
    for path in sorted(root.rglob("maidata.txt")):
        folder = path.parent
        relative = folder.relative_to(root).as_posix()
        audio_path = next((folder / name for name in ("track.mp3", "track.wav")
                           if (folder / name).is_file()), None)
        song = {
            "song_id": hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16],
            "song_group": aliases.get(relative),
            "title": folder.name,
            "source": source,
            "license": license_name,
            "chart": path.relative_to(root).as_posix(),
            "audio": audio_path.relative_to(root).as_posix() if audio_path else None,
            "audio_sha256": None,
            "charts": [],
            "errors": [],
        }
        songs.append(song)
        try:
            song["chart_sha256"] = _sha256(path)
            document = read_maidata(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            song["errors"].append({"stage": "maidata", "error": str(exc)})
            continue
        if not document.difficulties:
            song["errors"].append({"stage": "maidata", "error": "no difficulty bodies found"})
        song["title"] = document.title or song["title"]
        song["first_seconds"] = document.first
        envelope, duration = None, None
        if audio_path is None:
            song["errors"].append({"stage": "audio", "error": "no track.mp3 or track.wav"})
        else:
            try:
                song["audio_sha256"] = _sha256(audio_path)
                audio = decode_audio(audio_path, ffmpeg)
                duration = len(audio) / SAMPLE_RATE
                envelope = onset_envelope(audio)
                song["analysis_sample_rate_hz"] = SAMPLE_RATE
                song["audio_duration_seconds"] = round(duration, 6)
            except (OSError, ValueError) as exc:
                song["errors"].append({"stage": "audio", "error": str(exc)})
        song["charts"] = [
            _audit_chart(
                document, item, envelope, duration, repair=repair,
                trace_path=(trace_dir / f"{song['song_id']}-{item.slot}.csv"
                            if trace_dir is not None and item.level == trace_level else None),
            )
            for item in document.difficulties
        ]
    assign_splits(songs)
    chart_status = Counter(chart["status"] for song in songs for chart in song["charts"])
    errors = sum(len(song["errors"]) for song in songs)
    return {
        "schema_version": 1,
        "summary": {"song_count": len(songs), "source_errors": errors, "chart_status": chart_status},
        "songs": songs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="root containing maidata.txt and paired tracks")
    parser.add_argument("--out", required=True, type=Path, help="destination for the JSON report")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable or path")
    parser.add_argument("--source", required=True, help="provenance label or source URL")
    parser.add_argument("--license", default="unknown", help="known terms for the input corpus")
    parser.add_argument("--aliases", type=Path, help="JSON mapping relative song folders to group IDs")
    parser.add_argument("--traces", type=Path, help="directory for alignment time-series CSV files")
    parser.add_argument("--trace-level", default="13+", help="difficulty to export traces for")
    parser.add_argument("--repair", action="store_true", help="try the inherited known-typo repairs")
    args = parser.parse_args()
    if not args.corpus.is_dir():
        parser.error("corpus must be an existing directory")
    try:
        aliases = json.loads(args.aliases.read_text(encoding="utf-8-sig")) if args.aliases else {}
    except (OSError, ValueError) as exc:
        parser.error(f"could not load aliases: {exc}")
    if not isinstance(aliases, dict) or not all(isinstance(value, str) and value.strip()
                                               for value in aliases.values()):
        parser.error("aliases must map relative song folders to nonempty string IDs")
    report = audit(args.corpus, ffmpeg=args.ffmpeg, source=args.source,
                   license_name=args.license, aliases=aliases, repair=args.repair,
                   trace_dir=args.traces, trace_level=args.trace_level)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(json.dumps(summary))
    statuses = summary["chart_status"]
    if not statuses or summary["source_errors"] or set(statuses) - {"roundtrip_pass", "empty_chart"}:
        return 1
    return 0 if statuses["roundtrip_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

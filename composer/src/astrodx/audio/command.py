"""Extract and cache Phase 1 features from an audio file and verified timing."""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from fractions import Fraction
from math import isfinite
from pathlib import Path

import numpy as np

from astrodx.dataset.alignment import FRAME_SECONDS, SAMPLE_RATE, decode_audio

from .features import extract_dsp, propose_sections
from .mert import checkpoint_digest, extract_mert
from .timing import beat_grid, chart_timing

FEATURE_VERSION = 1


def _audio_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_cache(path: Path, identity: dict) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata_json"].item()))
            if metadata["identity"] == identity:
                return metadata
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    return None


def _write_cache(path: Path, metadata: dict, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, metadata_json=json.dumps(metadata), **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_features(audio_path: Path, out: Path, tempo, first: float, *, ffmpeg: str,
                   mert_model: Path | None = None, device: str = "cpu") -> tuple[dict, bool]:
    identity = {
        "feature_version": FEATURE_VERSION,
        "audio_sha256": _audio_digest(audio_path),
        "first_seconds": first,
        "tempo_map": [[str(beat), bpm] for beat, bpm in tempo],
        "encoder": {"name": "mert-last-layer", "sha256": checkpoint_digest(mert_model), "device": device}
        if mert_model else None,
    }
    cached = _read_cache(out, identity)
    if cached is not None:
        return cached, True
    audio = decode_audio(audio_path, ffmpeg)
    duration = len(audio) / SAMPLE_RATE
    beats = beat_grid(tempo, first, duration)
    dsp = extract_dsp(audio)
    sections = propose_sections(dsp, beats, duration)
    arrays = {**dsp, **beats, **sections}
    if mert_model:
        arrays.update(extract_mert(audio_path, ffmpeg, mert_model, device))
    metadata = {
        "identity": identity,
        "duration_seconds": duration,
        "dsp_sample_rate_hz": SAMPLE_RATE,
        "dsp_frame_seconds": FRAME_SECONDS,
        "frame_count": len(dsp["frame_seconds"]),
        "beat_count": len(beats["beat_seconds"]),
        "tempo_marker_seconds": beats["tempo_seconds"].tolist(),
        "section_seconds": sections["section_seconds"].tolist(),
        "embedding_shape": list(arrays["embeddings"].shape) if mert_model else None,
    }
    _write_cache(out, metadata, arrays)
    return metadata, False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="output .npz feature cache")
    timing = parser.add_mutually_exclusive_group(required=True)
    timing.add_argument("--maidata", type=Path, help="use the selected chart's tempo map")
    timing.add_argument("--bpm", type=float, help="manually verified constant BPM")
    parser.add_argument("--slot", type=int, default=5, help="maidata difficulty slot")
    parser.add_argument("--offset", type=float, help="verified chart beat-zero time in audio seconds")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--mert-model", type=Path, help="local MERT model snapshot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    safe_inputs = {args.audio.resolve()}
    if args.maidata:
        safe_inputs.add(args.maidata.resolve())
    if args.out.suffix.lower() != ".npz" or args.out.resolve() in safe_inputs:
        parser.error("choose a separate .npz output file")
    try:
        if args.maidata:
            first, tempo = chart_timing(args.maidata, args.slot)
            first = 0.0 if first is None else first
        else:
            first, tempo = None, [(Fraction(0), args.bpm)]
        first = args.offset if args.offset is not None else first
        if first is None or not isfinite(first):
            parser.error("provide a finite --offset with manual timing")
        if args.bpm is not None and (not isfinite(args.bpm) or args.bpm <= 0):
            parser.error("--bpm must be positive and finite")
        metadata, hit = build_features(args.audio, args.out, tempo, first, ffmpeg=args.ffmpeg,
                                       mert_model=args.mert_model, device=args.device)
    except (OSError, ValueError, RuntimeError, OverflowError) as exc:
        parser.exit(1, f"Feature extraction failed: {exc}\n")
    print(json.dumps({"cache": "hit" if hit else "written", **metadata}, indent=2))


if __name__ == "__main__":
    main()

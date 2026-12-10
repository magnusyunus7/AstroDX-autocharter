"""What each part of the arrangement is doing, per bar: drums, bass, vocals and the rest, from Demucs stems.

A song mastered loud the whole way through hardly changes in volume between
its parts; what changes is the arrangement. Demucs (htdemucs) splits the song
into drums, bass, other and vocals once, on the GPU when there is one, and
per frame we keep:

- each stem's level in dB;
- the drums' kick (below 150 Hz) and snare/hat (above 2 kHz) onset strength,
  whose peaks per second say how busy the groove is (half-time vs full);
- the other stem's onset strength (how busy the lead and synths are).

Only these measures are cached (`<digest>-stems.npy`), not the separated audio.
The model weights download once into `data/demucs` (TORCH_HOME).
"""

import os
import subprocess
from pathlib import Path

import numpy as np

STEMS = ("drums", "bass", "other", "vocals")
RATE = 44100                 # Demucs works at 44.1 kHz stereo
FEATURE_RATE = 11025
HOP = 512
FFT = 2048
COLUMNS = ("drums_db", "bass_db", "other_db", "vocals_db", "kick_flux", "snare_flux", "other_flux")
MODEL = "htdemucs"


def _decode_stereo(path: Path, ffmpeg: str) -> np.ndarray:
    command = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(RATE),
               "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    audio = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2).T
    if not audio.size:
        raise ValueError("empty decoded audio")
    return np.ascontiguousarray(audio)


_MODEL = None


def _separator(model_dir: Path):
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("TORCH_HOME", str(Path(model_dir).resolve()))
        import torch
        from demucs.pretrained import get_model
        _MODEL = get_model(MODEL)
        _MODEL.eval()
        if torch.cuda.is_available():
            _MODEL.cuda()
    return _MODEL


GPU_FAILED = False


def separate(audio: Path, ffmpeg="ffmpeg", model_dir: Path = Path("data/demucs")) -> dict:
    """The four stems as mono float32 at FEATURE_RATE."""
    import torch
    from demucs.apply import apply_model
    model = _separator(model_dir)
    wave = torch.from_numpy(_decode_stereo(audio, ffmpeg))
    reference = wave.mean(0)
    mean, std = reference.mean(), reference.std() + 1e-8
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mix = ((wave - mean) / std)[None]
    with torch.no_grad():
        try:
            out = apply_model(model, mix, device=device, shifts=0, split=True, overlap=0.25, progress=False)[0]
        except RuntimeError as error:
            if device != "cuda" or "out of memory" not in str(error):
                raise
            # the GPU is short of memory (another program, or a long song): do this song on the CPU.
            # A CUDA error can leave the GPU unusable for this process, so callers may restart.
            global GPU_FAILED
            GPU_FAILED = True
            from demucs.pretrained import get_model
            spare = get_model(MODEL).eval()
            out = apply_model(spare, mix, device="cpu", shifts=0, split=True, overlap=0.25, progress=False)[0]
    out = out * std + mean
    import julius
    mono = julius.resample_frac(out.mean(1).float().cpu(), RATE, FEATURE_RATE).numpy()
    return {name: mono[model.sources.index(name)] for name in STEMS}


def _frames(signal):
    if len(signal) < FFT:
        signal = np.pad(signal, (0, FFT - len(signal)))
    count = 1 + (len(signal) - FFT) // HOP
    window = np.hanning(FFT).astype(np.float32)
    for chunk in range(0, count, 2048):
        starts = np.arange(chunk, min(count, chunk + 2048)) * HOP
        yield np.abs(np.fft.rfft(np.stack([signal[s:s + FFT] for s in starts]) * window, axis=1)) ** 2 + 1e-10


def _flux(power, previous):
    magnitude = np.log(power)
    before = np.vstack([magnitude[:1] if previous is None else previous, magnitude[:-1]])
    return np.maximum(magnitude - before, 0).mean(1), magnitude[-1:]


def stem_frames(audio: Path, ffmpeg="ffmpeg", cache_dir: Path | None = None, model_dir: Path = Path("data/demucs")):
    """Frame times and the COLUMNS measures, cached per audio file."""
    from astrodx.phrases.embed import audio_digest
    target = None
    if cache_dir is not None:
        target = Path(cache_dir) / f"{audio_digest(audio)}-stems.npy"
        if target.is_file():
            stored = np.load(target)
            return stored[:, 0], stored[:, 1:]
    stems = separate(audio, ffmpeg, model_dir)
    frequencies = np.fft.rfftfreq(FFT, 1 / FEATURE_RATE)
    kick, snare = frequencies < 150, frequencies >= 2000
    columns = {}
    for name in STEMS:
        levels, kicks, snares, fluxes = [], [], [], []
        previous_kick = previous_snare = previous_all = None
        for power in _frames(stems[name]):
            levels.append(10 * np.log10(power.sum(1)))
            if name == "drums":
                value, previous_kick = _flux(power[:, kick], previous_kick)
                kicks.append(value)
                value, previous_snare = _flux(power[:, snare], previous_snare)
                snares.append(value)
            if name == "other":
                value, previous_all = _flux(power, previous_all)
                fluxes.append(value)
        columns[f"{name}_db"] = np.concatenate(levels)
        if kicks:
            columns["kick_flux"], columns["snare_flux"] = np.concatenate(kicks), np.concatenate(snares)
        if fluxes:
            columns["other_flux"] = np.concatenate(fluxes)
    values = np.column_stack([columns[name] for name in COLUMNS]).astype(np.float32)
    seconds = ((np.arange(len(values)) * HOP + FFT / 2) / FEATURE_RATE).astype(np.float32)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, np.column_stack([seconds, values]))
    return seconds, values


def _peak_rate(envelope, seconds, start, end):
    """Clear onsets per second in [start, end): local maxima above the song's median + 1.5 deviations."""
    inside = (seconds >= start) & (seconds < end)
    part = envelope[inside]
    if len(part) < 3:
        return 0.0
    threshold = np.median(envelope) + 1.5 * envelope.std()
    peaks = (part[1:-1] > threshold) & (part[1:-1] >= part[:-2]) & (part[1:-1] >= part[2:])
    return float(peaks.sum()) / (end - start)


BAR_COLUMNS = ("drums_db", "bass_db", "other_db", "vocals_db", "kicks_per_s", "snares_per_s", "other_per_s")


def stem_bars(seconds, values, bounds):
    """Per bar: each stem's level (dB) and onsets per second for kick, snare/hats and the lead."""
    rows = []
    for start, end in bounds:
        inside = (seconds >= start) & (seconds < end)
        levels = values[inside, :4].mean(0) if inside.any() else np.full(4, -100.0)
        rows.append([*levels, _peak_rate(values[:, 4], seconds, start, end),
                     _peak_rate(values[:, 5], seconds, start, end), _peak_rate(values[:, 6], seconds, start, end)])
    return np.asarray(rows, dtype=np.float32)


def main():
    """Cache stem measures for the songs of a phrase index: python -m astrodx.compose.stems data/phrase-index.npz --limit 200"""
    import argparse
    import json
    import random
    import time
    from astrodx.phrases.index import AUDIO_NAMES
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--first", nargs="*", default=[], help="song folders to do first")
    parser.add_argument("--cache", type=Path, default=Path("data/stems"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    with np.load(args.index) as arrays:
        entries = json.loads(str(arrays["entries"]))["entries"]
    folders = sorted({str(Path(entry["maidata"]).parent) for entry in entries if entry.get("maidata")})
    random.Random(7).shuffle(folders)
    songs = [Path(folder) for folder in args.first] + [Path(folder) for folder in folders[:args.limit]]
    done = 0
    for folder in songs:
        audio = next((folder / name for name in AUDIO_NAMES if (folder / name).is_file()), None)
        if audio is None:
            continue
        start = time.time()
        try:
            stem_frames(audio, args.ffmpeg, args.cache)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"skip {folder.name}: {error}", flush=True)
            continue
        done += 1
        print(f"{done} {folder.name} {time.time() - start:.1f}s", flush=True)
        if GPU_FAILED:
            print("the GPU failed: run again to go on with a fresh GPU state", flush=True)
            raise SystemExit(3)


if __name__ == "__main__":
    main()

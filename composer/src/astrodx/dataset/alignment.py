"""Audio timeline diagnostics. Suggested shifts always require review."""

import csv
import subprocess

import numpy as np

SAMPLE_RATE = 22050
HOP = 220
WINDOW = 1024
FRAME_SECONDS = HOP / SAMPLE_RATE


def decode_audio(path, ffmpeg: str, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn",
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    audio = np.frombuffer(result.stdout, dtype="<f4")
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("empty or invalid decoded audio")
    return audio


def onset_envelope(audio: np.ndarray) -> np.ndarray:
    padded = np.pad(audio, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    window = np.hanning(WINDOW)
    energy = np.log1p(abs(np.fft.rfft(frames * window)))
    flux = np.maximum(0, np.diff(energy, axis=0, prepend=energy[:1])).mean(axis=1)
    return flux


def _suggest_shift(envelope, times, reach: float) -> dict:
    limit = round(reach / FRAME_SECONDS)
    frames = np.rint(times / FRAME_SECONDS).astype(int)
    frames = frames[(frames >= limit) & (frames < len(envelope) - limit)]
    result = {"event_count": len(frames), "shift_ms": None, "sharpness": None, "edge": False}
    if len(frames) < 12 or limit < 1:
        return result
    shifts = np.arange(-limit, limit + 1)
    means = envelope[frames[:, None] + shifts].mean(axis=0)
    spread = means.std()
    if spread <= 1e-9:
        return result
    peak = int(np.argmax(means))
    return {
        **result,
        "shift_ms": round(float(shifts[peak]) * FRAME_SECONDS * 1000, 1),
        "sharpness": round(float((means[peak] - np.median(means)) / spread), 2),
        "edge": peak in (0, len(shifts) - 1),
    }


def assess(envelope, event_times, duration: float, fastest_bpm: float) -> dict:
    times = np.asarray(event_times, dtype=np.float64)
    reach = min(0.15, 0.4 * 60 / fastest_bpm)
    windows = []
    boundaries = np.linspace(0, duration, 4)
    for start, end in zip(boundaries, boundaries[1:]):
        window_times = times[(times >= start) & (times < end)]
        windows.append({
            "start_seconds": round(float(start), 3),
            "end_seconds": round(float(end), 3),
            **_suggest_shift(envelope, window_times, reach),
        })
    return {
        "event_count": len(times),
        "outside_audio": int(np.count_nonzero((times < 0) | (times >= duration))),
        "global": _suggest_shift(envelope, times, reach),
        "windows": windows,
    }


def write_trace(path, envelope, event_times, beat_times, tempo_times) -> None:
    """Write aligned time series for plotting without resampling the audio again."""
    size = len(envelope)

    def counts(times):
        frames = np.rint(np.asarray(times) / FRAME_SECONDS).astype(int)
        return np.bincount(frames[(frames >= 0) & (frames < size)], minlength=size)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seconds", "onset_strength", "event_moments", "beats", "tempo_markers"))
        for index, row in enumerate(zip(envelope, counts(event_times), counts(beat_times), counts(tempo_times))):
            writer.writerow((f"{index * FRAME_SECONDS:.6f}", *row))

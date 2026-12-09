"""Bar-level MERT vectors for comparing parts of songs."""

import hashlib
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from astrodx.audio.mert import checkpoint_digest, extract_mert
from astrodx.chart.ir import ChartData
from astrodx.chart.maidata import TimedChart

SNAPSHOT_NAME = "MERT-v1-95M"
BEATS_PER_BAR = 4


def default_snapshot() -> Path | None:
    """The local MERT snapshot under data/mert, from the composer or repository folder."""
    for root in (Path("data"), Path("composer/data")):
        path = root / "mert" / SNAPSHOT_NAME
        if (path / "config.json").is_file():
            return path
    return None


def _device(device):
    if device:
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=256)
def _digest(path: str, size: int, modified: float) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def audio_digest(audio: Path) -> str:
    stat = Path(audio).stat()
    return _digest(str(audio), stat.st_size, stat.st_mtime)


def song_embeddings(audio: Path, snapshot: Path, *, ffmpeg: str = "ffmpeg", device: str | None = None,
                    cache_dir: Path | None = None, store: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """MERT frame times and vectors for an audio file, cached by audio and checkpoint digest."""
    digest = audio_digest(audio)
    cache_dir = Path(cache_dir) if cache_dir else Path(snapshot).parent / "embeddings"
    target = cache_dir / f"{digest}-{checkpoint_digest(Path(snapshot))[:8]}.npz"
    if target.is_file():
        with np.load(target) as arrays:
            return arrays["embedding_seconds"], arrays["embeddings"].astype(np.float32)
    arrays = extract_mert(Path(audio), ffmpeg, Path(snapshot), _device(device))
    if not store:
        return arrays["embedding_seconds"], arrays["embeddings"].astype(np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, embedding_seconds=arrays["embedding_seconds"],
                        embeddings=arrays["embeddings"].astype(np.float16))
    return arrays["embedding_seconds"], arrays["embeddings"].astype(np.float32)


def bar_bounds(tempo, first: float, duration: float) -> list[tuple[float, float]]:
    """Audio seconds of each whole four-beat bar from beat zero that ends inside the audio."""
    timing = TimedChart(ChartData(tempo, []), first, {})
    bounds = []
    bar = 0
    while True:
        start = timing.audio_seconds(Fraction(BEATS_PER_BAR * bar))
        end = timing.audio_seconds(Fraction(BEATS_PER_BAR * (bar + 1)))
        if end > duration:
            return bounds
        bounds.append((start, end))
        bar += 1


def bar_vectors(seconds: np.ndarray, vectors: np.ndarray, bounds) -> np.ndarray:
    """Mean MERT vector per bar; bars without frames (before the audio starts) are zero."""
    result = np.zeros((len(bounds), vectors.shape[1]), dtype=np.float32)
    for index, (start, end) in enumerate(bounds):
        inside = (seconds >= start) & (seconds < end)
        if inside.any():
            result[index] = vectors[inside].mean(0)
    return result


def normalized(rows: np.ndarray, mean=None, scale=None) -> np.ndarray:
    """Standardize each dimension, then scale each row to unit length for cosine similarity."""
    mean = rows.mean(0) if mean is None else mean
    scale = rows.std(0) + 1e-6 if scale is None else scale
    rows = (rows - mean) / scale
    return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)

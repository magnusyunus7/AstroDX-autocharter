"""Optional frozen MERT features from a local checkpoint."""

import hashlib
import os
from pathlib import Path

import numpy as np

from astrodx.dataset.alignment import decode_audio

SAMPLE_RATE = 24000
CHUNK = 20 * SAMPLE_RATE
CONTEXT = 2 * SAMPLE_RATE


def checkpoint_digest(directory: Path) -> str:
    if not (directory / "config.json").is_file():
        raise ValueError("provide a local MERT snapshot containing config.json and model weights")
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in {".json", ".py", ".bin", ".safetensors"}:
            with path.open("rb") as stream:
                digest.update(path.name.encode() + b"\0")
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def convolution_timing(kernels, strides) -> tuple[int, int]:
    width, stride = 1, 1
    for kernel, step in zip(kernels, strides, strict=True):
        width += (kernel - 1) * stride
        stride *= step
    return width, stride


def extract_mert(path: Path, ffmpeg: str, snapshot: Path, device: str) -> dict:
    # The checkpoint's custom code is copied into a modules cache. Keep it beside
    # the snapshot instead of the user's home folder unless the caller chose one.
    os.environ.setdefault("HF_HOME", str(Path(snapshot).parent / ".hf"))
    os.environ.setdefault("HF_MODULES_CACHE", str(Path(snapshot).parent / ".hf" / "modules"))
    try:
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
    except ImportError as exc:
        raise ValueError("MERT requires the optional dependencies. Install the composer[mert] extra.") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose --device cpu or install a CUDA-enabled PyTorch build.")
    audio = decode_audio(path, ffmpeg, sample_rate=SAMPLE_RATE)
    # This repository uses custom Transformers code. The checkpoint is supplied explicitly.
    processor = Wav2Vec2FeatureExtractor.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True, trust_remote_code=True)
    model = model.to(device).eval()
    if processor.sampling_rate != SAMPLE_RATE:
        raise ValueError("this adapter expects the 24 kHz MERT checkpoint")
    width, stride = convolution_timing(model.config.conv_kernel, model.config.conv_stride)
    if len(audio) < width:
        raise ValueError("audio is shorter than the MERT feature extraction window")
    chunk = CHUNK // stride * stride
    context = CONTEXT // stride * stride
    times, vectors = [], []
    with torch.inference_mode():
        for start in range(0, len(audio), chunk):
            finish = min(start + chunk, len(audio))
            left, right = max(0, start - context), min(finish + context, len(audio))
            inputs = processor(audio[left:right], sampling_rate=SAMPLE_RATE, return_tensors="pt")
            hidden = model(input_values=inputs.input_values.to(device), return_dict=True).last_hidden_state
            hidden = hidden[0].float().cpu().numpy()
            centers = left + np.arange(len(hidden)) * stride + (width - 1) / 2
            selected = (centers >= start) & (centers < finish)
            times.append(centers[selected] / SAMPLE_RATE)
            vectors.append(hidden[selected])
    return {"embedding_seconds": np.concatenate(times), "embeddings": np.concatenate(vectors)}

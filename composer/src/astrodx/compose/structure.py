"""Music structure models: beats, downbeats, section boundaries and section functions.

Two All-In-One models (Kim & Nam, 2023; https://github.com/mir-aidj/all-in-one,
weights CC BY-NC-SA 4.0) run on Demucs stems:

- `harmonix`: the 8-fold ensemble trained on the Harmonix Set (pop structure):
  start, end, intro, outro, break, bridge, inst, solo, verse, chorus.
- `raveform`: one fold trained on Raveform, 1,423 EDM tracks with expert
  section labels. Its checkpoint does not name its 11 outputs; the names in
  RAVEFORM_LABELS were read off its activations on songs with known sections
  (breakdown and drop are unmistakable; the rest are marked as guesses).

`structure_frames` returns their activations at 100 frames per second, cached
per audio file, and `structure_bars` averages them per bar. Checkpoints are
read from `data/allinone` (fetch with `python -m astrodx.compose.structure --fetch`).
"""

import os
import shutil
from pathlib import Path

import numpy as np

HARMONIX_LABELS = ("start", "end", "intro", "outro", "break", "bridge", "inst", "solo", "verse", "chorus")
RAVEFORM_LABELS = ("start", "end", "r2", "r3", "intro2", "outro", "breakdown", "intro", "cooldown", "r9", "drop")
HARMONIX_FILES = ("harmonix-fold0-0vra4ys2.pth", "harmonix-fold1-3ozjhtsj.pth", "harmonix-fold2-gmgo0nsy.pth",
                  "harmonix-fold3-i92b7m8p.pth", "harmonix-fold4-1bql5qo0.pth", "harmonix-fold5-x4z5zeef.pth",
                  "harmonix-fold6-x7t226rq.pth", "harmonix-fold7-qwwskhg6.pth")
RAVEFORM_FILE = "raveform-fold3-mrkbf2f8.pth"
SOURCE = "https://huggingface.co/taejunkim/allinone/resolve/main/"
MODEL_DIR = Path("data/allinone")
FPS = 100
_MODELS = {}


def fetch(model_dir: Path = MODEL_DIR):
    import urllib.request
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in HARMONIX_FILES + (RAVEFORM_FILE,):
        if not (model_dir / name).is_file():
            urllib.request.urlretrieve(SOURCE + name, model_dir / name)


def _models(model_dir: Path, device):
    if not _MODELS:
        from allin1_infer.models.ensemble import Ensemble
        from allin1_infer.models.loaders import _build_model_from_checkpoint
        _MODELS["harmonix"] = Ensemble([_build_model_from_checkpoint(str(model_dir / name), device)
                                        for name in HARMONIX_FILES]).to(device).eval()
        _MODELS["raveform"] = _build_model_from_checkpoint(str(model_dir / RAVEFORM_FILE), device)
    return _MODELS


def _run(audio: Path, model_dir: Path, demucs_dir: Path):
    os.environ.setdefault("TORCH_HOME", str(Path(demucs_dir).resolve()))
    import torch
    import allin1_infer
    import allin1_infer.postprocessing.functional as functional
    from astrodx.phrases.embed import audio_digest
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = _models(model_dir, device)
    work = model_dir / "work" / audio_digest(audio)
    found = {}
    try:
        for name in ("harmonix", "raveform"):
            # the package names outputs with the Harmonix labels; the Raveform head has one more
            functional.HARMONIX_LABELS = list(HARMONIX_LABELS) if name == "harmonix" else list(RAVEFORM_LABELS)
            with torch.no_grad():
                result = allin1_infer.analyze(str(audio), _model_override=models[name], device=device,
                                              include_activations=True, demix_dir=str(work / "demix"),
                                              spec_dir=str(work / "spec"), keep_byproducts=True, multiprocess=False)
            found[f"{name}_label"] = result.activations["label"].astype(np.float32)
            found[f"{name}_segment"] = result.activations["segment"].astype(np.float32)
            if name == "harmonix":
                found["beats"] = np.asarray(result.beats, dtype=np.float64)
                found["downbeats"] = np.asarray(result.downbeats, dtype=np.float64)
    finally:
        functional.HARMONIX_LABELS = list(HARMONIX_LABELS)
        shutil.rmtree(work, ignore_errors=True)
    return found


def structure_frames(audio: Path, cache_dir: Path | None = Path("data/allinone/cache"), model_dir: Path = MODEL_DIR,
                     demucs_dir: Path = Path("data/demucs")):
    """Both models' activations (label [labels, frames], segment [frames]) and the beats and downbeats (seconds)."""
    from astrodx.phrases.embed import audio_digest
    target = None
    if cache_dir is not None:
        target = Path(cache_dir) / f"{audio_digest(audio)}-structure.npz"
        if target.is_file():
            with np.load(target) as stored:
                return {key: stored[key] for key in stored.files}
    found = _run(Path(audio), Path(model_dir), Path(demucs_dir))
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **found)
    return found


def structure_bars(found, bounds):
    """Per bar: Harmonix label probabilities (10), Raveform label probabilities (11) and the strongest boundary
    activation of either model within a quarter bar of the bar start."""
    rows = []
    frames = found["harmonix_label"].shape[1]
    for start, end in bounds:
        a, b = int(start * FPS), max(int(start * FPS) + 1, int(end * FPS))
        a, b = min(max(a, 0), frames - 1), min(max(b, 1), frames)   # a bar may start before the audio does
        b = max(b, a + 1)
        reach = max(2, int((end - start) * FPS / 4))
        near = slice(max(0, a - reach), min(frames, a + reach))
        rows.append(np.concatenate([found["harmonix_label"][:, a:b].mean(1), found["raveform_label"][:, a:b].mean(1),
                                    [max(found["harmonix_segment"][near].max(), found["raveform_segment"][near].max())]]))
    return np.array(rows, dtype=np.float32)


def column(name):
    """Index of a structure_bars column: 'harmonix:chorus', 'raveform:drop' or 'boundary'."""
    if name == "boundary":
        return len(HARMONIX_LABELS) + len(RAVEFORM_LABELS)
    model, label = name.split(":")
    if model == "harmonix":
        return HARMONIX_LABELS.index(label)
    return len(HARMONIX_LABELS) + RAVEFORM_LABELS.index(label)


CONFIDENT_DROP = 0.10      # share of the song the EDM model must hear as a sure drop...
CONFIDENT_BOUNDARIES = 3   # ...and clear section boundaries it and the pop model must mark


def confident(found):
    """Whether the models recognise this song's form. Trained on EDM and pop, they misread much
    rhythm-game music (piano, orchestral, J-core): a whole song heard as one breakdown, no boundaries."""
    drop = found["raveform_label"][RAVEFORM_LABELS.index("drop"), ::50]
    boundary = np.maximum(found["harmonix_segment"], found["raveform_segment"])
    peaks = (boundary[1:-1] > 0.5) & (boundary[1:-1] >= boundary[:-2]) & (boundary[1:-1] >= boundary[2:])
    return float(np.mean(drop > 0.9)) >= CONFIDENT_DROP and int(peaks.sum()) >= CONFIDENT_BOUNDARIES


def downbeat_phase(found, bpm):
    """Beat zero on the models' downbeats for a fixed tempo: the circular median of the downbeats modulo one bar."""
    downbeats = np.asarray(found["downbeats"], dtype=float)
    if len(downbeats) < 4:
        return None
    bar = 4 * 60 / bpm
    angles = 2 * np.pi * (downbeats % bar) / bar
    phase = np.angle(np.exp(1j * angles).mean()) % (2 * np.pi)
    return float(phase / (2 * np.pi) * bar)


def corpus_songs(index: Path, exclude=()):
    """The audio of every charted song folder in a phrase index, in a fixed shuffled order (the stem batch's)."""
    import json
    import random
    from astrodx.phrases.index import AUDIO_NAMES
    excluded = {title.casefold() for title in exclude}
    with np.load(index) as arrays:
        entries = json.loads(str(arrays["entries"]))["entries"]
    folders = sorted({str(Path(entry["maidata"]).parent) for entry in entries
                      if entry.get("maidata") and entry["title"].casefold() not in excluded})
    random.Random(7).shuffle(folders)
    for folder in map(Path, folders):
        audio = next((folder / name for name in AUDIO_NAMES if (folder / name).is_file()), None)
        if audio is not None:
            yield audio


def main():
    import argparse
    import time
    parser = argparse.ArgumentParser(description="Fetch the structure model checkpoints or analyse songs.")
    parser.add_argument("songs", nargs="*", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--index", type=Path, help="analyse the charted songs of a phrase index")
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--exclude", type=Path, help="file of song titles to leave out, one per line")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    for song in args.songs:
        found = structure_frames(song)
        print(song.name, len(found["downbeats"]), "downbeats")
    if args.index:
        import torch
        exclude = args.exclude.read_text(encoding="utf-8").splitlines() if args.exclude else ()
        for count, audio in enumerate(corpus_songs(args.index, exclude), 1):
            if count > args.limit:
                break
            start = time.time()
            try:
                structure_frames(audio)
            except torch.cuda.OutOfMemoryError:
                print("the GPU ran out of memory: run again to go on with a fresh GPU state", flush=True)
                raise SystemExit(3)
            except (OSError, ValueError, RuntimeError, IndexError) as error:
                print(f"skip {audio.parent.name}: {error}", flush=True)
                continue
            print(f"{count} {audio.parent.name} {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

# AstroDX Composer

This is the fresh composer workspace for the AstroDX autocharter redo. The existing
layout generator remains available as the comparison baseline.

The first generation milestone is a playable level 13+ draft for a 45–60 second
section of an unseen song, using a verified beat map. It should support taps,
pairs, streams, holds, and simple slides. A playable full-song draft and the
MP3-to-`maidata.txt` workflow follow that experiment.

## Phase 0

The chart codec represents note starts in exact beat fractions. Simultaneous
notes share a beat and pseudo-EACH steps keep their order. The tempo map converts
chart beats to elapsed seconds and `&first` maps chart beat zero to the audio.
A tempo map can contain as many changes as the source chart needs.

The audit reports semantic Simai round-trips per difficulty, computes audio and
chart checksums, and keeps known alternate versions in a common split. It checks
audio bounds and compares note timings to spectral onsets across the whole track
and three time windows. A suggested positive shift means the audio attacks came
later than the chart events. Compare the windows and listen before accepting a
shift. The audit leaves offsets unedited and labels alignment for review.

Use Python 3.11+ and FFmpeg. From this directory:

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
astrodx-audit <corpus-root> --out reports/phase0.json --source "Corpus name or URL"
```

Arrange each paired input as `maidata.txt` and `track.mp3` or `track.wav` in
the same directory under the corpus root. Pass `--ffmpeg` if needed. Use
`--license` when terms are known and `--aliases` with a JSON mapping from
relative song folder to shared song group for versions with different titles
and differently encoded audio. Record or freeze a manifest before comparing
experiments, since adding aliases or versions can change group assignments.
The default audit is strict. Run separately with `--repair` to inspect the
effect of the inherited typo repairs. Add `--traces reports/traces` to export
the time series for level 13+ difficulty by default. Plot onset strength over
seconds and mark the rows containing chart event moments, beats, and tempo
markers. Pass `--trace-level` to review a different level.

The round-trip gate covers note and tempo semantics. The original source remains
in the corpus. Visual scroll-speed directives are reported as omitted in
normalized exports. Corpus media and generated reports belong outside Git.


## Phase 1 audio features

Extract a cache from an MP3 or WAV with the timing from an official chart:

~~~powershell
astrodx-features "Song\track.mp3" --maidata "Song\maidata.txt" --slot 5 --out "data\Song.features.npz"
~~~

For verified single-BPM timing, pass e.g. --bpm 185 --offset 0.12 instead of
--maidata. The chart form uses zero when there is no &first and also accepts --offset as
an explicit override.
Add --ffmpeg PATH if FFmpeg is outside PATH.

The cache contains frame timestamps, 80 log-mel bands, onset strength, RMS,
beat positions, downbeat indicators, the original tempo markers, and proposed
section boundaries. Times are measured in seconds from the start of the decoded
audio. Downbeats are every four chart beats from beat zero. Section boundaries
are suggestions based on sustained spectral changes, without verse or chorus
labels. The CLI prints the exact timing and section boundaries for review.
A matching audio checksum, feature version, timing map, and encoder identity
reuse the cache.

### Optional frozen MERT embeddings

Install the extra with python -m pip install -e ".[mert]". Download and review a
trusted local snapshot of [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M),
then append --mert-model PATH to the same command. The adapter loads the
snapshot's custom Transformers code locally. It uses inference mode and caches
768-dimensional last-layer vectors with timestamps. Add --device cuda if an
appropriate CUDA-enabled PyTorch build is present. The public checkpoint is
listed as CC BY-NC 4.0. The DSP-only extractor needs neither PyTorch nor a
checkpoint.

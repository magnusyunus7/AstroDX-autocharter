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

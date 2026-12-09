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


## Phase 2 WHEN timing planner

The planner selects chart moments before the pattern and spatial stages. It
builds straight and triplet candidates across the verified tempo map, learns
event probabilities from neighboring audio frames and beat positions, and sums
them into a moment budget per four chart beats. Chart chords contribute a single
moment. Starts beyond the audio and timing candidates outside the file are
excluded. Section boundaries stay available as context for later stages.

From this directory, benchmark a corpus that contains paired maidata.txt and
track.mp3 or track.wav files in song folders. The command skips the excluded
source directories and bracket-prefixed song folders. Chart-only folders cannot
supply the features for training or evaluation.

~~~powershell
astrodx-when benchmark "path\to\paired-songs" --cache data/when-features --out reports/when.json --plans reports/when-plans --model reports/when-model.json
~~~

Every chart variant grouped by title or identical audio stays in the same fold.
The held-out onset baseline gets the same predicted budget per bar and ranks
candidates by nearby onset strength. The report includes timing F1 and density
error at 25 and 50 ms match windows, a held-out grid-only ranking, and a
constant-density baseline. The optional model uses all usable input songs after evaluation. For a
new song, first build its Phase 1 cache and then request a timing plan:

~~~powershell
astrodx-when plan reports/when-model.json data/Song.features.npz --level 13+ --out reports/Song.when.json
~~~

The output specifies times, chart beats, estimated confidences, and bar budgets.
The current planner uses DSP and a shared fixed subdivision vocabulary. Phase 1
MERT caches and section timestamps are available for later experiments. In
leave-one-song-out tests on ten paired Master charts, MERT vectors did not help
timing: alone they ranked hits below the DSP features (AUC 0.89 against 0.95),
and added to them they lowered guided timing F1 from 0.643 to 0.638.

Without a model, the audio rules also write streams for Master levels. Each beat is
scored by its attacks between the hits of the fastest binary subdivision that
stays playable (gaps of 0.065 to 0.115 seconds, so sixteenths near 160–220 BPM and
eighths near 300 BPM). Beats in the top part of the song's range get up to a
full run on that subdivision. Calmer active beats give up hits to pay for it,
so the total stays within about 5% of the plain pace. Streams start at level 12
and reach full strength at 13+.

When Automatic falls back to audio rules but a trained model is available, the
model's hit probabilities make up a fifth of the ranking on straight
subdivisions. The rules still set each bar's budget, and triplet positions keep
the rule ranking. Leave-one-song-out tests on ten paired Master charts raised
mean timing F1 from 0.641 to 0.645, with the largest gain on Restricted Access
(0.553 to 0.581).

Sustained drops in bass and overall energy reduce the timing budget so ongoing
melody does not consume every available moment in a break. The rule compares
each region with the same song's louder material. Use an explicit density window
to override the generated density for a passage. Times are measured from the
start of the full audio and a scale of zero leaves the window empty.

~~~powershell
astrodx-when plan reports/when-model.json data/Song.features.npz --level 13+ --density-window 75 88 0.35 --out reports/Song.when.json
~~~


## Slides that start from a tap

A tap on a star's own pad at the moment the star starts to move is the press
that drags it, as in `{4}1-5[8:1],1` or `{8}8-4[8:1],1/7,8`. Authored Master
charts do this on about half their slides. When a single tap falls at a
star's launch, the arranger moves it onto the star's pad. From level 13, a
slide with no trigger tap that would end on a hit (`{8}1^4[8:1],8,7,1`) keeps
its star as a plain tap instead. On ten paired songs, 73% of generated slides
now start from a tap (before: none) and none land on a hit untriggered.

A tap is not moved onto the star's pad when the hit just before or after it is
already on that pad, which would make a jack (`{16}8/4-7[8:1],,4,,4,,4b`).
Phrases copied from authored charts are left as written. For comparison, 103
authored Master charts start 40% of their slides from a tap on the star's pad
and let 23% start on their own and land on a hit; this project leaves the
second kind out by choice.

## Room to shift hands

When a hand has to move two or more buttons between two actions, it needs
time. In 103 authored Master charts (levels 13 to 15), the fastest twentieth
of such moves leave about 0.04 s after the previous action for two buttons and
0.06 s for three or more, and a quarter leave under 0.10 s. The arranger never
goes below those floors and adds a cost below 0.10 s that grows with the
distance, so it prefers layouts with room to shift. Across 20 drafts of the
ten paired songs, the share of such moves under 0.10 s fell from 40-46% to
32-40% (official: 23-29%).

Where one motif joins the next, consecutive single taps within half a beat
cost by how rare their step is in authored charts: 1,288 Master charts at
levels 13 to 14+ step to a neighbouring button 53% of the time, two buttons
16%, three 10%, across 5%, and repeat the button 15%. Chord holds stay two
beats from other holds, so a hold chord is not stamped twice in a row
(`{16}8/1h[16:3],,6,,8/1h[16:3]`).

## Touch holds

In those 1,288 charts, 37% have touch holds (30% at level 13, 44-46% from
14), one or two when present. 65% are on C, most last one or two beats
(median 0.75 s), 85% start on a beat and half on a bar's first beat; 55% have
nothing else at their start, 78% nothing during, and 22% are fireworks. The
arranger turns lone on-beat hits followed by a rest into C touch holds of one
to two beats, leaving half a beat before the next hit, ranked by an audible
attack with sustained sound and by bar position, at least four bars apart:
one from level 13, up to two from 13.5, the first with a firework. Phrases
copied from authored charts may bring their own touch holds.

## Repeated sections and reused phrases

These use the optional MERT snapshot in `data/mert/MERT-v1-95M` with the
`mert` extra (see Phase 1). Each song's embeddings are cached under
`data/mert/embeddings`. `astrodx.compose` uses them by default when both are
installed; pass `--no-repeats` or `--no-phrase-index` to turn either part off.

Repeated sections: bars whose MERT vectors match the bars a fixed distance
earlier (four bars in a row, at least eight bars apart) are found the same way
in every song. Authored charts rarely copy them: across 4,226 such four-bar
blocks in 1,288 Master charts, only 18% repeat the earlier pattern closely
(74% of those mirrored, 15% unchanged, the rest turned half way), while half
keep the rhythm and change the buttons. Copies grow likelier the closer the
music repeats (17% at similarity 0.9 and above, 4% below 0.6). So only the
closest repeats are copied (similarity 0.8 or more, at most a quarter of the
repeated blocks): mirrored first, then unchanged, then turned half way. A
copy must keep the generated number of hit times within -33% to +50%, and the
whole chart is checked for hand, pad, and run rules after each copy. The other
repeated blocks get their own reference phrases. On ten paired Master charts,
bars found this way share 66% of their note positions in the official chart,
against 37% for random bar pairs.

Reused phrases work like retrieval for text, but the query is how four bars
sound. Build an index from folders that hold a `maidata.txt` and its
`track.mp3` (or `.wav`, `.ogg`):

~~~powershell
python -m astrodx.phrases build "path\to\songs" --out data/phrase-index.npz
python -m astrodx.phrases query data/phrase-index.npz "Song.mp3" --bpm 175
~~~

When composing, each four-bar block looks up the closest reference phrases.
One is copied in (unchanged, or mirrored or rotated to fit) when it sounds
close enough, comes from a chart within 1.5 levels and 8% of the tempo, and
shares at least 40% of its note positions with the planned hit times, so the
timing planner still decides the rhythm. Up to 24 candidates are tried per
block, best first; after those, phrases that sound less alike (similarity
0.30, a third of the positions shared, within two levels) are tried, so most
blocks borrow a real phrase. A chart at half our tempo also counts: its four bars cover
eight of ours in the same seconds, so its times are doubled (and halved for a
chart at double our tempo). This is how very fast songs such as 300 BPM ones
find references.

Copied phrases keep their slide shapes and speeds (fast cross-ring slides,
circles, p/q loops), which the generator itself avoids, and their touch
holds. A third of authored phrases break the pad rules written for generated
notes (a star chained onto a launching star, a tap close behind a moving
star), so clashes between two copied notes are accepted as written; a clash
with any generated note still rejects the copy. Phrases must still pass the
hand and run rules, and phrases with a slide that starts on its own and lands
on a hit are skipped. Later passes (trigger taps, touch holds) leave copied
notes alone. Each
reference phrase is used once per chart; repetition inside a song comes from
the repeated sections. The index stores where each phrase came from (keep that
folder or drive available), and the trace lists the source of every reused
phrase.

The build caches one vector per bar for each song under `data/mert/bars`, so
running it again over a larger collection only embeds the new songs (about
six seconds per song on an RTX 3050). A title already indexed from an earlier
folder is skipped.

An index of the full MaiSquared collection covers 1,703 songs (307,406 phrases,
437 MB) and takes about two hours to build on an RTX 3050. It is not in the
repository; build it locally. With the earlier 74-song index, the
closest-sounding phrase of another song at the same tempo and level
(similarity 0.6 or more) shares 0.362 of the official note positions, against
0.307 for a random phrase. In leave-one-song-out drafts of
the ten paired songs, 17 reference phrases passed all checks; timing F1 stayed
at 0.634 and same-button F1 rose from 0.107 to 0.109. With the full index and
the rules above, the same 20 drafts reuse 245 phrases (1,134 bars, about half
of all bars) from 90 songs, and every song finds some except one whose tempo
changes inside nearly every block. Timing F1 against the official charts is
0.617 (0.635 without references): reused phrases follow other songs' charts.

Across 20 drafts of the ten paired songs (levels 13+ and 14), mirrored repeats
covered 178 bars and changed timing F1 against the official charts from 0.636
to 0.633.

## Charts built only from reference phrases

`--reference-only` builds every note from phrases of authored charts; nothing
comes from the motif library or the generator. The timing planner still marks
where the song has hits, the intensity model below says how dense each bar
should be, and MERT bar vectors say how each bar sounds. A beam search walks
the song bar by bar and, for each block, picks a reference phrase that:

- sounds alike (cosine similarity of the bar vectors),
- covers the planned hits and comes within 0.6 to 1.7 times the block's target
  notes per second,
- comes from a chart at most one level easier or 1.5 harder (2.5 either way
  when nothing closer fits; easier charts cost more) and within 8% of the
  tempo, or from a chart at half, double or three times our tempo covering
  the same seconds (charts written at 57 BPM for a 172 BPM song),
- joins the chart so far at a playable seam (below).

Blocks are four bars on the four-bar grid where possible; two-bar and one-bar
pieces fill gaps, at a cost per join so a charter's phrase is kept whole.
Each phrase is placed as written, mirrored, or rotated, and used once per
chart; each further phrase from the same song costs a little, so the chart
mixes charters. Repeated sections copy the earlier block (see above). Phrases
with touch holds are preferred until the chart has as many as its level calls
for, and never beyond. Bars where nothing fits stay empty and are listed in
the report, with how the achieved density follows the targets.

~~~powershell
python -m astrodx.compose song.mp3 --level 13+ --bpm 175 --reference-only --out song.adx
~~~

### Section intensity

`data/intensity-model.npz` predicts the notes per second of every bar. It is
fitted on the 3,513 charts of the phrase index and their cached MERT bar
vectors:

- the shape: each bar's density relative to its chart's average (log scale),
  from the bar's vector and its difference from the song's average vector
  (ridge regression), smoothed over three bars and stretched by 1.5 back to
  the spread authored charts have, since ridge predictions are flatter;
- the level: a chart's average from its level and tempo.

~~~powershell
python -m astrodx.compose.intensity data/phrase-index.npz --out data/intensity-model.npz
~~~

It takes about six minutes. Trained without the ten paired songs, it predicts
their official Master charts with an average of 6.15 notes per second
(official 6.16) and a busiest tenth of bars at 10.05 (official 10.02); its
per-bar targets correlate 0.54 with the official density, against 0.33 for
the earlier reference-only drafts.

### Seams, not phrases, are checked for hands

The hand model of the generator (a tap holds the hand 92 ms, a hand needs 40
to 60 ms to shift two or more buttons) is right for generated patterns but too
strict for authored ones: it refuses 52% of authored phrases at levels 13 and
above and 83% of dense ones (eight or more notes per second at level 14 and
above), so every chart drifted toward easy phrases. A phrase from an authored
chart is now taken as playable as written. Only the seam between two phrases
is checked:

- no pad clash between the two phrases,
- no press of the new phrase while notes of both phrases already need two
  hands,
- no slide of one phrase landing untriggered on the next,
- the last and first 0.4 s schedule onto two hands with the limits authored
  level 14 phrases mostly keep (a tap holds the hand 45 ms; 20 ms to shift two
  buttons, 30 ms for more). When either side alone already exceeds those
  limits, the seam is the charter's call and only the checks above apply.

### Results

A 2:45 song takes three to four and a half minutes on a laptop CPU. Across 20
drafts of the ten paired songs (levels 13+ and 14, each song's own charts and
the intensity model's training on them excluded), drafts average 6.13 notes
per second against 6.19 for the official Master charts (before: 5.00) and
their busiest two-second windows (90th percentile) 8.68 against 9.13
(before: 6.89); density over two-second windows follows the official chart
with a correlation of 0.44 (before: 0.35), and 23 of 2,032 bars with planned
hits stay empty (before: 59). With easier source
charts limited to one level below the target, the ten level 14 drafts average
6.46 notes per second and peak at 9.00. On ln(guis·tics), all 120 bars with
hits are filled at 13+ and 14 from 20-23 charts (14: 36 bars from charts at
14 and 14+, 24 from 13), following the targets with a correlation of 0.76-0.78.
Lint findings sit inside copied phrases, as their charters wrote them; none at
a seam in the 14.

Before this, reference-only drafts kept the generator's hand model for every
phrase: on ln(guis·tics), 118-119 of the 120 bars with hits came from 23-25
charts, and across the 20 drafts 59 of 2,142 bars stayed empty and every
style feature sat within one standard deviation of the 1,288 authored charts
of the study above (three-button steps 16% to 11%, authored 10%).

# AstroDX autocharter

The local app generates a draft from an audio upload, confirmed timing, and a
requested level. The starter vocabulary covers taps, pairs, streams, holds,
slides with straight, curved, and grand V routes, and single-hit touch notes.

## Run locally

Install the app and composer into the same Python environment from the repo root.
You can generate with the built-in patterns immediately after confirming timing.
For a larger choice of motifs, add a local library as described in
[Local models and pattern data](#local-models-and-pattern-data).

~~~text
python -m pip install -r requirements.txt
python run.py
~~~

The app listens on 127.0.0.1. Put FFmpeg and ffprobe on PATH, or set the FFMPEG
environment variable to the FFmpeg executable used for audio processing.
Drop in an MP3, confirm its BPM and offset, then choose a level and click
Generate. The waveform can display the draft's timing and play hit sounds.
**Automatic** uses a trained model when the level is in its training range and
the model gives a consistent difficulty progression for this song's beat grid.
It compares active-hit pacing against audio rules at a common reference level
and checks that the progression stays ordered at the training-range edges.
Otherwise it uses audio rules. Choose **Audio rules** to use audio attacks
and musical subdivisions every time, or **Trained** to explicitly use a
local model. Both methods use the confirmed beat grid and the local motif library
when one is available.
The CLI and chart benchmark accept `--timing-method auto` and
`--timing-method audio_rules`.

Reroll evaluates another set of candidates. Use Export ADX to play the draft
in AstroDX. You can save a playtest note at the current playback timestamp.

## Local models and pattern data

The built artifacts belong outside Git. Build the motif library from your own
maidata corpus. Run this from the repo root.

~~~text
python -m astrodx.patterns mine data/maisquared --library composer/data/maisquared-patterns.sqlite3
~~~

If you have paired audio and charts, you can also train a timing model.

~~~text
python -m astrodx.when.command benchmark path/to/paired-songs --cache composer/data/when-features --out composer/data/when-benchmark.json --model composer/data/when-model.json --slot 4 --slot 5
~~~

Set ASTRODX_WHEN_MODEL or ASTRODX_MOTIF_LIBRARY to override those paths.
Rebuild the motif library to include touch motifs and chart examples from level 10 upward.
Existing libraries can still generate drafts.

To enable the optional **Festival slides** setting, build its library from the
same chart corpus. Run this from the composer folder.

```powershell
python -m astrodx.patterns mine ../data/maisquared --library data/maisquared-festival.sqlite3
```

Then check **Festival slides** before generating in the browser or pass
`--festival` to the composer CLI. Set `ASTRODX_FESTIVAL_LIBRARY` if the
browser should use a different library path.

Check **Technical slide patterns** or pass `--slide-patterns` to try
continuous slides and umiyuri in active passages. At level 14 and above,
slow triplet passages with a recurring musical answer can also use paired
slides, with the answering beat reserved for slide movement.
At level 13 and above, the slide heads need musical support. The arranger
keeps nearby motif gestures when they fit around the technique.
With either slide option enabled, generation compares drafts against one
without the extra techniques. Drafts rank by timing coverage, contacts lost to
simplification, then rapid same-pad repeats. If those measures tie, the draft
with fewer recent motif reuses wins. A paired-slide draft can win a full tie.
The generation report shows each candidate's counts and names the hit times
changed by paired slides.
Difficulty changes the pacing in active sections. Audio rules and calibrated
timing models keep quiet hit times consistent across levels. Training on paired Expert
and Master charts calibrates how much the pacing changes between levels.
Lower-density breaks and manual density overrides keep their reference pacing.
The web app shows a warning when the requested level is outside the timing
model's training range. It stores a generation trace and timestamped playtest
notes in each local project folder. Open **Playtest notes** after saving
a note to see which draft it refers to and jump to its timestamp after a reroll.
Saving a note also keeps a copy of that chart. **Download draft** packages it
with the project's audio for replay in AstroDX. **Preview draft** shows an older
chart on the waveform. Hit sounds, the beat grid, and the metronome follow
that chart until you close the preview.

## Tempo changes and custom density

For a song with BPM changes, open **Edit tempo changes** and enter the chart
beat and BPM for each change. Set the beat division in **Snap to**, then select
**Use playhead beat**. You can also enter fractions such as `13/2` directly.
Choose **Import maidata timing** to use an existing chart. Auto prefers slot 5
when available. The waveform and metronome use the tempo map. Review the
alignment and click **Confirm timing** before generating.

Use **Find tempo changes** to look for sustained changes in beat rate across
the song. The scan narrows a review range when nearby attacks agree with the
old beat grid before the change and the new grid afterwards. Pick a result to
highlight its range in the waveform and overview and fill the BPM field.
**Range start** and **Range end** jump to
either edge. Listen for the transition, enter its chart beat, and choose
**Set tempo**.
Brief changes and changes between equivalent beat rates can be missed.
Audio-rules pacing can follow the slower pulse in an alternating triplet
passage or a faster pulse when both halves of each beat have sustained attacks.
The export keeps the BPM and subdivisions you confirmed.

In **Edit tempo changes**, open **Measure passage BPM** to estimate the tempo
of a steady section at least five seconds long. Pick a result to fill the BPM
field, then enter the chart beat where that tempo starts and choose **Set tempo**.

The command-line pipeline also accepts a Simai tempo map. Run this from the
composer directory after preparing the local motif library.

~~~text
python -m astrodx.compose track.mp3 --level 13+ --maidata maidata.txt --timing-method auto --out reports/Draft.adx --trace reports/Draft.json
~~~

In the browser, open **Phrase pacing** to keep a timed break sparse or ramp
the density into a busier passage. Use up to 200% to ask for more hits in a
range. Generate to apply the ranges. The timing plan keeps its original hits
outside those ranges.

Use --bpm and --first for a manually verified constant tempo. Add
--density-window START END SCALE to keep a passage sparse, or
--density-ramp START END START_SCALE END_SCALE for a gradual build.
Use scales from 0 to 2 and times in seconds from the song start.

## Compare generated and authored charts

Use paired songs with `track.mp3` and `maidata.txt`. The benchmark excludes
the named songs and any versions in their song groups from both timing
training and motif retrieval. Its JSON report compares hit timing,
five-second pacing by note and chord type, slide shapes by travel duration,
and rapid repeats on the same ring button. Reference grid coverage shows how
many authored hits an available timing candidate can represent exactly or
within 25 ms. Paired-slide
metrics count how many authored pair starts align within 50 ms with a
generated pair, and how many align with any generated hit.

~~~text
python -m astrodx.compose.benchmark path/to/paired-songs --library composer/data/maisquared-patterns.sqlite3 --cache composer/data/when-features --out chart-benchmark.json --hold-out "Last Samurai" --hold-out "Restricted Access"
~~~

## Verify a local build

With the app dependencies installed and FFmpeg available, run
`python -m pytest tests composer/tests`. Tests that require the optional
legacy Torch model are skipped when Torch is absent.

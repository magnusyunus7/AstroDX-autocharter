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

## Song sections

`astrodx.compose.sections` splits a song into intro, break, low, mid, build,
high, peak and outro, and shows it on a page beside the audio. Install the
optional models into the project venv first. They keep the CUDA build of
torch, so install them without dependencies. Run these from the repo root.

```powershell
venv\Scripts\python.exe -m pip install --no-deps demucs==4.0.1 demucs-infer "all-in-one-infer @ git+https://github.com/openmirlab/all-in-one-infer.git" "madmom-infer @ git+https://github.com/openmirlab/madmom-infer.git@a9ed04ec942dd6ec5309df7ce7f3783d1bb42575"
```

```powershell
venv\Scripts\python.exe -m pip install einops julius openunmix dora-search omegaconf treetable submitit retrying hydra-core matplotlib
```

Building madmom needs the Visual Studio C++ build tools. Then fetch the
structure checkpoints (about 13 MB) into `composer/data/allinone`, from the
composer folder.

```powershell
..\venv\Scripts\python.exe -m astrodx.compose.structure --fetch
```

These are All-In-One models (Kim and Nam, 2023). One is an 8-fold ensemble
trained on the Harmonix Set of pop songs. The other was trained on Raveform,
1,423 EDM tracks with expert section labels. Their weights are licensed
CC BY-NC-SA 4.0, for non-commercial use only. Demucs downloads its own model
into `composer/data/demucs` on first use.

With the models installed, bars follow the models' downbeats. Sections start
on four-bar phrase lines where the models mark boundaries. The EDM model's
drop, breakdown and cooldown, with the pop model's verse, chorus and outro,
name each block. Without the models, volume and density rules name the
sections instead.

An optional hype model then decides which parts are peaks. It learns from
ranked osu! maps where mappers turn kiai time on, the passages a song peaks
in. A part that is mostly marked becomes a peak, a peak with hardly any marks
becomes high, and a part splits where the marks start or end inside it. A
low, mid or high part of 3 to 18 bars that gets busier into a peak becomes a
build. A second model learns where sections start from the editor bookmarks
mappers leave, and cuts the song there before the parts are named;
neighbouring parts that end up with one name are joined. On six hand-labelled
songs the two name 64% of bars as the labels do, against 54% without them.
They find 36 of the 58 labelled section starts within a bar and add 15 that
are not labelled; the hype model alone found as many and added 27.

Treat the analyzer's sections as a first draft. About two bars in three get
the name you would give them, and four in five get a chart density within one
tier of yours. Where to draw the line between low, mid, high and peak changes
from song to song, and no model tried here learned it. Fix the draft on the
page (below) before generating a chart you care about.

The analyzer uses `composer/data/hype-model.pkl` when the file exists. To build it, put `.osz` files of ranked maps in a
folder and run these from the composer folder.

```powershell
..\venv\Scripts\python.exe -m astrodx.compose.hype features data/osu/corpus data/osu/audio data/osu/features
```

```powershell
..\venv\Scripts\python.exe -m astrodx.compose.hype train data/osu/features --sets data/osu/corpus --labels labels/sections
```

The first command measures each map set once (maps with no kiai, an odd
meter or a tempo outside 100 to 300 BPM are skipped). The second trains the
models and, with --labels, reports agreement with your labelled songs.
--sets is only needed for maps measured before bookmarks were kept.

```powershell
..\venv\Scripts\python.exe -m astrodx.compose.sections "song.mp3" "other.mp3@174" --json reports/sections/sections.json --out reports/sections/sections.html
```

```powershell
..\venv\Scripts\python.exe -m astrodx.compose.sections --from-json reports/sections/sections.json --serve 8765
```

With `--serve`, open http://localhost:8765/ and press **Label** on a song to
mark your own sections. They save in `composer/labels/sections`, and a song
you have labelled uses your sections from then on (`sections.chosen_sections`);
the analyzer covers the rest.

The quickest way to label a song is to press **Start from the analyzer's
sections** and fix what is wrong. Click a part in the **Yours** ribbon: it
plays from its start, the name keys 1 to 8 rename it, Shift+Left/Right move
its start one bar, Delete joins it to the part before, Tab and Shift+Tab go
to the next or previous part, and Esc lets go of it. With no part picked, a
name key starts a section at the bar being played.

**Learn from my labels** at the top of the page (or
`python -m astrodx.compose.section_labels`) learns how you rename the
analyzer's parts: from the name the rules gave each bar and the hype model's
chance for it. Each labelled song is named by a model that never saw it, and
the corrections are saved for the analyzer only when they agree with you more
than the rules do. With six labelled songs they do not yet (62% against 63%),
but they gain about three points per labelled song, so correct the analyzer's
sections on more songs and press it again.

Each song on the served page has a **Generate chart** button. Set the level
(like 13+ or 14) and press it to chart the song by your sections, or by the
analyzer's when you have none. It runs the same command as `--sections` below
with the page's BPM and beat zero, one chart at a time, and writes the `.adx`,
its trace and the sections it used to `composer/reports/generated`.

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
Add --sections with a labels file from the sections page
(`labels/sections/<song>.json`) to pace the whole chart by your sections. The
chart gets the average density of authored Master charts at its level (6.7
notes per second at 14) and each bar a share of it by section, against a high
section: break 0.3, intro and low 0.5, outro 0.45, mid 0.75, high 1, peak 1.4,
and a build ramps from 0.75 to 1.15. The audio then only picks which positions
in each bar are hit, so a climax stays busy even where its attacks are hard to
hear. Each beat keeps one rhythm, straight sixteenths or triplets, never both.
Patterns change only on phrase lines: every 4 bars from each of your section
starts, so a borrowed phrase or a 2-bar pattern never straddles a section start.
Use the same --bpm and --first as the sections page shows for the song.

Phrases borrowed from authored charts must come from a chart at most half a
level below the target and keep at least 90% of the block's planned hits, so
they do not thin a busy passage. Patterns come from charts at most 0.3 levels
above the target, so a harder chart's runs do not make the level harder.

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

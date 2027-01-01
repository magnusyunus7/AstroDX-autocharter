# AstroDX autocharter

The local app generates a draft from an audio upload, confirmed timing, and a
requested level. The starter vocabulary covers taps, pairs, streams, holds,
slides with straight, curved, and grand V routes, and single-hit touch notes.

## Where the project stands

Development is paused. What works today:

- **The app** takes a song from upload to an exported `.adx`: confirm the
  timing, analyse and fix the sections, generate, export.
- **Section-paced charts.** Density follows the song's sections, and the
  rhythms are whole two-bar rhythms of authored charts, with their rests. Two
  versions were played and called too hectic and too full; what changed is in
  [docs/RESEARCH.md](docs/RESEARCH.md#rests-and-hand-overs). The latest version
  has been measured but not played.
- **Checks, a player and a second engine.** Any draft can be checked against
  official charts, watched being played by two simulated hands, or played in
  the browser; see [Check and watch a chart](#check-and-watch-a-chart). Charts
  from the second engine, `autochart/`, have been played, and what the player
  said is in [docs/FINDINGS.md](docs/FINDINGS.md), beside what both engines
  measured.
- **The section analyzer is a first draft.** On seven hand-labelled songs it
  gives 64.5% of bars the name the labels give. The target was 85%, and the
  analyzer alone does not reach it. With fixes made in the app, a song reaches
  85% after about three (one to six across the seven songs, picking the most
  useful fix each time), and 90% after about four.

What was tried to raise the analyzer's score and did not help, so is not in
the code:

- a full section classifier trained on osu! maps (50 to 51%);
- tiers from an osu!-trained intensity score with learned cut-offs (58 to 60%);
- hitsound volume and slider speed from osu! maps as intensity (no better
  than the existing score);
- a ranker trained on which of two parts the labels call more intense;
- models trained on the labels themselves (below the rules with seven songs,
  gaining about 3 points per added song);
- repeated sections sharing a tier (48 to 54%);
- spreading one fix to similar-sounding parts, and snapping section starts
  to a 4-bar grid (60.8%).

Two limits explain the gap. The analyzer's section starts cap agreement at
about 81% even with perfect names. And the line between low, mid, high and
peak moves from song to song in the labels, which seven songs are too few to
learn. More labelled songs are the one thing that kept improving results.

The older ML generator (`ml/`, the chart codec, layout, checker and simai
modules) was removed; the composer under `composer/` replaced it.

## Set up from a fresh clone

Use Python 3.11 or later and a virtual environment in `venv`.

```powershell
python -m venv venv
```

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

That is enough to run the app and generate with the built-in patterns. The
files below are not in the repository (except where noted) and each adds a
feature:

| File or folder | Used for | How to get it |
|---|---|---|
| `data/maisquared` | Chart corpus behind patterns and phrases | Your own folder of songs, each with `track.mp3` and `maidata.txt` |
| `composer/data/maisquared-patterns.sqlite3`, `maisquared-festival.sqlite3` | Motif libraries | [Local models and pattern data](#local-models-and-pattern-data) |
| `composer/data/when-model.json` | Trained timing | In the repository; retrain as described in the same section |
| torch with CUDA, `transformers` | MERT features | `pip install torch --index-url https://download.pytorch.org/whl/cu126`, then `pip install "transformers>=4.48,<5"` |
| `composer/data/mert/MERT-v1-95M` | Section analysis and phrase reuse | Download the `m-a-p/MERT-v1-95M` model from Hugging Face into that folder |
| `composer/data/phrase-index.npz` | Phrases borrowed from authored charts | From the composer folder: `python -m astrodx.phrases build ../data/maisquared --out data/phrase-index.npz` |
| `composer/data/intensity-model.npz` | Per-bar density targets | In the repository; rebuild with `python -m astrodx.compose.intensity data/phrase-index.npz` |
| `composer/data/allinone`, `composer/data/demucs` | Structure models and stems | [Song sections](#song-sections) |
| `composer/data/hype-model.pkl` | Peaks and section starts | In the repository. Retraining needs ranked osu! map sets, which are not kept |
| `data/library.pkl`, `placement.pkl`, `corpus.pkl` | The Autochart engine | Built from your own charts: [docs/ENGINE.md](docs/ENGINE.md#make-charts-from-your-own-library) |
| `autochart/models` | Playability checks | In the repository; rebuild as described in [docs/ENGINE.md](docs/ENGINE.md#rebuilding-the-references) |
| `data/projects` | Songs loaded into the app | Created as you use it |

The analyzer and the app's section step need MERT, the intensity model and
the structure models. Without the hype model the analyzer still runs, at
about 54% agreement.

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

For a chart whose density follows the song, use the **Sections** row before
generating:

1. Press **Analyse sections**. The analyzer splits the song into intro, break,
   low, mid, build, high, peak and outro. This takes a few minutes the first
   time, and needs the models described under [Song sections](#song-sections).
2. Fix the draft on the ribbon above the waveform. Click a part: playback jumps
   to its start. The keys 1 to 8 rename it, Shift+Left/Right move its start one
   bar, Delete joins it to the part before, Tab and Shift+Tab go to the next or
   previous part, and Esc lets go of it. With no part picked, a name key starts
   a section at the bar being played. Ctrl+Z undoes; changes save as you make
   them, and **Back to the draft** throws them away.
3. Leave **Pace the chart by sections** ticked and click Generate. Breaks stay
   sparse, peaks get the most notes, and builds ramp up. This path also borrows
   phrases from authored charts, so it takes about three minutes a song.

Sections need one constant BPM; a song with tempo changes generates without
them. Changing the confirmed timing discards the analysis, because its bars
no longer line up.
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

## Check and watch a chart

After generating, two buttons help before you copy anything to a phone:

- **Check playability** plays the chart with a simulated pair of hands (one
  finger each, as on AstroDX) and compares it with official charts of the
  level: how hard it plays, stretches without a light moment, places where the
  chart gets lighter although the music gets heavier, spins that force the
  other hand to take over, rule problems, and measures outside the official
  range. Click a time to jump there. Official charts are outside a few ranges
  themselves, so read it as a list of places to look at.
- **Watch it played** opens the chart as AstroDX shows it, with two fingers
  and hit sounds. You can play it yourself there with keys, mouse or touch, or
  save the playthrough as a video.

The same check runs on any `maidata.txt`:

~~~text
python -m autochart.playability path/to/maidata.txt --level 13+ --audio path/to/track.mp3
~~~

**Engine: Autochart** generates with the second engine instead of the
composer. It stitches whole phrases of charts players like, for levels 13 to 15
at one constant BPM, and needs a pattern library built from your own charts.
[docs/ENGINE.md](docs/ENGINE.md) explains the setup and how it works,
[docs/FINDINGS.md](docs/FINDINGS.md) compares what both engines found out about
good charts, [docs/RESEARCH.md](docs/RESEARCH.md) is the research log, and
[tools/README.md](tools/README.md) lists the research scripts.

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
neighbouring parts that end up with one name are joined. On seven
hand-labelled songs the two name 64.5% of bars as the labels do; on the first
six, 64% against 54% without them. On those six they find 36 of the 58
labelled section starts within a bar and add 15 that are not labelled; the
hype model alone found as many and added 27.

Treat the analyzer's sections as a first draft. About two bars in three get
the name you would give them, and four in five get a chart density within one
tier of yours. Where to draw the line between low, mid, high and peak changes
from song to song, and no model tried here learned it. Fix the draft in the
app before generating a chart you care about.

The analyzer uses `composer/data/hype-model.pkl` when the file exists. The
file in the repository was trained on 198 ranked maps; the maps themselves
were deleted afterwards. To build it again, put `.osz` files of ranked maps
in a folder and run these from the composer folder.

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

The app runs the analyzer for you. To run it by hand, from the composer folder:

```powershell
..\venv\Scripts\python.exe -m astrodx.compose.sections "song.mp3@174@0.06" --json reports/sections/sections.json
```

The numbers after each @ are the BPM and the seconds to beat zero; leave them
out to have the tempo estimated.

`composer/labels/sections` holds sections labelled by hand for seven songs.
They are the answer key the hype model's training reports against
(`--labels` above). `python -m astrodx.compose.section_labels` trains a
corrector on them and keeps it only when it agrees with the labels more than
the rules do; with seven songs it does not (60% against 65%).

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

Use --bpm and --first for a manually verified constant tempo. If the music's
attacks sit 15 ms or more off the grid they make, in most of the song, the
command says so and names the start time that fits. Add
--density-window START END SCALE to keep a passage sparse, or
--density-ramp START END START_SCALE END_SCALE for a gradual build.
Use scales from 0 to 2 and times in seconds from the song start.
Add --sections with a labels file
(`labels/sections/<song>.json`) to pace the whole chart by your sections. The
chart gets at most the average density of authored Master charts at its level (6.7
notes per second at 14) and each bar a share of it by section, against a high
section: break 0.3, intro and low 0.5, outro 0.45, mid 0.75, high 1, peak 1.4,
and a build ramps from 0.75 to 1.15. The sound of each bar then shapes its
share: a quiet bar stays light even inside a build, a loud bar in a break is no
gap, and the notes a quiet bar gives up are not moved into the climax. The audio
picks which positions in each bar are hit, and the bars of a phrase lean towards
the same rhythm. Each phrase keeps one feel, straight sixteenths or triplets,
whichever the audio plays. Pattern choice prefers runs a hand can follow, short
rolls and trills, over zigzags and uneven leaps
([what was measured](docs/RESEARCH.md#follow-the-music-and-the-hands)).
Patterns change only on phrase lines: every 4 bars from each of your section
starts, so a borrowed phrase or a 2-bar pattern never straddles a section start.
A long run of busy sections gets about two seconds of light beats, half as
dense as their section and never empty, before a phrase line, where the music is
calmest: at least every 32 seconds at 14 and
every 22 at 13+, where the sections leave room for one. They stay out of the
bars that lead into a heavier section, and out of builds unless one is too long
to play through. These charts also get about 48 slides a minute as their target,
a quarter of them travelling a beat or more. Each slide added this way repeats
or mirrors the one before it where it can and takes its route as often as
authored charts do ([what was measured](docs/RESEARCH.md#technical-slides)). Your own density windows and ramps
win over all of this.
Use the same --bpm and --first as the labels file gives for the song.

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
`python -m pytest tests` from the repo root for the app and the checks (58 tests) and
`python -m unittest discover -s tests` from the composer folder for the
composer (288 tests).

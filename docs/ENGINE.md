# The autochart engine

`autochart/` is a second, independent take on the same problem as the composer. The two meet in three places:

- **Checks.** `autochart/playability.py` plays any simai chart with a simulated pair of hands and compares it with
  official charts. The app runs it on composer drafts (**Check playability**).
- **Playback.** `player/` shows a chart the way AstroDX plays it, with two fingers, and can save it as a video. The app
  opens it with **Watch it played**.
- **Generating.** With **Engine: Autochart** the app stitches a chart together from whole phrases of charts players
  like. This needs a pattern library built from your own charts; the composer needs nothing and stays the default.

What each of them found out about charts is set side by side in [FINDINGS.md](FINDINGS.md). The full research log is
[RESEARCH.md](RESEARCH.md).

## Check any chart

```
python -m autochart.playability "My Song/maidata.txt" --level 14 --audio "My Song/track.mp3"
```

prints how hard the chart plays, what makes it tiring, stretches without a light moment, where it gets lighter although
the music gets heavier (and the reverse), spins that force the other hand to take over, rule problems, and every measure
outside the range of official charts of the level. `--json` gives the same as data. Leave out `--audio` to skip the
comparison with the music. It works on a fresh clone: the small files it needs are in `autochart/models/`, and the two level models among them are plain numbers that do not depend on the scikit-learn version.

Official charts are outside four or five of the 40-odd ranges themselves, and up to eight, so a few are normal. The
references are for levels 13 to 15 in DX style, played on AstroDX with one finger of each hand. Lower levels are compared
with 13, and the report says so. A check that cannot run is listed as "Not checked" with the reason.

## Watch a chart being played

From the app, press **Watch it played** under a generated chart. For charts in `out/<title>/` (a `maidata.txt` and a
`track.mp3` or `track.ogg`, optionally `bg.png` and `pv.mp4`), or to use the engine's own page:

```
python player_app.py
```

then open http://127.0.0.1:8765. Note speed, slide arrows, touches, hit effects and scoring follow AstroDX as measured
from recordings (see "The demo" in [RESEARCH.md](RESEARCH.md)); the fingers show which hand the simulator would use. Tap
and touch speed start at 7.5. **Play it yourself** takes keys, mouse or touch. **Save this playthrough as a video**
draws every picture for its own moment, 60 a second, so the video does not depend on how fast the machine is. It needs a
browser with WebCodecs (Chrome or Edge) and FFmpeg. `python tools/smallvideo.py VIDEO` makes a copy small enough to send
to a phone.

## Make charts from your own library

The library, the listening model and the parsed charts are not in the repository: they are made from charts, which you
have to bring yourself. All commands run from the repo root.

```
python tools/local_corpus.py "folder with your songs"
python -m autochart.labels
python -m autochart.patterns
python -m autochart.placement cache
python -m autochart.placement train
python tools/cell_hands.py
```

`local_corpus.py` takes any folder in which each song has its own folder with a `maidata.txt` and, to learn from, a
`track.mp3` or `track.ogg`. It has to hold charts of every level from 13 to 14+; a few hundred with audio give a useful
listening model. `labels` counts charts that many players keep in their best 50 for more, if two public files of player
statistics are there: save https://www.diving-fish.com/api/maimaidxprober/music_data as `data/stats/df_music_data.json`
and https://www.diving-fish.com/api/maimaidxprober/chart_stats as `data/stats/df_chart_stats.json`. Without them every
chart counts the same. After that, choose **Engine: Autochart** in the app, or:

```
python -m autochart "my song.mp3" --level 13+
```

which writes `out/<title>.adx`. Flags: `--bpm` and `--offset` if detection is off, `--seed N` for other patterns,
`--density` (0.45 = as tuned), `--no-tune`, `--cover picture.jpg`.

To apply what was learned from play feedback to a chart you already have, and leave the rest of it note for note:

```
python -m autochart.revise "out/My Song"
python -m autochart.revise "out/My Song" --keep 87.6-93.3 --calm 0-61.5
```

`--keep` names the seconds that may not change, `--calm` the seconds that get fewer taps and slower slides. The chart as
it was is kept beside the folder as `My Song.previous.maidata.txt`. `python -m autochart.export "out/My Song" picture.jpg`
puts a picture or a video behind a chart.

## How it works

1. **Timing** (`autochart/audio.py`): constant-tempo BPM from the onset
   spectrum, 8th-note phase, then a learned template picks the bar line.
2. **Placement** (`autochart/placement.py`): a gradient-boosted model, trained
   on official charts aligned to their audio, predicts for every 1/96-measure
   slot whether a charter would put nothing, a tap, a chord, a hold, a slide or
   a touch there.
3. **Borrowing** (`autochart/generate.py`): every half-measure of every level
   13-15 chart is a candidate phrase. Candidates from songs of similar tempo
   and level are scored against the placement model; a beam search keeps a
   borrowed phrase running while it fits, switches source when the music
   changes, rotates/mirrors each phrase so the hand movement across the join is
   one charters actually use, and reuses phrases when the music repeats.
   Phrases from charts that many players keep in their best 50 are preferred.
   Only DX charts are borrowed from (UNiVERSE to FESTiVAL PLUS first); pre-DX
   charts only if they are among the most kept. A phrase may be mirrored
   left/right, flipped top/bottom or turned half way, never rotated otherwise:
   other rotations put both hands on one side.
4. **Level targeting** (`autochart/difficulty.py`): an estimator trained on
   every official chart of level 10+ rates the result; density is adjusted
   until it matches the requested level, capped at the density official charts
   of that level use. Of the last passes the one nearest the level is kept; a
   mix of holds, slides and touches outside the official range counts against
   a pass by as much as it is outside, half a level at most. A song with no
   16th-note material (8th notes at up to
   about 176 BPM and nothing faster in the audio) is charted the way charters
   chart such songs: more slides and holds, fewer notes, with the mix and the
   density limits of the 121 official DX charts of that kind
   (`tools/slow_ref.py`). Those are level 13 five times out of six, and the
   app says so.
5. **Polish** (`autochart/polish.py`), using what [RESEARCH.md](RESEARCH.md) found:
   - fast notes the audio does not support are not charted (the placement
     model cannot locate 32nds and is weak on triplets);
   - each borrowed phrase's flip is chosen by two things together: a model of
     where well-liked DX charts put the next note given what was just played
     and what is still held (`autochart/handlm.py`), and a two-handed
     simulator (`autochart/player.py`, one finger per hand). The simulator
     takes each note with the hand it is easiest for right now, without
     looking ahead: that is what players in hand-cam videos do (it has the
     same hand as the player on 516 of 560 moments in nine videos read
     blind). A hand that has tapped a star keeps itself for the slide. The right hand
     leads: charts open on the right, and phrases after a breather and streams
     start there more often than not, while the whole chart stays balanced;
   - holds, slides and touches are kept within the share official charts of
     the level use, song by song;
   - slides that travel a beat or more (the slow, sweeping kind) are a quarter
     of all slides in official charts and were being lost where the search
     switched from one source chart to another: phrases that contain one are
     now preferred, as strongly as it takes to bring their share to 20-34%,
     and the notes that start while a slide is travelling are held to what 70%
     of official charts stay under (the least supported go first). If the
     finished chart still has under 20%, short slides run on into the rest
     that follows them: a full beat of travel where nothing starts in the time
     added and the tracing hand still rests a beat afterwards;
   - notes in places those charts would not use are moved to the nearest
     natural place, or dropped;
   - going from ring notes into touch notes, or back, within an 8th note is
     kept to the share official charts have (a quarter / a fifth): lone touches
     become taps, otherwise a gap is opened;
   - after a slide the tracing hand gets a beat's rest about as often as in
     official charts (40%), and is never needed within an 8th when the slide
     left it on the wrong side;
   - while one hand holds, the other is not asked for a far move within an
     8th; after a slide, hold or touch, neither is the same hand;
   - during a long hold the free hand plays beyond the holding hand (reaching
     over or under the held arm) no more often than in official charts, 7% of
     its notes: such a note moves to its mirror place, or the hold is let go
     just before it;
   - touch holds on the centre line are kept to what 80% of official charts
     have (2.7 per 1000 notes; stitched charts had 3 to 5): phrases that
     contain one are marked down, and a surplus becomes plain touch notes.
     Players take a centre hold with whichever hand is free, so everything the
     other hand then plays on the far side crosses the held arm;
   - handedness (`autochart/orient.py`): the placement model learns from
     every chart and its mirror image, so it cannot tell left from right. A
     second model tells official charts from their mirror images, and each
     phrase is flipped the way that reads more like the real thing (the
     opening counts double; an opening that reads better mirrored as a whole,
     or that the left hand plays most of, is laid out mirrored). A whole
     section between two rests that still reads strongly left-handed is
     mirrored on its own, since nothing is held across a rest (sections that
     start five seconds in or later; the opening has its own checks, below);
   - the first ten seconds are led by the right hand without being played by
     it alone: above 58% of notes on the right (or below 46%), single taps
     and touches move to their mirror place, those the other side's hand had
     to reach across for first (of those, one half of a chord or a hold may
     move too: a hold on 2 with the left hand reaching over it for a tap on 1
     becomes the plain pair 2 and 8);
   - neither hand is left out of the opening: if one plays under 40% or over
     62% of it because the other is kept on a slide or a hold, that slide or
     hold becomes a plain tap, which splits the notes between the hands;
   - the opening is judged once more when the chart is finished: if its first
     five or ten seconds would read better mirrored (the first note going to
     the left hand counts against it), everything up to the first rest is
     mirrored as a block and balanced between the halves again; if that is
     not enough the chart is laid out again with the opening the other way
     round and the better one is kept;
   - the time around touch notes and after slides is checked once more on the
     finished chart, since later steps can use it up;
   - blind spots (`autochart/blind.py`): a note is not put where the arm that
     is holding or tracing hides it while it has to be read, nor on top of
     another note (a head in the tail of a hold on its own button, a touch on
     a sensor that still shows the last one);
   - patterns the charting rules forbid are removed (`autochart/rules.py`),
     chords on 2+3 or 6+7 are moved apart;
   - rests are opened where the music is weakest if the chart has fewer than
     official charts of the level;
   - hand movements faster than a typical chart of the level asks for are
     eased, and same-hand leaps are kept within the official budget;
   - five things from a player's feedback after playing a chart, patterns that
     every check of single moves had passed (`autochart/feel.py` measures
     them, `autochart/ease.py` acts; `EASE=0` switches them off):
     - chord, single, chord, single at 8th-note speed ("2 1 2 1") is kept to
       what official charts have (nine level-13 charts in ten: under 9% of
       onsets, longest run 14). The runs with holds and slides mixed in and
       the hands on their own halves stay; in the others every second chord
       loses a note;
     - one button tapped four or more times running is kept to what three
       official charts in four have (1.6% of onsets): every second pair of
       taps steps to the next button on the same half (4 4 4 4 becomes
       4 4 3 3);
     - tilt: inside such a run, and in any five seconds, the presses a hand
       makes on the other hand's half and the chords with both hands on one
       half are held to what official charts have at that many notes (the
       75th percentile; the median straight after a busy stretch that already
       twisted). Notes over the line move to their mirror place if that
       breaks nothing;
     - slide chains, where each star is tapped before the slide before it
       has been traced (the "umiyuri" arrangement): no trace faster than the
       official median for chains of the level (10 screen radii a second at
       13, which is across the whole screen in 0.2 s), as far as the time
       allows; the trace takes longer and the hand's jump to its next note
       may not become the fast part instead;
     - rest after a slide: the hand that traced it gets an 8th note or more
       before it has to press again (official level-13 charts go under that
       after 1.9% of slides). A slide that leaves less becomes a straight line
       to the same button, or gets shorter, or the plain tap that rushes the
       hand goes;
   - what their second recording showed (`tools/video2_ref.py` measures it,
     `autochart/flow.py` acts; `FLOW=0` switches it off): single holds back to
     back are shared between the hands; a star that lands while another slide is
     moving becomes a tap; fast slides get a full beat and end on it; long runs of
     8ths are broken where the music plays least; single notes go from hand to
     hand instead of three or more to one; taps keep away from where a slide ends;
     taps and holds that pull a hand quickly and far to the other side move back;
   - what has to be readable (`autochart/clear.py`, measured by
     `tools/clear_ref.py`): no slides stacked on one place, no star hidden behind
     another slide's end, no notes under the arm, no touches going up and down
     one spot;
   - what their fourth recording showed (`autochart/compact.py`; `COMPACT=0`
     switches it off): a star's button is tapped again only as its slide starts;
     after a busy five seconds both hands do not jump at once; one hand presses
     twice a 16th apart no more often than in official charts of the level. A chart these steps made too easy gets a note or two
     back in its loud bars, where nothing gets more awkward;
   - doubles and slides sit on the beats the song hits, not on the silent ones
     beside them, and 16ths only where it plays them (`autochart/beat.py`;
     `BEAT=0` switches it off); no slide is drawn back over the line of the one
     before it (`compact.apart`);
   - a touch goes to the side of the hand that is free (`compact.touch_side`);
   - at most 15% of the slides end on the far side and pull the same hand straight
     back (`compact.stay_home`, levels up to 14);
   - no star less than a beat after a pair of long slides ends (`compact.eyes_free`), no lone soft 16th in a stretch without
     any (`compact.level_pace`), fast two-button runs start with the right hand (`compact.right_first`);
   - taps that these steps left in odd places settle on a more usual button of the
     same hand (`flow.natural`, a second time), if nothing else gets worse;
   - a last look at the finished chart: a slide the tracing hand could not get
     to in time, or any move the later steps made harder than the level's
     hardest typical move, gets room (the least supported tap or touch just
     before it goes; a star with two slides keeps one; at worst the slide
     becomes a tap).
   Level tuning may not make a chart denser, busier or more breathless than
   three quarters of official charts of the level. If the song cannot reach the
   level honestly, the app says so instead of padding, and the file is
   labelled with the level the chart reads nearest to, at or under the one
   asked for (a song without any 16th-note material comes out as a 13: of 883
   official DX charts at 13 and above, six have as few fast gaps, four of them
   13s, and the two 13+ get there with 7 to 9% of their notes played during
   slides).

## Rebuilding the references

The files in `autochart/models/` were made from a corpus of 1,372 charts of level 13 to 15, 883 of them DX charts. A file of the same
name in `data/` is used instead, so you can rebuild any of them from your own charts:

```
python tools/train_phase.py               # where the bar line sits
python -m autochart.difficulty            # level estimate
python -m autochart.feel                  # what level a chart plays like, and how tiring it is
python tools/energy.py learn              # what a sound is worth in notes
```

```
python tools/research_play.py official    # pacing / hand / rule ranges of official charts
python tools/cell_hands.py                # hand comfort of every library phrase
python tools/train_handlm.py feats        # note-placement model: features
python tools/train_handlm.py fit          # two steering models + one grader (about 20 minutes)
python tools/round3_eval.py               # transition references -> data/flow_ref.json
python tools/blind_spots.py               # blind-spot references -> data/blind_ref.json
python tools/intuitive.py                 # natural-hand references -> data/intuitive_ref.json
python tools/either_hand.py               # close-call references -> data/either_ref.json
python tools/orient_test.py fit           # mirror test, plus the generator's handedness model (one half of the
                                          # charts) and its grader (the other half)
python tools/openings.py                  # who plays the first ten seconds -> data/openings_ref.json
python tools/hold_cross.py                # free hand beyond a holding hand -> data/hold_cross_ref.json
python tools/slide_ends.py                # where slides leave the hand -> data/slide_ends_ref.json
python tools/touch_reach.py               # how far and how fast hands travel to touch notes -> data/touch_reach_ref.json
python tools/slide_time_ref.py            # long slides, notes during slides and centre holds, per official chart -> data/slide_time_ref.json
python tools/slow_ref.py                  # what official charts of songs without fast runs look like -> data/slow_ref.json
REDO=1 python tools/feel.py               # 2-1-2-1 runs, one-button runs, tilt, slide chains -> data/feel_ref.json
python tools/slide_rest_ref.py            # rest after slides, in chains and outside them -> data/slide_rest_ref.json
python tools/video2_ref.py                # back-to-back holds, slide ends, one-hand blocks, tap runs -> data/video2_ref.json
python tools/finger_dots.py REC.mp4 CHART # the player's own fingers in a recording that shows touches, against the simulator
python tools/score_drops.py REC.mp4 OUT.png # where the score falls in a recording
python tools/touch_flip.py CHART          # which touches get hard if the player uses the other hand
python tools/loss_map.py REC.mp4 PLAYED LAG [NEWER] # the note behind every lost point, and whether a newer chart changed it
python tools/judge_marks.py REC.mp4 CHART LAG # which taps the player hit GOOD, read from the marks on screen
python tools/umi_place.py CHART           # taps inside umiyuri chains: how far from their own hand's last button
python tools/check_ref.py                 # how many checker rows official charts are outside -> data/check_outside_ref.json
```

Checks used in [RESEARCH.md](RESEARCH.md), each taking `name=folder-or-chart` arguments:
`round3_eval.py` (transitions), `blind_spots.py`, `intuitive.py`,
`orient_test.py`, `openings.py` (one line per chart: share of the opening on
the right, share the right hand plays, mirror verdict, first moves),
`either_hand.py` (where either hand could take a note, does the chart still
play with the other one?), `hold_cross.py` (does the free hand have to play
beyond a holding hand?), `slide_ends.py` (where slides start and end, and how
soon the tracing hand is needed again), `touch_reach.py` (how far the hand
comes to a touch note and how much time it gets), `centre_holds.py` (how many
touch holds sit on the centre line and how often the free hand has to cross
the hand that holds one), `slide_time_ref.py` (long slides, notes during
slides), `slide_hands.py` (slides the simulator taps with one hand and traces
with the other, the one kind of slide where it cannot tell which hand a
player will use); `tell_apart.py <folder>` asks what
still distinguishes generated charts from official charts of the same songs.
`video_blind.py` writes hand-cam questions without the simulator's answers
(`VB_SET=v4` asks about touch holds in the middle of the screen),
`hand_fit.py` scores the answers in `data/video_reads.json`, and
`two_players.py` compares two players read on the same chart.

Switches for comparison: `SLOW_P16=0` charts a song without fast runs like any
other, `HOLD_CROSS=1` and `SECTION_LEFT=0` switch off the two hand passes
above, `LONG_SLIDES=0` the preference for long slides (and the cap on notes
played during slides), `CENTRE_HOLDS=0` the limit on centre holds,
`SLIDE_ROOM=0` the last look, `SECTION_FROM=10` the old start of the section
pass.

`data/hand_model.json` (where each hand likes to be) is not rebuilt by these:
`tools/hand_study.py learn` learns it from the simulator's own reading of
charts, and its strength in `autochart/player.py` (`ZONE_W`, `PAIR_W`) was then
set against hand-cam videos. Re-learning it means re-checking it
(`python tools/hand_fit.py sweep`). `SIM_BEAM=20` brings back the old planning
simulator for comparison; the reference files made with it are kept in
`data/refs_planned/`. `SIM_HOLD_FREE=0.2` brings back the earlier assumption
that a hand leaves a hold as early as the game allows (references in
`data/refs_hold02/`). `SIM_HOLD_LOOK=0.8` brings back the one place where
the simulator used to look ahead: a hold in the middle of the screen that
either hand could take went to the hand the notes during it do not need. Two
videos with seventeen such holds have the plain by-gut choice right on all
seventeen and that rule wrong on the two where they differ, and a third
video agrees (75 of 94 centre-hold moments with the rule, 80 without), so it
is off (`SIM_HOLD_LOOK_ALL=1` applies it to ring holds too, which the videos
contradict more plainly). `SIM_STAR_LIN=0` switches off the star rule: a hand
that has tapped a star is a little less willing to take another note before
its slide starts. It was found on six videos, kept off at first, and switched
on in round 7 after a chart nobody had looked at confirmed it (516 of 560
moments with it, 508 without; any strength from 0.05 to 0.5 beats none); the
reference files made without it are kept in `data/refs_starlin0/`.
`SIM_DEDUP=0` counts a slide written twice on one star (charters do that to
colour it) as two gestures again. `SIM_SPARE=0.4` lets a hand that is holding
take a touch note right beside the held one with a spare finger, as arcade
players do (it explains all 13 misses on one filmed chart: 533 of 568 moments
with it); it is off because AstroDX is played with one finger of each hand.

`tools/research_play.py gen N` and `compare` chart held-out songs and place
them against the official ranges. `tools/eval_tempo.py`, `tools/eval_gen.py` and `tools/eval_feel.py` measure
timing detection, rhythm agreement with official charts on held-out songs, and
how generated charts move compared with official ones.

## Limits

- A tempo that moves a little (a live band) is followed, and the chart carries a
  tempo for every bar (`autochart/tempo.py`; `FOLLOW=0` switches it off, and so
  does giving a `--bpm`). A free opening that doubles its speed is not: run
  `python tools/attacks.py CHART.adx` to see which bars play over nothing.
- BPM may come out doubled or halved (e.g. 240 for a 120 song). The chart is
  still in time; override `--bpm` if you want the conventional value.
- Level 15 has only three official charts to learn from, so "15" behaves like a
  dense 14+.

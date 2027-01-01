# What makes a maimai chart playable, measured

> The research log of the autochart engine, in the order it was done. Later rounds correct earlier ones, and what a
> player said after playing a chart counts more than any number here. [FINDINGS.md](FINDINGS.md) is the short version,
> set beside what the composer found. "The player" is one person testing the charts on AstroDX with one finger per
> hand. Files named `data/...`, `out/...` and `recharted/...` are local and not in this repository, and so are the
> scripts that build one particular song.

Research behind the polish stage of the autocharter (14 December 2026). The
question: why did the first generated charts feel wrong to a player, and what do
official charts do differently? Everything below is measured on the 1,372
official level 13–15 charts, or on charts generated for songs held out of
training.

## What was wrong with the first charts

The first PEREK 13+ chart had notes on the beat but played badly. Measured
against official 13+ charts:

| | First PEREK chart | Typical official 13+ |
|---|---|---|
| Moments that need a third hand | 33 | 0 |
| Rests per minute | 4.7 | 9.4 |
| Notes in the busiest second | 20 | 13 |
| Beats containing 32nd notes | 4.3% | 0.5% |
| Hardest hand movement (1.0 = faster than 98% of official moves) | 4.12 | 1.27 |
| Same-hand leaps across the ring, per minute | 25 | 10 |

Four causes, each traced to a specific part of the generator:

1. **Fast notes were guesses.** The model that decides where notes go cannot
   locate 32nd notes: on held-out songs its precision for them is about 0% at
   any threshold, and for triplets 20–30%. The generator was nevertheless
   boosting them to match the overall share official charts have, so they
   landed where the song has no such sound. PEREK itself has a clear 16th-note
   onset in only 2–8% of beats; it is an 8th-note song.
2. **Level tuning padded the chart.** To reach the requested level the tuner
   raised density until the difficulty estimate matched, which filled every
   8th note and removed the rests.
3. **Phrases were joined wrong-handed.** Only 4.3% of borrowed phrases contain
   a same-hand leap in the chart they came from. Almost all leaps in generated
   charts were created by attaching a phrase when the hands were somewhere its
   original chart did not expect, so the whole phrase was played with the
   wrong hand leading.
4. **Overlaps between phrases broke rules.** A hold or slide from one phrase
   still running while the next phrase asks for two more notes.

## Charting rules ("muri")

Fan charters call a pattern *muri* (impossible/unfair) if normal technique
cannot hit it cleanly. The rules below come from Minepig's "Maimai muri"
series (he wrote the MaiMuriDX checker) and from MajdataEdit's built-in
checker. `autochart/rules.py` implements them; the last column is how often
each fires on official charts, which is how I validated the checker and
corrected two thresholds.

| Rule | Check | Official charts, per 1,000 notes |
|---|---|---|
| Three hands | More than two hands needed at one instant. A hold occupies a hand until it ends; a slide from when its star leaves until it arrives; a fan slide takes two | 0.3 |
| Stacking | Two notes on one button under 33 ms apart, or a tap on a button being held | 0.0 |
| Tail collision | A tap or hold on a button a slide star is entering, from 0 to 150 ms after it enters | 0.07 |
| Star button | A note on a slide's own start button soon after the star | see below |
| Hold on slide end | A hold sitting on the button a slide ends on (the holding hand completes the slide early) | 0.0 |
| Slide shape | Straight slides need 2+ buttons of distance; `s`, `z` and fan slides must end opposite; `V` needs a bend exactly 2 away | 0.0 |
| Slide speed | Faster than the fastest 0.1% of official slides | 0.1 |
| Slide wait | The star waits one beat before moving | 0.07 break it |

Two places where official charts disagree with the written rules:

- **Star button.** Sources say 150–200 ms. Official charts put a tap on the
  star's button 125–200 ms later about 9 times per 1,000 notes (it is simply
  an 8th note at 150–240 BPM). Under 125 ms is rare, so the checker uses 125.
- **Slide end.** Sources count a slide as occupying the hand until one frame
  after it ends. Official charts routinely start the next thing exactly as a
  slide ends, so the checker frees the hand at the slide's end.

Judgement windows used by the play engine: tap critical ±1 frame, perfect ±3,
great ±6, good ±9 (frames at 60 fps); holds of 0.3 s or less are judged like
taps, and the last 0.2 s of longer holds is not checked.

Not covered: "inner screen" problems, where one slide's path triggers another
slide's sensors. That needs a full sensor-queue simulation.

## Simulating a player

`autochart/player.py` plays a chart with two hands. Each note becomes a task
(be at a place at a time; holds and slides keep the hand busy and may end
somewhere else). A beam search assigns tasks to the left and right hand at
minimum total effort, the way a player reads ahead. Two notes can share a hand
only if they are within one button of each other.

**Effort** of a movement = shortest time a hand needs for that distance ÷ time
it actually has. The shortest time is not assumed; it is the 2nd percentile of
553,000 same-hand movements in official charts, so effort above 1.0 means
"faster than 98% of official movements of that distance":

| Same-hand movement | 98% of official cases allow at least |
|---|---|
| Same button again | 37 ms |
| Adjacent button | 54 ms |
| Two buttons away | 77 ms |
| Across the ring | 150 ms |

**How fast could it be played?** "Speed-up before the hardest moves reach the
hand limit" in the tables is the playback rate at which a chart's hardest 0.5%
of movements reach effort 1.0. A typical official 13 has 32% headroom; a
typical 14+ is already past the line at normal speed (0.60×), which is what
makes it a 14+.

This is a model of hands, not a recording of one. It does not know about
wrist rotation, finger rolls or sight-reading, and it treats a slide as one
hand following the star.

## What official charts do, by level

| Measure (median, with 5th–95th percentile) | 13 | 13+ | 14 | 14+ |
|---|---|---|---|---|
| Rests per minute (gaps of 0.6 s or more) | 11.0 (3.6–22.9) | 9.4 (3.0–20.8) | 7.7 (2.8–16.4) | 8.0 (3.7–14.5) |
| Share of time spent in those rests | 19% (6–37%) | 17% (5–36%) | 15% (5–31%) | 17% (8–31%) |
| Share of seconds with 2 notes or fewer | 25% (10–48%) | 19% (7–41%) | 16% (6–31%) | 17% (7–29%) |
| Longest stretch without a 0.4 s gap (s) | 14 (4–34) | 19 (6–42) | 21 (9–42) | 21 (10–38) |
| Notes per second, average | 3.7 (2.8–4.7) | 4.4 (3.2–5.7) | 5.3 (4.2–6.6) | 6.0 (5.1–6.9) |
| Notes per second, busiest second | 10 (6–18) | 13 (9–24) | 18 (11–25) | 22 (14–30) |
| Beats containing 32nds or odd subdivisions | 0.0% (0.0–7.4%) | 0.5% (0.0–8.9%) | 1.1% (0.0–11.9%) | 2.2% (0.1–34.1%) |
| Beats containing 16ths or faster | 12% (1–46%) | 18% (2–54%) | 27% (7–65%) | 30% (9–69%) |
| Beats where the subdivision changes | 36% (15–56%) | 38% (16–56%) | 38% (21–55%) | 40% (22–56%) |
| Hand effort, 90th percentile move | 0.43 (0.33–0.59) | 0.52 (0.39–0.75) | 0.67 (0.50–0.96) | 0.85 (0.65–1.18) |
| Hand effort, hardest move | 0.89 (0.59–2.15) | 1.27 (0.72–2.74) | 1.57 (0.93–3.58) | 1.97 (1.38–5.57) |
| Same-hand leaps of 3+ buttons in under 0.25 s, per minute | 6.3 (0.5–20.2) | 10.2 (2.0–25.4) | 15.3 (5.1–34.9) | 20.2 (6.9–41.4) |
| Moments with crossed hands | 2.3% (0.3–4.8%) | 2.6% (0.7–5.6%) | 3.3% (1.1–5.6%) | 3.9% (1.6–7.0%) |
| Speed-up before the hardest moves reach the hand limit | 1.32× (0.69–1.87×) | 0.90× (0.58–1.54×) | 0.73× (0.50–1.29×) | 0.60× (0.44–0.84×) |

Things worth noticing:

- **Rests are everywhere.** Every level gives a 0.6-second break about every
  6–8 seconds and spends about a sixth of the chart in them. Harder charts do
  not rest less often; they are denser in between.
- **32nd notes are rare below 14+.** Half of all 13+ charts have them in under
  0.5% of beats.
- **Rhythm changes are normal.** The subdivision changes on 36–40% of beats at
  every level, so steadiness alone is not what separates a good chart; what
  matters is that fast parts are where the music is fast.
- **Level is mostly hand speed.** Peak density, effort and leaps rise steadily
  from 13 to 14+; pacing barely changes.

## What changed in the generator

1. Fast subdivisions need audio support: 16ths, triplets and 32nds are only
   charted where the placement model sees a note there, with thresholds set
   from held-out songs. The blanket boost for 32nds is gone.
2. Each borrowed phrase's rotation and mirroring is chosen by playing it with
   the simulator from wherever the hands currently are.
3. Phrases that were hard on the hands in their own chart are penalised when
   choosing what to borrow.
4. After stitching: rule violations are removed, rests are opened where the
   music is weakest if the chart has fewer than official ones, and any hand
   movement harder than a typical chart of the level ever asks for is eased by
   moving the note closer or dropping it.
5. Level tuning may not make a chart denser, busier or more breathless than
   three quarters of official charts of that level. If the song cannot reach
   the level that way, the chart stops there and the app says so.

## Result

Fourteen songs held out of training, charted at their official level, before
and after, next to the official chart of the same songs (medians):

| | Before | After | Official chart of the same songs |
|---|---|---|---|
| Charts with no serious rule problem | 2 of 14 | 14 of 14 | 11 of 14 |
| Three-hand moments per 1,000 notes | 8.7 | 0 | 0 |
| Rests per minute | 7.4 | 9.7 | 11.0 |
| Share of time in rests | 10% | 16% | 18% |
| Notes in the busiest second | 11 | 10.5 | 14.5 |
| Hardest hand movement | 2.77 | 0.77 | 1.23 |
| Same-hand leaps per minute | 15.6 | 5.1 | 10.0 |
| Moments with crossed hands | 3.1% | 0.9% | 2.9% |
| Estimated level | 13.46 | 13.27 | (13 to 14) |
| Notes | 747 | 731 | 750 |

PEREK at 13+:

| | First chart | Now | Typical official 13+ |
|---|---|---|---|
| Serious rule problems | 34 | 0 | 0 |
| Rests per minute | 4.7 | 8.0 | 9.4 |
| Notes in the busiest second | 20 | 6 | 13 |
| Hardest hand movement | 4.12 | 1.02 | 1.27 |
| Same-hand leaps per minute | 25 | 6.3 | 10.2 |
| Estimated level | 13.6 | 12.8 | 13.7 |

## Round 2: hand positioning through note-type transitions

Feedback after round 1: still awkward where one kind of note hands over to
another (slide, tap, hold, touch), visible in the first 20 seconds. Four
instructions came with it: learn from DX charts (UNiVERSE to FESTiVAL PLUS
first), not utage or most pre-DX charts; AstroDX is played with one finger of
each hand; the other hand must be able to reach what comes next; and patterns
should lean slightly towards the right hand.

### What well-liked DX charts do with the hands

271 DX charts at level 13 to 14 that many players keep in their b50, played by
the simulator with one finger per hand (`tools/hand_study.py`):

| | Well-liked DX charts |
|---|---|
| Moves where a hand stays on its own half of the ring | 82% |
| Moves where a hand reaches the far side's two middle buttons (left hand on 2 or 3, right hand on 6 or 7) | 1.9% |
| Two-button chords with both notes on one side | 32% |
| Two-button chords on 2+3 or 6+7 | 0.5% (most charts: none) |
| The hand that taps a star also traces its slide | 94% |
| After a slide, hold or touch: same hand asked for a move of 3+ buttons within an 8th note | 0.2% to 2% depending on the pair |
| Same, tap to tap | 1.9% |
| Notes played by the right hand | 50.3% |
| First note after a rest played by the right hand | 51.8% |
| Moments with crossed hands | 3% |

Two things follow.

**Hands are not rotation-symmetric.** Round 1 rotated borrowed phrases freely
around the ring. A phrase written as "left hand here, right hand there" turned
by 45 or 90 degrees becomes both hands on one side. That is why generated
charts put chords on 2+3 or 6+7 in 7 to 8% of cases (official: 0.5%) and why
transitions felt wrong: the notes were official, their orientation was not.
Phrases may now only be mirrored left/right, flipped top/bottom or turned half
way, which keeps every note on the side its charter chose.

**The right-hand lean is not in the data.** Official charts are balanced to
within a point. The slight lean asked for is therefore a deliberate bias: when
two mirror images of a phrase play equally well, the right-heavier one is
taken. Generated charts come out at about 52% right hand.

### Changes

- Borrowing pool: DX charts only (UNiVERSE to FESTiVAL PLUS preferred);
  pre-DX charts only if they are in the top fifth by b50 popularity. Utage
  charts were never included.
- Simulator: one finger per hand. A hand cannot hit two buttons at once or tap
  while holding. Touch notes closer than about a third of the ring radius count
  as one press.
- The simulator's cost now includes where each hand belongs and which two-hand
  positions occur, both learned from the charts above. Phrase flips are chosen
  with it.
- Transition rule: after a slide, hold or touch (or into one), the same hand is
  never asked for a far move within an 8th note. The note is started from a
  reachable button instead (slides keep their shape) or dropped.
- More than two presses at once is a rule violation, touch notes included.
- Reference ranges are now taken from the 883 DX charts only.

### Result

The same fourteen held-out songs (medians unless noted):

| | Round 0 | Round 1 | Now | Official chart of the same songs |
|---|---|---|---|---|
| Charts with no serious rule problem (two-finger rules) | 0 of 14 | 4 of 14 | 14 of 14 | 6 of 14 |
| Chords on 2+3 or 6+7 (mean) | 8.1% | 6.5% | 0.5% | 2.3% |
| Two-button chords on one side | 45% | 43% | 29% | 36% |
| Hand on its own half | 80% | 80% | 85% | 82% |
| Hand on the far side's middle buttons | 3.9% | 3.3% | 1.3% | 1.9% |
| Hardest hand movement | 3.77 | 1.24 | 1.09 | 1.38 |
| Same-hand leaps per minute | 21 | 10.5 | 10 | 15.5 |
| Right-hand share | 50.9% | 50.7% | 51.9% | 50.1% |
| Rests per minute | 7.4 | 9.7 | 9.6 | 11.0 |
| Estimated level (targets were 13 to 14) | 13.46 | 13.27 | 13.61 | |

Official charts fail the two-finger rules more often than generated ones
because they are written for whole hands: clusters of touch notes meant for a
palm count as too many presses here.

PEREK at 13+:

| | Round 0 | Now | Typical DX 13+ |
|---|---|---|---|
| Serious rule problems (two-finger rules) | 44 | 0 | |
| Chords on 2+3 or 6+7 | 7.2% | 0.7% | 0.5% |
| Hand on the far side's middle buttons | 3.3% | 1.1% | 1.9% |
| Hardest hand movement | 3.89 | 1.27 | 1.46 |
| Same-hand leaps per minute | 35.5 | 11.0 | 14.0 |
| Rests per minute | 4.7 | 8.3 | 9.4 |
| Notes in the busiest second | 20 | 10 | 14 |
| Right-hand share | 50.1% | 53.4% | 50.3% |
| Estimated level | 13.6 | 13.2 | 13.7 |

(Round 0 numbers differ slightly from the earlier tables because the simulator
is now one finger per hand.)

### Still open after round 2

- The simulator treats inner touch sensors like buttons in the same direction.
  In practice the far hand reaches inner sensors more easily than outer
  buttons, so a few assignments around touch sweeps are stricter than a player
  would be.
- The hand model is learned from the simulator's own reading of official
  charts, not from recordings of players.
- The note-placement model is still trained on all charts with audio, pre-DX
  included; only the borrowed phrases and the hand model are DX-only.

## Round 3: holds, touches, which hand leads, and what follows a slide

Round 2's PEREK still felt wrong in four ways: the free hand was rushed to odd
places while the other hand held a note; touch notes popped up too fast in odd
places; the left hand led (the opening would have played better mirrored); and
slides left the hands somewhere awkward with no time to recover. Round 2's own
checks had passed that chart, so the first job was to find measurements that
did not.

### Watching players

Three hand-cam videos of well-liked charts were stepped through frame by frame
next to the chart and the simulator's predicted hands: INTERNET OVERDOSE
MASTER, BULK UP MASTER 14 and 強風オールバック MASTER.

What players do:

- A hold on a top button (1 or 8) is often taken by the **opposite** hand
  reaching over the top, so the near hand stays free for the taps below it.
  BULK UP: hold on 8 by the right hand while the left taps 5, 5, 6, 6; hold on
  1 by the left while the right taps 4, 4, 3, 3.
- Buttons next to the centre line (1, 8, 4, 5) are shared; 2, 3, 6, 7 belong
  to their side. A hold on 3 is always the right hand's, and then the left hand
  goes over the top for a tap on 1.
- During a hold the other hand plays near where it already is. Hands swap
  sides through slides, each hand tracing its own.
- Hold-and-tap figures alternate hands: left holds / right taps, then right
  holds / left taps.

The simulator's hand choice was wrong on some of these moments. The cause was
circular: its two-hand position table had been learned from its own reading of
charts. Variants were scored against 11 moments from the first two videos:

| side preference | two-hand table | moments right |
|---|---|---|
| learned strength | on (round 2) | 8 / 11 |
| none | off | 4 / 11 |
| half strength | half | 8 / 11 |
| full | off | 10 / 11 |
| **half** | **off** | **11 / 11** |

The third video was then used as a test the setting had not seen: 12 hold
moments, 11 right. The miss: after holding 3 with the right hand, the player
took the next hold on 4 with the left and tapped 1 with the right; the
simulator kept the right hand down. So: 22 of 23 checked moments, 11 of 12 on
unseen ones. All official reference ranges were recomputed with this setting.

### What well-liked DX charts do (290 charts, 13 to 14+)

`tools/transition_study.py`, `flow_own.py`, `touch_edges.py`,
`round3_eval.py`. "Round 2" is the previous generator on 14 held-out songs.

**Which hand leads.** Overall the right side has 50.3% of notes, so there is
no right bias in volume. The bias is in who starts:

| | well-liked DX | round 2 PEREK |
|---|---|---|
| first note of the chart on the right | 71% | left |
| first hold or slide on the right | 65% | left |
| opening 10 s right-heavier / left-heavier | 53% / 32% | left-heavier |
| first note after a 2-beat rest on the right | 56% | |
| streams start on the right | 58% | |

**While one hand holds.** The free hand is asked for a far move within an 8th
note in 1.5% of its moves (80% of charts: 0 to 3%). Round 2: 5.7%. Round 2
PEREK: 17.9%.

**Touch notes.** Touches do not travel outwards, so they are read later. Going
from ring notes into touches happens within an 8th note 25% of the time, and
coming back out 19%; three quarters of the time there is more room than that.
Round 2 PEREK: 57% and 67%.

**After a slide.** Charts do not rest as a whole after an awkward position
(next note within an 8th: 65%, same as anywhere else). What rests is the hand
that traced:

| where the slide left the hand | that hand gets a beat or more | round 2 | round 2 PEREK |
|---|---|---|---|
| at home | 41% | 30% | 33% |
| near the centre line | 39% | 24% | 14% |
| on the far side | 35% | 21% | 8% |
| hands crossed | 47% | 27% | 0% |

When the slide left the hand away from home, that hand is needed again within
an 8th in only 1.4% of cases. A note right on the end of a side-changing slide
is normal (36%) but round 2 did it after half of them.

### A model of where notes go

`autochart/handlm.py`: gradient-boosted trees that give the probability of
each button (or each of the 33 touch sensors) for the next note, from what was
just played (the last five notes with timing and position), what is still held
or being traced, the note's own type and length, and the beat position. Trained
on all DX charts 13 to 14+ and their mirror images, weighted by how well liked
the chart is. It does not use the simulator, so it cannot inherit its mistakes.
A note's "surprise" is -log2 of the probability of where it actually is.

The charts are split in three. Two models (one per third) steer the generator
together, and a note must look usual to both. The third model only grades;
nothing it knows went into the charts it grades. On charts it had not seen it
gives well-liked charts 1.97 bits per note, average ones 2.03 and disliked ones
2.05, so it has learned something about what players like. Round 2's PEREK
scored 2.51 bits (80% of well-liked charts: 1.77 to 2.23) and 3.41 in its
opening 10 seconds, the part reported as worst.

### Changes

- **Phrase orientation** (`generate._stitch`, final pass): each borrowed
  phrase is tried as is, mirrored, half-turned and both; the choice minimises
  placement surprise plus simulated hand effort, with a bonus for starting on
  the right (strongest for the chart's first note, then after a breather, then
  stream starts) and for a right-leaning opening 10 seconds.
- **Phrase joins**: switching between touches and ring notes within an 8th at
  a join costs extra.
- **Placement fixes** (`polish.orthodox`): a note above the 95th percentile of
  surprise (90th in the opening 10 s) is tried everywhere else; the closest
  place that reads naturally wins, if it breaks no rule. If nothing fits and
  the note is above the 99th percentile, it goes.
- **Touch gaps** (`polish.touch_edges`): beyond the official share, a lone
  touch among ring notes becomes a tap; otherwise the touch at the switch is
  dropped.
- **Breathers after slides** (`polish.settle`): a hand left away from home is
  never needed within an 8th; the share of slides after which the tracing hand
  rests a beat is raised to the official one, dropping the notes the music
  supports least; notes right on the end of side-changing slides are thinned
  to 40%.
- **Free hand during holds** (`polish.humanize`): a far move within an 8th
  while the other hand is pinned is moved within reach or dropped.
- **Chords on 2+3 / 6+7** are moved apart instead of only being reported.
- The level is checked again after the final pass, since these stages take
  notes out, and the density corrected if it drifted.

### Result

14 held-out songs, and PEREK. The grader and all references come from charts
or models the generator did not use.

| | well-liked DX | 80% of charts | round 2 | round 3 | PEREK r2 | PEREK r3 |
|---|---|---|---|---|---|---|
| first note on the right | 71% | | 79% | 100% | left | right |
| opening 10 s: notes on the right | 51% | 44 to 60% | 54% | 57% | 32% | 57% |
| during a hold: free hand quick and far | 1.5% | 0 to 3.0% | 5.7% | 0.8% | 17.9% | 0.0% |
| into touches within an 8th | 25% | 0 to 60% | 29% | 21% | 57% | 33% |
| out of touches within an 8th | 19% | 0 to 49% | 24% | 9% | 67% | 17% |
| after a slide: tracing hand rests a beat | 40% | 21 to 62% | 27% | 41% | 21% | 38% |
| slide leaves hand away, needed within an 8th | 1.4% | 0 to 4.2% | 1.1% | 0.3% | 0.0% | 1.4% |
| note right on a side-changing slide's end | 36% | 18 to 55% | 49% | 37% | 44% | 37% |
| chords on 2+3 or 6+7 | 0.9% | 0 to 2.8% | 0.6% | 0.0% | 0.7% | 0.0% |
| placement, bits per note | 1.97 | 1.77 to 2.23 | 2.13 | 1.94 | 2.51 | 2.15 |
| notes in places almost never used | 1.0% | 0.1 to 2.1% | 1.1% | 0.2% | 2.2% | 0.3% |
| opening 10 s, bits behind the natural place | 0.69 | 0.37 to 1.10 | 0.78 | 0.59 | 1.71 | 0.74 |

Rule problems stay at zero. The same rows now appear in `autochart.check` and
in the app's report.

### Honest limits of round 3

- **Over-corrected on the safe side.** Round 3 leaves touches less often
  within an 8th than official charts (9% against 19%), uses fewer touches
  overall (59 per 1000 notes against 75; 12% of notes during holds against
  38%), and almost never puts a note somewhere rare (0.2% against 1.0%). It is
  more predictable than a human chart.
- **The right-hand lead is stronger than official.** Every chart starts on the
  right (official: 71%) and 76% of re-entries after a rest do (official: 56%).
  That was the request, but it is a choice, not a measurement.
- **The placement model judges position only.** Whether a note should exist
  comes from the audio model and the borrowed phrases, as before.
- **Three videos, 23 moments.** Enough to catch the circular hand model, not
  enough to claim the simulator reads every pattern as players do. Its one
  miss was a shared centre-line button.
- **The measurements agreed with the complaints about round 2's PEREK**, which
  is why they are trusted more than round 2's. They have still not been
  confirmed by someone playing round 3's.

## Round 4: checking round 3 harder, blind spots, and the hand a player uses without thinking

Round 3's evidence was thin in three places: the videos had been read by the
same eyes that knew what the simulator expected, the left/right question
rested on a few counts, and nothing said what generated charts still do
differently from official ones. Two further ideas came from the player: notes
can sit in blind spots (stacked on each other, or under a raised arm), and a
person takes the next note with whichever hand feels natural, one step at a
time.

### Videos read blind

`tools/video_blind.py` turns a chart into questions ("a hold on button 2 is
pressed from 33.4 to 34.8; taps arrive on 5, 5, 3, 3: which hand does each?")
without the simulator's answer. A separate reader found a hand-cam video,
aligned it, and answered from the frames. `tools/hand_fit.py` scores the
answers.

| chart (one player each) | items | planning simulator | play-by-gut simulator |
|---|---|---|---|
| ラグトレイン MASTER | 59 | 48 | 55 |
| エゴロック MASTER | 46 | 44 | 44 |
| 噛み係 MASTER | 55 | 43 | 46 |
| all three | 160 | 135 (84%) | **145 (91%)** |
| holds and what the free hand does | 46 | 37 | **46** |
| openings | 24 | 23 | 23 |
| slides and what follows | 62 | 53 | 54 |
| touch notes next to ring notes | 28 | 22 | 22 |

"Planning" is the simulator of rounds 1 to 3: it keeps many hand assignments
alive and picks the most comfortable one over the whole passage. "By gut" gives
each note to the hand for which it is cheapest right now, with no look-ahead.
On the hold moments of the three round-3 videos the two versions give the same
answers, so nothing earlier is lost. **The simulator now plays by gut.** All
official reference ranges were recomputed with it; the round-3 findings about
slides survive unchanged (tracing hand rests a beat after 35 / 38 / 38 / 46% of
slides by where it ends, against 36 / 38 / 36 / 47% before).

Round 3's "22 of 23" was not a blind figure and should be read as such. Blind,
that simulator scored 84%.

Holds are settled: 46 of 46. Slides and touches are where the simulator is
still wrong about one moment in eight, and these did not yield to tuning. Tried
against all three videos, none better than the plain by-gut simulator (145):

| change | result |
|---|---|
| side preference 0 to 1, two-hand position term on or off | 138 to 145 |
| any look-ahead (2, 3, 5 or 20 assignments), any side setting | 135 to 143 |
| idle hands drift to a waiting position low on their side | 145, no answer changes |
| the hand that tapped a star keeps its slide | 142 to 143 |
| a hand that could not get back to its star in time is not used elsewhere | 143 to 146, holds drop to 44 |

The misses have a common shape: one hand does more than the simulator expects
(the right hand reaches across to tap a star on the left and traces it back;
the same hand chains three slides; one hand takes every centre touch). That is
a player's habit, different for each of the three, not something a chart
decides.

What the readers saw, all three players:

- Top-button holds (1, 2, 7, 8) are taken by the hand on that side, arm
  stretched; the free hand then plays everything else, including notes right
  beside or beneath the holding hand, reaching under or over the arm.
- Bottom-button holds (4, 5) go to whichever hand is free.
- The hand that taps a star usually traces its slide. Two slides leaving one
  button are split, each hand sweeping its own side.
- The tracing hand is used again at once when the next note is where it ended
  up (trace 5→7, straight back to 5 within a quarter second; trace 7→4 then
  the centre touch).
- Idle hands wait low: the right near buttons 3 to 5, the left near 5 to 7,
  or they are already on their next note.
- Touch notes in the middle are taken from below with flat fingers by the
  free hand, slightly early.

### Which way round a chart reads

`tools/orient_test.py`: a model learns to tell official DX charts from their
mirror images and is always tested on charts it has not seen. One note alone
gives it almost nothing (53%), but over a chart handedness is real:

| | reads better as it is than mirrored |
|---|---|
| well-liked charts, whole chart | 79% |
| well-liked charts, first 10 s | 64% |
| average / disliked charts, whole chart | 72% / 75% |

The round-2 PEREK that "would have been better mirrored" in its first seconds:
its opening sits at the 2nd percentile of official charts on this test. The
model agrees with the player without having been told.

### What still gives generated charts away

`tools/tell_apart.py`: a model tries to tell generated charts from the official
charts of the same 14 songs, note by note, tested on a song it has not seen. It
manages 0.67 (0.5 = cannot tell, 1 = always). Shuffling one kind of information
at a time shows where that comes from:

| information | gives away |
|---|---|
| rhythm (gaps, density, beat position) | 0.11 |
| kinds and timing of the last notes | 0.03 |
| side balance of the last 4 and 16 beats | 0.02 |
| the note's own kind and length | 0.01 |
| positions of the last notes | 0.01 |
| what is still held or traced | 0.00 |
| the note's own position | 0.00 |

So generated charts are not recognisable by where notes are, given what was
just played and what is held, which is what rounds 2 and 3 worked on. They are
recognisable by rhythm: official charts use 32nds and triplets (3.5% and 6% of
gaps) where generated ones use 16ths (0.3% and 1.6%), and round 3 had too few
holds, slides and touches (6.3 / 12.4 / 5.4% of notes against 8.2 / 13.7 / 6.4%
on the same songs). The second is fixed below; the first is deliberate for
32nds and a known weakness for triplets.

### Blind spots

`autochart/blind.py`, `tools/blind_spots.py`. Two kinds:

- **Under an arm.** A hand pinned on a hold or tracing a slide has its forearm
  between the hand and the player. A note that has to be read in the 0.35 s
  before it is hit, while that arm lies over its lane or sensor, is hidden.
  The geometry is a model (a straight strip from the hand to a point below the
  screen on that hand's side). Evidence that it means something: of the notes
  well-liked charts make the player read while a hand is pinned, 6.1% are under
  that arm; if the same notes were mirrored, 9.2% would be. Charters steer
  around the arm.
- **Stacked.** A head arriving in the tail of a hold on its own button; a
  touch on the lane of a hold that is still coming in; a touch on a sensor
  still showing the previous touch; a touch on the lane of a tap landing with
  it. Official charts: 1.2 per 1000 notes in total.

Round 3's charts had 2.0 stacked notes per 1000 and the round-2 PEREK 5.6,
most of them heads in a hold's tail.

The arm model was put to the videos as well: "is the lane to button 8 hidden
under a hand or forearm at 34.61?", twelve such frames in two videos, one of
them filmed from a head-mounted camera. Where the model said "in plain view"
the reader agreed 7 times out of 8 (the exception was the playing hand itself
arriving). Where it said "hidden" the reader agreed 2 times out of 4, with one
of the two misses a forearm touching the edge of the sensor. So the model is a
coarse one: good enough to keep notes out of the obvious shadow, not a
description of what a given player sees.

### The natural hand

`tools/intuitive.py` plays every chart both ways and counts the notes where the
natural hand is not the one a planner would pick. Well-liked charts: 7 per 100
notes (80% of charts: 3 to 11), and following the gut costs almost nothing in
effort. Generated charts: 5.5 to 6.3 per 100. Generated charts do not ask for
more chart knowledge than official ones.

### Why PEREK is not a 13+

On the estimator's scale official 13 charts read 13.15 and 13+ charts 13.65.
PEREK comes out at 13.1 to 13.3 whatever is tried. The reason is in the audio:
onset strength at 16th-note positions between the 8ths is a quarter of the
strength on the 8ths, in every 8-bar section but the first two and the last,
and the placement model gives those positions a 3% chance of a note. Official
13+ charts at 135 to 160 BPM have 41% of their notes in 16th streams; PEREK has
nothing to hang them on. A 13+ of this song would need 16ths the music does not
have.

### Changes

- **Simulator**: plays by gut (`player.BEAM = 1`); everything measured with it
  was recomputed.
- **Note mix**: the per-kind bias was recalibrated against what the final pass
  removes, and a guard checks each song: if holds, slides or touches come out
  outside the range that 70% of official DX charts of the level fall in, the
  bias leans against it, before level tuning and again after the final pass.
  (Without the guard the recalibrated bias gave PEREK 32% holds.)
- **Blind spots** (`polish.unblind`): a hold whose button gets a new head
  within 0.15 s of its end is let go earlier; a tap or touch under a pinned
  arm, or drawn on another note, moves to the most natural place in plain view
  if one reads about as naturally.
- **Right-hand lead**: retuned for the new simulator, with a term that keeps
  the whole chart near 51% right, so that leading right does not add up to a
  right-heavy chart.
- **Breather after a side-changing slide**: the share of such slides after
  which nothing happens for a beat is raised to 11% (official 12%) by dropping
  the least supported light notes.
- **Free hand during a hold, last word**: later stages could move a note back
  out of reach; a final pass drops any plain tap or touch that still asks the
  free hand for a far move within an 8th, beyond the official 1.5%.
- **Checker and app**: rows for blind spots and the natural hand.

### Result

Fourteen held-out songs, charted before and after, and PEREK. "Official" is
the pooled value of 290 well-liked DX charts; the range is where 80% of them
fall.

| | official (range) | round 2 | round 3 | round 4 | PEREK r2 | PEREK r3 | PEREK r4 |
|---|---|---|---|---|---|---|---|
| first note on the right | 71% | 79% | 100% | 100% | no | yes | yes |
| opening 10 s: notes on the right | 51% (44–60) | 54% | 57% | 57% | 32% | 57% | 60% |
| all notes on the right | 50.3% (48.8–51.9) | 52.2% | 51.7% | 51.3% | 50.6% | 50.2% | 50.9% |
| first note after a 2-beat rest on the right | 56% | 57% | 76% | 63% | | | |
| stream starts on the right | 58% | 58% | 60% | 58% | | | |
| mirror test: opening 10 s reads the right way round | 64% | 57% | 93% | 71% | 2nd pct | 91st pct | 89th pct |
| mirror test: whole chart reads the right way round | 79% | 86% | 86% | 100% | 55th pct | 39th pct | 55th pct |
| during a hold: free hand's move is quick and far | 1.5% (0–3.0) | 5.7% | 0.8% | 0.0% | 17.9% | 0.0% | 0.0% |
| into touch notes within an 8th | 25% (0–60) | 29% | 21% | 17% | 57% | 33% | 27% |
| out of touch notes within an 8th | 19% (0–49) | 24% | 9% | 11% | 67% | 17% | 14% |
| after a slide: that hand rests a beat or more | 40% (20–63) | 25% | 40% | 41% | 21% | 36% | 36% |
| slide left the hand out of place, needed within an 8th | 1.5% (0–4.6) | 1.2% | 0.6% | 0.7% | 0.0% | 1.5% | 0.0% |
| side-changing slide, then nothing for a beat | 12% (3–23) | 6% | 11% | 10% | 5% | 6% | 12% |
| placement, bits per note | 1.97 (1.77–2.23) | 2.13 | 1.94 | 1.95 | 2.51 | 2.15 | 2.20 |
| placement, opening 10 s, bits behind first choice | 0.69 (0.37–1.10) | 0.78 | 0.59 | 0.60 | 1.71 | 0.74 | 0.81 |
| notes read under a pinned arm, per 1000 | 3.6 (0–8.8) | 3.5 | 2.7 | 1.9 | 0.0 | 5.2 | 0.0 |
| stacked notes, per 1000 | 1.2 (0–3.3) | 2.8 | 2.0 | 0.0 | 5.6 | 0.9 | 0.0 |
| natural hand is not the planner's, per 100 notes | 7.0 (3.2–10.7) | 6.3 | 6.1 | 5.5 | 2.9 | 4.2 | 6.5 |
| holds / slides / touches, share of notes (same 14 songs: 8.2 / 13.7 / 6.4%) | | | 6.3 / 12.4 / 5.4 | 6.8 / 13.5 / 7.1 | | | |
| told apart from the official chart of the same song (0.5 = cannot) | | 0.66 | 0.67 | 0.65 | | | |

Percentiles place one chart among official charts on the mirror test. Rows
left blank for PEREK have too few cases in one chart to mean anything (three
rests, three streams).

The PEREK opening, hand by hand over its first 16 beats. Round 2 opened with
the left hand parked on holds at 7, 6, 5 while the right hand picked off
touches; round 3 put the holds on the right; round 4 keeps that and no longer
sends the left hand across to button 4:

```
round 2   L hold7  R touch  L hold6  L hold5  R tap8 R tap8  L hold6  R touch  L hold7 ...
round 3   R hold3  L touch  R hold2  R hold1  L tap4 L tap4  R hold2  R touch  R hold3 ...
round 4   R hold3  R touch  R hold2  R hold2  R touch  R hold3  L touchC  L hold6  R touch ...
```

PEREK round 4: 1,181 notes, 88 holds, 108 slides, 135 touches, estimate 13.1,
no serious rule problems, no blind spots, every row of the checker inside the
official range except the two that say it is easy for its level (busiest
second 8 notes against 9 to 25; hardest moves reach the hand limit only at
1.7x speed).

### Honest limits of round 4

- **Nobody has played these charts.** Every number above is a stand-in for
  that. The stand-ins are better grounded than in round 3 (a simulator checked
  blind against three players, a mirror test and a tell-apart test that learn
  from official charts only), but they are still stand-ins.
- **Three videos, three players, 160 moments.** The by-gut simulator is right
  about 91% of them, all of the hold moments, 87% of slide moments and 79% of
  touch moments. A chart tuned with it can still ask for a hand the player
  would not use about once in ten transitions around slides and touches.
- **The arm-cover model is coarse**: 9 of 12 frames, and only half of its
  "hidden" calls confirmed.
- **Rhythm is still what gives a generated chart away** (0.08 to 0.11 of the
  0.65). No 32nds, few triplets.
- **Touch notes during holds**: 16 to 18% of the notes played during a hold
  against 38% pooled over official charts, which vary from none to 75%.
- **PEREK is about 13.1, not 13+**, for the reason given above.

## Round 5: habit or rule, close calls, handedness, and the opening

Round 4 ended on doubts that this round set out to remove: the simulator
disagreed with players at slides and touches and nobody could say whether that
was the simulator or the player; nothing measured what happens when a player
takes a note with the *other* hand than the one the chart was tuned for; the
arm-shadow model had been checked on 12 frames; and openings were judged by an
average, not one chart at a time.

### A second player on the same chart

A second, unrelated player of ラグトレイン MASTER (video `0D9NvWV0_-0`, filmed
over the right shoulder) was read blind with the same 59 questions as the
first.

| ラグトレイン, 59 moments both readers could see | |
|---|---|
| the two players use the same hand | 55 (93%) |
| ... on holds and the free hand during them | 17 of 17 |
| ... on slides and what follows | 21 of 23 |
| ... on touch notes next to ring notes | 10 of 11 |
| where the players agree, the simulator gives that hand | **54 of 55 (98%)** |
| where they differ (4), the simulator sides with the first / the second | 2 / 2 |

Two good players differ from each other on about one moment in fourteen, all
of them slides, touches or a tap beside a hold, none of them holds, and the
simulator is wrong almost only there. The one moment where both agree and the
simulator does not (a star on button 5 right after a trace that ended on 7:
both go straight back with the left hand) is one it calls nearly even.

The second player also settled a moment the simulator had wrong for both: a
one-beat hold on button 3 with a slide leaving the same button. Both players
keep the right hand on the hold **to its end** and trace the slide with the
left. The simulator had let the holding hand go 0.2 s early, which the game
would allow. It now keeps a hand on its hold until 0.1 s before the end
(`player.HOLD_FREE`); references recomputed (old ones in `data/refs_hold02/`).

### Five reads, five players

A fifth chart (リモコン MASTER, video `BhKyBB6Xoiw`, camera high on the left)
was read with a new question set (`VB_SET=v3`) that also asks where the
forearm of a holding hand lies.

| | moments | planning | by gut |
|---|---|---|---|
| ラグトレイン, first player | 59 | 49 | 56 |
| ラグトレイン, second player | 59 | 49 | 56 |
| エゴロック | 46 | 44 | 44 |
| 噛み係 | 55 | 44 | 46 |
| リモコン | 70 | 68 | 66 |
| all | 289 | 254 (88%) | **268 (93%)** |
| holds and the free hand | 82 | 67 | **82** |
| openings | 40 | 39 | 39 |
| slides and what follows | 110 | 97 | 97 |
| touch notes next to ring notes | 57 | 51 | 50 |

Tried on top of this and left out: tracing slides ahead of the star, which
the second player visibly does (slides better, total not); and choosing the
hand for a hold by what arrives during it, which sounds sensible and is wrong
for ring holds: holds drop from 82 of 82 to 79 (only when the hands are nearly
tied) or 67 (always). Players take a ring hold with the hand of that side and
let the free hand reach, whatever follows.

One exception was made without video evidence, because the reads contain no
such note: a hold in the *middle* of the screen belongs to neither side, and
there the simulator now gives it to the hand the notes during it do not need
(`player.HOLD_LOOK`). It changes 3 of 82,468 moves in 97 official charts and
none of the 289 read moments. It matters for generated openings (below).

### The simulator knows when it does not know

For every note the simulator has a cost for each hand. The gap between them
predicts whether it is right:

| cost gap to the other hand | moments | simulator right |
|---|---|---|
| under 0.15 | 18 | 11 (61%) |
| 0.15 to 0.40 | 19 | 15 (79%) |
| 0.40 to 1.0 | 104 | 98 (94%) |
| over 1.0 | 148 | 144 (97%) |

By kind: taps 87 of 89, holds 67 of 68, touches 33 of 38, slide stars 31 of
35, slide traces 50 of 59. Where one hand is clearly cheaper (gap over 0.4,
87% of moments) it is right 96% of the time. Under 0.4 it is right 70% of the
time, and those are the moments where the two ラグトレイン players differ too.
Three of its misses are touches on the centre line that it calls even and
gives to the right hand; the players took them with the left.

### Close calls: the chart has to work with either hand

That changes the question. For a close call it is not "which hand will the
player use" (they differ) but "does the chart still play if they use the
other one". `tools/either_hand.py` finds every close call (gap under 0.4),
gives the note to the other hand, and plays the next 0.8 s from there.

| | official (range) | round 2 | round 3 | round 4 | round 5 | PEREK r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|---|---|
| close calls per 100 moments | 22.6 (16.9–28.8) | 22.0 | 23.3 | 22.7 | 22.5 | 19.6 | 22.5 | 21.1 | 19.4 |
| other hand leads into a move no hand can make | 1.7% (0–3.8) | 2.0% | 1.2% | 1.2% | 0.8% | 0% | 0% | 0% | 0% |
| the same, close calls on touch notes | 1.1% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| other hand makes the next moves hard | 4.6% (0.7–9.6) | 5.4% | 3.2% | 4.3% | 3.8% | 1.5% | 0.4% | 0.5% | 1.6% |
| extra effort in the next 0.8 s | 0.04 | 0.07 | 0.06 | 0.07 | 0.07 | 0.05 | 0.08 | 0.07 | 0.07 |

About one moment in five is a close call, in official charts as in generated
ones, and official charts are forgiving about them: the other hand costs 0.04
of effort more and ends in an impossible move 1.7% of the time. Generated
charts are as forgiving or more. This is the strongest answer available
without a player to the worry that a chart tuned with a 93% simulator asks for
the wrong hand: where the simulator may be wrong, the other hand works too.
The checker and the app show both rows for any chart.

### The arm, measured

On the fifth video the reader was asked, for seven holds, where the holding
hand's forearm crosses the rim of the screen (or whether it lies over the
screen at all), and for five notes whether they were hidden just before being
hit.

| | |
|---|---|
| forearm over the screen or not | model right on 7 of 7 |
| where it crosses the rim (5 frames) | off by 0.44 buttons on average |
| best other shoulder point on a grid | 0.40 buttons: no reason to move it |
| note hidden or in plain view, this video | 5 of 5 |
| ... all three videos asked | 14 of 17; "hidden" 3 of 5, "in plain view" 11 of 12 |

What the reader saw agrees with the model's picture: holding 8 or 7, the left
forearm lies down the left of the screen over the inner sensors on that side
and leaves near the 5–6 border; holding 1 or 2, the right forearm leaves past
button 3; bottom holds put no forearm over the screen; the free hand reaches
*under* the holding arm, never over it.

### Handedness, learned instead of counted

The placement model learns from every chart and its mirror image, so it cannot
tell left from right; the right-hand lead had been a set of counted rules
(first note, first hold, streams). `autochart/orient.py` adds the missing
half: a model that tells notes of official charts from notes of their mirror
images. For a note with log-odds z of being the right way round, the handed
probability is the symmetric one times 2·sigmoid(z), so log2(2·sigmoid(z)) is
a number of bits and can be added to the placement model's. Each phrase is
flipped the way that reads more like the real thing (weight 1, doubled in the
first ten seconds).

To keep the test honest the official charts were split in two: one half
trains the model the generator uses, the other half trains the grader
(`tools/orient_test.py`). One note says little (53% told apart), so how much
does a verdict on one chart mean? On 56 generated charts made before either
model existed, the two agree on which way round the first ten seconds read for
88% (correlation 0.64), and for 86% on the whole chart (0.82).

### Openings, one at a time

`tools/openings.py` prints one line per chart: share of the first ten seconds
on the right, share the right hand plays, the longest run the left hand plays
alone, the grader's verdict, the first moves. Well-liked official charts: 51%
on the right (80% of charts between 43 and 60), the right hand plays 50% (43
to 58), under 40% in 6% of charts; a run by the left hand alone longer than
40% of the opening in 1.7%.

Looking at charts one at a time showed what the averages hid. Round 4's set
averaged 56% on the right, and five of its fourteen openings read better
mirrored. Three causes, three fixes:

- **Phrases flipped by noise.** The counted rules decide little when the
  simulated cost of both ways round is the same. The handedness model decides
  those.
- **Too much or too little on one side** (`polish.open_balance`). A borrowed
  phrase is flipped as a whole, so an opening comes out right-led or left-led
  with little in between. Above 58% on the right (or below 46%), single taps
  and touches move to their mirror place until it is 55% (50%), those the
  other side's hand had to reach across for first; never the first note,
  breaks or chords, and only if the place reads about as naturally, is in
  plain view, breaks no rule and asks no more of the hands.
- **The right hand parked.** One song opened with a long touch-hold in the
  centre and a run of taps on the left: the right hand holds, the left hand
  plays nine notes in ten. No average shows that, and the two handedness
  models disagreed about it. The finished chart is now asked directly who
  plays its opening; if the right hand plays under 40% of it, or the left hand
  plays more than 40% of it in one run, the chart is laid out again with the
  opening mirrored and the better of the two is kept. That needed the
  centre-hold rule above: without it the simulator kept the right hand on the
  centre hold both ways round and the later passes moved the notes back.

| first ten seconds, 14 held-out songs | official | round 2 | round 3 | round 4 | round 5 |
|---|---|---|---|---|---|
| on the right, average (lowest to highest chart) | 51% | 54% (39–73) | 56% (42–71) | 56% (33–81) | 53% (47–60) |
| charts outside 44–60% | 20% | 6 of 14 | 5 | 5 | 1 |
| right hand plays, average (lowest chart) | 50% | 50% (16) | 58% (42) | 56% (40) | 55% (42) |
| read the right way round (grader) | 64% | 7 of 14 | 13 | 9 | **13** |
| the chart that reads worst, among official charts | | 4th pct | 8th | 9th | **37th** |

### Slides: what the later stages undid

Two things came out of re-measuring after every stage rather than after the
one that fixes them:

- Level tuning and the mix guard add notes after the slide and touch passes
  have run, and can use up the time those passes made. The touch-edge pass and
  the slide-rest pass now run once more at the very end.
- When a slide leaves a hand out of place and that hand is needed at once for
  a hold, a slide or a break, there was nothing light to drop. If that note is
  not where the slide ended (ending on 5 and starting the next star on 5 is a
  chain, and fine), the slide itself becomes a tap, so no hand is carried
  away.

The slide-rest targets were re-measured with the current simulator (the hand
rests a beat or more after 41 / 38 / 37 / 45% of slides, by where it ends).

### Result

Everything re-measured with the simulator as it now stands, which is stricter
about holds than round 4's (a hand stays on its hold to the end), so a few
round-2 to round-4 figures are worse here than in the tables above.

| | official (range) | round 2 | round 3 | round 4 | round 5 | PEREK r2 | r3 | r4 | r5 |
|---|---|---|---|---|---|---|---|---|---|
| first note on the right | 71% | 79% | 100% | 100% | 93% | no | yes | yes | yes |
| first hold or slide on the right | 65% | 79% | 86% | 93% | 71% | no | yes | yes | yes |
| opening 10 s: notes on the right | 51% (44–60) | 54% | 57% | 57% | 54% | 32% | 57% | 60% | 57% |
| opening 10 s: notes the right hand plays | 50% (43–58) | 50% | 58% | 56% | 55% | 51% | 39% | 54% | 52% |
| all notes on the right | 50.3% (48.8–51.9) | 52.2% | 51.7% | 51.3% | 51.9% | 50.6% | 50.2% | 50.9% | 50.1% |
| stream starts on the right | 58% | 58% | 60% | 58% | 59% | | | | |
| mirror test, first 10 s (percentile for one chart) | 64% | 50% | 93% | 64% | 93% | 0th | 97th | 97th | 96th |
| mirror test, whole chart | 78% | 79% | 86% | 86% | 100% | 37th | 59th | 59th | 28th |
| during a hold: free hand's move is quick and far | 1.8% (0–6.7) | 6.5% | 2.4% | 1.5% | 0.0% | 16.3% | 2.4% | 2.4% | 0.0% |
| into touch notes within an 8th | 25% (0–60) | 29% | 21% | 17% | 15% | 57% | 33% | 27% | 28% |
| out of touch notes within an 8th | 19% (0–49) | 24% | 9% | 11% | 10% | 67% | 17% | 14% | 16% |
| after a slide: that hand rests a beat or more | 39% (20–63) | 25% | 39% | 41% | 43% | 20% | 36% | 35% | 40% |
| slide left the hand out of place, needed within an 8th | 1.5% (0–4.6) | 1.2% | 0.9% | 0.7% | 0.1% | 0.0% | 1.5% | 0.0% | 0.0% |
| side-changing slide, then nothing for a beat | 12% (3–23) | 6% | 11% | 10% | 13% | 5% | 6% | 12% | 11% |
| close calls where the other hand cannot go on | 1.7% (0–3.8) | 2.0% | 1.2% | 1.2% | 0.8% | 0% | 0% | 0% | 0% |
| placement, bits per note | 1.97 (1.77–2.23) | 2.13 | 1.94 | 1.95 | 1.96 | 2.51 | 2.15 | 2.20 | 2.12 |
| placement, opening 10 s, bits behind first choice | 0.69 (0.37–1.10) | 0.78 | 0.59 | 0.60 | 0.58 | 1.71 | 0.74 | 0.81 | 0.82 |
| notes read under a pinned arm, per 1000 | 4.4 (0–10.1) | 4.1 | 3.5 | 2.8 | 1.7 | 0.8 | 5.2 | 1.7 | 0.0 |
| stacked notes, per 1000 | 1.2 (0–3.3) | 2.8 | 2.0 | 0.0 | 0.0 | 5.6 | 0.9 | 0.0 | 0.0 |
| natural hand is not the planner's, per 100 notes | 6.9 (3.3–10.8) | 6.4 | 6.3 | 5.5 | 5.6 | 3.5 | 4.1 | 5.3 | 2.7 |
| holds / slides / touches, share of notes (same 14 songs: 8.2 / 13.7 / 6.4%) | | | 6.3 / 12.4 / 5.4 | | 7.5 / 14.3 / 5.6 | | | | |
| told apart from the official chart of the same song (0.5 = cannot) | | 0.66 | 0.67 | 0.65 | 0.68 | | | | |

The PEREK opening, hand by hand:

```
round 2   L hold7  R touch  L hold6  L hold5  R tap8 R tap8  L hold6  R touch  L hold7 ...
round 3   R hold3  L touch  R hold2  R hold1  L tap4 L tap4  R hold2  R touch  R hold3 ...
round 4   R hold3  L touch  R hold2  R hold2  L touch  R hold3  L touchC  L hold6  R touch ...
round 5   R hold3  L touchB4  R hold2  R hold2  L touchE4  R hold3  L touchC  L hold6  R touchE5  R hold3  L touchE6 ...
```

PEREK round 5: 1,196 notes (66 holds, 119 slides, 150 touches, 27 breaks), no
serious rule problems, no blind spots, no close call the other hand cannot
play. Three rows of the checker are outside the official range, all on the
easy side (hardest moves reach the hand limit only at 1.7x speed; 2.7 notes
per 100 where the natural hand is not the comfortable one against 3.3 to 10.8;
far-side reaches at the bottom of the range). A second export is byte for
byte the same file.

Its level estimate is 12.6. Six seeds of the same song at the same density
give 12.6 to 13.2 and the round-4 chart was 13.1: with 5% of its notes in
fast runs, a handful of them decide whether the estimator sees jacks or
trills. Seed 0 was kept because it is the best of the six on everything above
(the 13.2 one has 65% of its opening on the right). Read "about 12.6 to 13.1".

### Honest limits of round 5

- **Nobody has played these charts.** Every number above is a stand-in for
  that.
- **Five videos, five players, 289 moments, one chart seen with two players.**
  The simulator matches 93% of them: every hold moment, 88% of slide moments,
  88% of touch moments. On the one chart with two players they disagree with
  each other about as often as the simulator disagrees with them, and the
  close-call check says generated charts survive the other choice. That is
  an argument, made on 59 moments, not a measurement of how a chart feels.
- **The centre-hold rule is reasoned, not observed**: no read contains a
  touch-hold on the centre line. Three centre touches the simulator gives to
  the right hand were taken with the left.
- **One chart's handedness verdict is noisy**: two models trained on different
  halves agree on 88% of openings.
- **One of the fourteen test songs** now opens with the left hand on a centre
  hold and the right hand playing 92% of the first ten seconds. That is the
  right-handed way round, and rarer than anything official (0.3% of official
  openings go over 85%).
- **The arm model was measured on one more video only** (7 forearm frames, 5
  cover frames).
- **Side balance of recent notes** gives generated charts away a little more
  than before (0.03 of the 0.68, from 0.02): the handedness term is visible to
  the tell-apart test. Rhythm is still most of it (0.10).
- **Touch notes during holds**: 11% of the notes played during a hold in the
  test set against 38% pooled over official charts, which vary from none to
  75%.
- **PEREK is about 12.6 to 13.1, not 13+.**

## Round 6: songs without fast runs, the hand beyond a hold, sections, and more players

Round 5 ended with a chart that passed every transition check and still read
as 12.6 against a request for 13+, with three checker rows outside the
official range, a player-habit claim resting on one chart, and a centre-hold
rule nobody had seen played. This round takes those in turn. The centre-hold
rule turned out to be wrong, and it had been hiding the plainest case of the
first complaint (one hand left on a hold, the other sent across it).

### Why PEREK read 12.6: the song has no 16th notes

The placement model gives every 1/96-measure slot a probability of carrying a
note. Averaged over the 16th-note positions that lie between 8ths, that is a
measure of how much fast material a song has. It tracks what charters do: over
116 official songs at 125 to 170 BPM its correlation with the share of 16ths in
the official chart is 0.84. Their median is 0.107. PEREK's is 0.019, the lowest
of all 116.

So the round-5 chart could only be 8th notes (its fastest fifth of gaps is
0.203 s, an 8th at 148 BPM), and level tuning, asked for 13+, did the one thing
left to it: 78% of all 8th positions filled, 5.5 notes per second, 15% quiet
time, slides down to 9.7%. That is note padding, and the estimator was right
not to be impressed.

### What charters do with such songs

Official DX charts whose fastest fifth of gaps is 0.17 s or longer (8ths at up
to about 176 BPM and nothing faster):

| level | such charts | of all charts of the level |
|---|---|---|
| 13 | 101 | 349 (29%) |
| 13+ | 20 | 308 (6%) |
| 14 | 1 | 163 |

The songs most like PEREK by that measure are all level 13 (ラグトレイン,
奇々解体, プリズム△▽リズム, ロウワー, はじまりの未来). The 121 charts at 13 and 13+
are not denser 8th-note charts; they are differently built:

| | charts without fast runs (median) | round-5 PEREK |
|---|---|---|
| slides, share of notes | 17.4% | 9.7% |
| holds | 8.1% | 6.1% |
| touch notes | 6.2% | 12.5% |
| notes per second | 4.57 (88% of them under 5.29) | 5.48 |
| onsets per second | 3.37 | 4.01 |
| quiet time | 29% | 15% |

The generator now recognises such a song (16th measure under 0.06 and 8ths at
least 0.17 s apart) and charts it with the mix and the density limits of those
121 charts instead of the level's (`tools/slow_ref.py`, `data/slow_ref.json`):
slides 14.5 to 21%, holds 6.5 to 11%, at most 5.3 notes per second and 3.9
onsets per second, at least 19% quiet time. The app says so when it happens.

What the class has and these charts still do not: a few 16th-note ornaments
(5% of the class's gaps are under 0.1 s) and notes played during slides (3.1%
of notes against 0.6%). Both are left out on purpose. The first is rhythm the
song does not contain, which was the first complaint about the early charts;
the second is what the rest after a slide removes.

Tried and dropped: preferring phrases borrowed from those 121 charts (no
systematic gain on two seeds, 12.83 to 12.60 and 12.70 to 12.93, and more
checker rows outside); pushing slides to 25% in the old mode (the estimate
rises to 13.5 with the density still at its ceiling).

### How far the level estimate can be trusted

Out of sample (5-fold, 3,200 charts) the estimator is calibrated where it
matters here: official 8th-note charts at 135 to 160 BPM that it reads as 12.3
to 12.9 are 12.65 on average, and 27% of them are 13.0 or higher; charts
without fast gaps that it reads as 12.7 to 13.0 are 12.78 on average (middle
half 12.6 to 13.1). Among such charts rated 12.5 or more, 36% are 13.0+. So
"reads 12.9" means "about 12.8, one chance in three of a 13".

Two attempts to improve it did not earn their place: stream measures without
the hard limit at 0.2 s (an 8th at 148 BPM is 0.203 s) made 8th-note charts at
140 to 150 BPM worse (mean error -0.35 to -0.43), and 28 more features lowered
the overall error from 0.411 to 0.389, which is not worth re-tuning every song
for.

### The checker's ranges, applied to official charts

Every range in the checker holds 80% of official charts, so official charts
are outside a few rows themselves. Sixty well-liked DX charts of 13 to 14 are
outside on a median of 5 of the checker's 38 rows (80% of them between 2 and
8); 29 official 8th-note charts at 13 and 13+ on a median of 5. The checker
now prints that next to its own count (`tools/check_ref.py`), so "3 rows
outside" can be read for what it is.

### The free hand beyond a hold

The check used since round 2 asks how fast and how far the free hand moves
while the other one holds. It cannot see a note that is near but on the wrong
side of the holding hand: the left hand playing to the right of the right
hand, or the reverse, which means passing over or under the held arm.
`tools/hold_cross.py` counts those (hands from the by-gut simulator; a note
counts when it lies more than 0.15 of the screen radius beyond the held one).

| share of the free hand's notes, by-gut simulator | well-liked DX | round 5 | round 6 | 80% of official charts |
|---|---|---|---|---|
| notes played during the other hand's hold: beyond the holding hand, % | 8.2 | 13.9 | 3.9 | 0.0 - 17.9 |
| the same, holds of 0.75 s or more, % | 7.1 | 20.2 | 3.4 |  |
| holds during which the free hand has to play beyond the holding hand, % | 14.3 | 13.7 | 6.9 | 0.0 - 37.3 |

On holds of 0.75 s or more, stitched charts asked for the crossing nearly
three times as often as official ones: 53 of 262 notes in the fourteen round-5
test songs, where the official share would give 19. (The table is measured
with the simulator as it stands at the end of this round. With the round-5
look-ahead on centre holds, which is how the problem was first seen, it was 35
of 259; the difference is the subject of a section below.) In the blind video
reads the free hand played 53 notes during a hold and 6 of them lay beyond the
holding hand (11%), so the official figure is what players actually do.

Borrowed phrases each bring their own hold
and their own free-hand notes; joined, the free hand of one phrase lands on
the far side of a hold that began in another. The placement model reads each
note against the notes just played and cannot see which hand is pinned.

Of a first sample of 46 such notes, 10 could simply move to their mirror place; 22 would read
clearly less naturally there, 7 are on the centre line, the rest are slides or
would be harder to reach. So the fix (`polish.uncross`) has two moves: mirror
the note (a single tap, touch or hold, with the same conditions as every
other move in the polish stage), or let the hold go earlier, just before that
note, never to less than 40% of its length. It stops at the official share;
the test songs end below it (3.4% against 7.1%) because the limit on centre
holds, below, removed most of what it would have left in.

Where the free hand's ring notes sit relative to the held button was compared
as well (same tool), and that did not improve: 12% of those notes would have
to move to match official charts in round 5, 16% now. Generated charts put the
free hand on the button next to the held one less often than official charts
do (14% of its notes on the next button clockwise against 22%) and two or
three buttons round the other way more often.

### Sections that read left-handed

The first pass of this round produced a PEREK chart whose opening was right
(55% of notes on the right, the right hand playing 57%) and which, as a whole,
read better mirrored: 8th percentile of official charts. The handedness model,
applied to the stretches between rests (a beat or more with nothing held),
shows where that came from: one section of 170 notes reading left-handed by 10
bits.

| | charts with a section reading left-handed by over 3 bits | over 5 | over 8 | whole chart reads right-handed |
|---|---|---|---|---|
| well-liked DX, not seen by the model (60) | 45% | 12% | 5% | 72% |
| official, no fast runs (60) | 25% | 5% | 3% | 65% |
| generated, 14 test songs, round 5 | 36% | 7% | 7% | 93% |
| PEREK, nine seeds, first pass of this round | 67% | 22% | 22% | 67% |
| generated, 14 test songs, now | 7% | 0% | 0% | 100% |
| PEREK, nine seeds, now | 67% | 0% | 0% | 89% |

Two things follow. Charts for songs without fast runs carry less handedness
altogether: fast runs are where it shows, and official charts of that kind
read right-handed as a whole only 60% of the time (the rest: 77%), with a
median of +0.006 bits per note against +0.017. And long, strongly left-handed
sections are rare in official charts and were not rare in PEREK.

Raising the weight of handedness when a chart is laid out did not fix it (the
chart above went from -6.6 bits to -3.7 with three times the weight and to
-13.7 with six times: the sum over a chart is mostly noise at that scale). What
works is direct: a section that reads left-handed by more than 5 bits is
mirrored, if the mirrored section breaks no more rules, hides no more notes
under an arm and asks no more of the hands (`polish.rehand`). Nothing is held
across a rest, so a section can be mirrored on its own. The first ten seconds
are left to the opening's own checks.

### Where slides start and end

`tools/slide_ends.py`, for every traced slide: on which side its star sits for
the hand that plays it, where it leaves that hand, and how soon the hand is
needed again.

|  | well-liked DX | round 5 | round 6 | 80% of official charts |
|---|---|---|---|---|
| traced slides per 100 notes | 12.1 | 12.6 | 11.3 |  |
| star sits on the other hand's side, % | 21.3 | 15.4 | 17.2 | 12.9 - 31.4 |
| slide travels a beat or more, % | 22.2 | 10.1 | 19.2 |  |
| slide leaves the hand on its own side, % | 41.2 | 40.7 | 43.2 |  |
| ... in the middle, % | 30.2 | 31.7 | 31.9 |  |
| ... on the far side, % | 20.2 | 20.0 | 16.9 |  |
| ... crossed over the other hand, % | 8.4 | 7.6 | 8.0 |  |
| far side or crossed, together, % | 28.5 | 27.6 | 25.0 | 18.3 - 38.6 |
| ended on its own side: hand needed again within an 8th, % | 2.4 | 3.0 | 2.1 |  |
| ended in the middle: needed within an 8th, % | 1.2 | 0.2 | 0.5 |  |
| ended far or crossed: needed within an 8th, % | 2.7 | 0.0 | 0.0 |  |
| ended on its own side: hand rests a beat or more, % | 42.1 | 42.4 | 42.8 |  |
| ended in the middle: rests a beat or more, % | 39.1 | 41.3 | 41.0 |  |
| ended far or crossed: rests a beat or more, % | 39.8 | 44.4 | 45.3 |  |

Where slides end matches, and the hand is not rushed afterwards: after a slide
that leaves it on the far side or crossed over the other hand, it is never
needed again within an 8th note, and gets a full beat's rest 45% of the time
(official: 40%). What did not match in round 5 is how long slides take (third
row), which is the subject of the section after next.

### Touch notes: how far, how fast

The touch complaint was about a touch note in an odd place arriving fast while
the hand is somewhere else. The round-3 measure (ring to touch within an 8th)
counts the timing only. `tools/touch_reach.py` adds the distance: for every
touch note, how far the hand that plays it has to come and how long it has
been free.

| touch notes | well-liked DX | round 5 | round 6 | 80% of official charts |
|---|---|---|---|---|
| the playing hand had an 8th note or less, % | 39.2 | 12.1 | 11.1 | 9.2 - 67.5 |
| the hand came from more than two buttons away, % | 33.5 | 43.5 | 43.3 | 19.5 - 57.6 |
| both: an 8th or less and more than two buttons away, % | 8.8 | 3.0 | 3.2 | 0.0 - 24.1 |
| an 8th or less and more than three buttons away, % | 1.7 | 0.0 | 0.6 | 0.0 - 5.5 |
| touch on the other hand's half of the screen, % | 12.8 | 9.1 | 12.8 | 5.1 - 23.9 |
| an 8th or less and on the other hand's half, % | 6.3 | 0.4 | 0.9 | 0.0 - 14.1 |
| no hand free for it, % | 11.4 | 0.0 | 0.0 | 0.0 - 31.5 |
| distance the hand travels to a touch note, median (screen radii) | 0.61 | 0.61 | 0.61 |  |

Touch notes that arrive both fast and from far are rarer than in official
charts (3.2% of touch notes against 8.8%), as they were in round 5. This part
of the complaint was dealt with in rounds 3 to 5 and has stayed dealt with.

### Long slides went missing in the stitching

A slide that travels for a beat or more is the slow, sweeping kind: with the
usual one-beat wait before it moves it keeps a hand occupied for two beats or
longer. Share of all slides:

| | slides travelling a beat or more |
|---|---|
| phrase library (DX, 13 to 14) | 26.8% |
| an official chart, median (80% of charts) | 26% (12 to 43%), the same at every level |
| official charts without fast runs | 30% |
| official charts of the 14 test songs | 22.6% |
| generated, rounds 5 and 6 before this fix | 12.4%, 13.8% |
| PEREK before this fix | 5% |

The library has them; the search dropped them. A phrase is half a measure, so
a long slide nearly always runs past the end of its phrase. When the source
chart simply continues that costs nothing, but where the search switches to
another chart every note of the next phrase that falls while the slide is
still travelling is penalised, and phrases are short (1.4 to 2.4 half-measures
on average), so most long slides met a switch and lost. For a song without
fast runs, where official charts lean on long slides most, almost none
survived.

The generator now prefers phrases that contain a long slide, and sets the
strength of that preference song by song in the same loop that balances
holds, slides and touches: raised while the share is under 20%, lowered when
it is over 34% (the middle of official charts) or when more notes are played
during slides than 70% of official charts of the level have (3.3 to 3.6% of
onsets; 5.0% for songs without fast runs). The penalty at a switch stays, so
what follows a borrowed long slide is a pause, not a foreign phrase played
over it.

| per chart | slides travelling a beat or more | onsets that start while a slide travels |
|---|---|---|
| official DX, 13 to 14+ (881 charts) | median 26% (80% of charts 12 to 43%) | median 2.2% (0.4 to 5.7%) |
| generated, round 5 | median 13% (3 to 27%) | median 1.0%, highest 5.5% |
| generated, round 6 | median 24% (9 to 47%) | median 2.2%, highest 4.9% |

The share still varies a good deal from song to song: two of the fourteen are
outside the official range (9% and 47%).


Notes that start while a slide is travelling came with the long slides. On
the first regeneration the median stayed where official charts are (2.4% of
onsets against 2.2%), but the version of a chart the generator finally keeps
is the one nearest the level, and for two test songs that was one where the
share had come out at 8 and 10%. So the cap is now enforced on the chart that
is kept:
plain taps and touch notes that start during a slide go, the ones the music
supports least first, until the chart is back under what 70% of official
charts stay under (3.3 to 3.6% of onsets by level; 5.0% for songs without fast
runs). The pause that leaves around a slide is the one official charts have
there.

### A last look at what the hands are asked to do

The stage that eases over-fast hand movement runs in the middle of the polish
and leaves slide traces alone (a trace has no button to move). Seven stages
run after it and move, mirror or remove notes. So a few moves that no hand can
make in time were getting through: in the 23 charts generated before this fix
there were 5 slides the tracing hand could not reach (of 3,103 traces; official
DX charts have 0.5% such traces by the same simulator) and one touch note
landing 0.03 s after the same hand finished a slide. The PEREK chart that
graded best on everything else had two of the five: a star with two slides
whose second hand was still on a tap a twentieth of a second before, and three
stars in a row with a tap squeezed between their traces.

`polish.slide_room` is now the last thing that happens to a chart. For a slide
its tracing hand cannot reach (faster than a hand moves anywhere in official
charts), or any other move above the level's hardest typical move, it tries,
in this order: dropping the note itself if it is a plain tap or touch;
dropping one plain tap or touch in the 0.6 s before it, the one the music
supports least first; keeping one slide of a star that has two; turning the
slide into a tap. The first that brings the hardest move within a second back
under the limit wins. On those 23 charts it made 6 changes, each of them one
note.

### Two players on a second chart

The second chart seen with two players is 噛み係 (level 13): a new blind read
of a player filmed from over the left shoulder (`h_IOpION8Wk`), against the
head-camera read of round 4.

| | moments both readers could see | same hand |
|---|---|---|
| ラグトレイン, two players | 59 | 55 (93%) |
| 噛み係, two players | 54 | 54 (100%) |
| together | 113 | 109 (96%) |

Where the two players agree the simulator has the same hand on 101 of 109
moments (93%); over all six reads (six players, four charts) on 317 of 342
(92.7%): every hold (101 of 101), 47 of 48 opening notes, 114 of 129 slide
moments, 55 of 64 touch moments.

Scoring got stricter on the way. A star with two different slides traced by
different hands is now only scored where the question named the slide, since
elsewhere the reader could not know which was meant (one reader said as
much). And a slide written twice on one star, which charters do to draw it
in the "each" colour, is one gesture: the simulator used to see two slides
needing two hands (44 such stars in 23 of 1,372 charts).

The eight moments on 噛み係 where both players agree and the simulator does
not are of four kinds:

- **A centre touch arriving while a star waits** (2). The hand that tapped the
  star stays on it and the other hand wipes the centre. The simulator gave the
  touch to the star's hand by a hair (cost gaps 0.03 and 0.07).
- **The star's hand traces its own slide** (1) although the star sits on the
  other hand's side.
- **Three slow circles chasing each other** (2). The simulator ties a hand to
  a slide for 85% of its length and ends up needing a third hand; the players
  sweep ahead of the stars and have a hand free.
- **A chain of slides swept by one hand** (2): right hand 8 to 3, on to 4, on
  to 7 in one movement, the left hand tapping the stars.

Three rules were tried against all six reads. Making the star's hand keep its
slide (a penalty on the other hand taking over) fixes 3 moments and breaks 5:
players do hand a star over when a hold or a nearer note calls. Dropping the
side preference for a hand still on its star: 4 worse. A small flat reluctance
to leave a waiting star (at most 0.15, the size of a close call): 4 moments
from wrong to right (three of the nine touch misses among them), none the
other way, the same for any value from 0.1 to 0.2. That one is in the
simulator as `SIM_STAR_LIN` and is **off**: it changes about 1% of all hand
choices in official charts (2% in generated ones), every reference range in
this document was built without it, and four moments on two charts are not
enough to rebuild them all for. It is the first thing to switch on when the
references are next rebuilt.

### A hold in the middle of the screen, seen played

From round 5 the simulator looked ahead in one place only. A touch hold on the
centre line belongs to neither side and pins a hand for its whole length, so
when either hand could take it the simulator gave it to the hand the next
notes did not need. That was a reasoned rule; no video read contained such a
hold.

Now one does: 魔ジョ狩リ (13+, `TpZ8obRhYmo`), read blind with a question list
built for the purpose (`VB_SET=v4`: the note before each centre hold, the
hold, the notes during it). Seven centre holds, 76 scored moments.

| | the centre hold itself | notes around it | all 76 moments |
|---|---|---|---|
| by gut (no look-ahead) | 7 of 7 | 18 of 22 | 70 |
| looking ahead (the round-5 rule) | 6 of 7 | 19 of 22 | 70 |

The player took the seven holds right, right, left, right, left, right, left:
each time with the hand that had not played the note just before, which is
what "easiest right now" gives. The one hold where the two rules differ
decides between them. A touch at the lower right (E4), the centre hold 0.08 s later,
then a slide star on button 8 at the upper left. Looking ahead gives the hold
to the right hand and leaves the left free for the star. The player did the
opposite: left hand on the hold, right arm over the left forearm to the star.
The reader saw no hand swapped on a hold, and in six of the seven the holding
hand ended up on the opposite side from the notes that came during it.

A second chart and a second player say the same. TECHNOPOLIS 2085 (13+,
`gxlQFVBI4S4`) has its touch holds at the bottom of the centre line (E5), each
about eleven beats long, with ring notes on both sides while they are held.
Ten of them were scored, 100 moments in all.

| the centre hold itself | 魔ジョ狩リ | TECHNOPOLIS 2085 | all moments of both reads |
|---|---|---|---|
| by gut (no look-ahead) | 7 of 7 | 10 of 10 | 157 of 176 |
| looking ahead (the round-5 rule) | 6 of 7 | 9 of 10 | 154 of 176 |
| looking ahead further | 6 of 7 | 8 of 10 | 150 of 176 |

This player, too, takes each hold with the hand that is free and nearest at
that moment (here the one that has just played at the bottom of the screen or
ended a slide there, while the other is on a touch note at the side), never
swaps hands on it and never lets it go early. The free hand then plays every
ring note on both sides, always passing over the holding forearm; the chart is
built on that crossing.

All thirteen moments the simulator has wrong on this chart are one habit it
cannot have: a touch note right beside the held one (B4 or B5 next to E5) is
taken by the holding hand itself, with a spare finger. The simulator gives a
hand one thing to do at a time. That is also how AstroDX is played with one
finger of each hand, so for the player these charts are made for, the
simulator's answer (the free hand comes over) is the one that applies. The
other 87 moments of the read it has right.

So the look-ahead is switched off (`SIM_HOLD_LOOK=0.8` brings it back), and
the simulator is by gut everywhere. For official charts that changes next to
nothing: 47 of 66,414 hand choices in 80 charts (0.07%; 5 charts affected),
and the hold-crossing reference is the same to three decimals. For generated
charts it changed 0.7% of hand choices, and what it had been hiding is the
first complaint in its plainest form.

| notes the free hand plays during a hold in the middle: share on the far side of the holding hand | by gut | with the round-5 look-ahead |
|---|---|---|
| well-liked DX, 13 to 14 (150 charts) | 25.5% | 17.0% |
| all DX, 13 to 14 (150 charts) | 34.5% | 21.8% |
| generated, round 4 | 58.5% | 13.2% |
| generated, round 5 | 45.7% | 27.1% |
| generated, this round before the fix | 68.8% | 7.8% |

The polish stage that keeps the free hand on its own side of a hold used the
same simulator. With look-ahead it saw a hold taken by whichever hand made the
following notes easy, found nothing to fix, and left charts in which a real
player, taking the hold with the hand that is free, has to send the other one
across it for half or two thirds of the notes that follow. Official charts do
ask for that crossing, a quarter of the time; during ring holds, 9%.

Generated charts also had too many of these holds. A centre hold fits after
anything, so the stitching reached for them:

| | touch holds on the centre line per 1000 notes |
|---|---|
| official DX, 13 to 14+ (881 charts) | 1.6 on average; none in 44% of charts, under 2.7 in 80%, under 4.2 in 90% |
| generated, rounds 4 and 5 | 3.2, 3.0 |
| generated, this round before the fix | 4.9 |

Three changes. The crossing fix now sees the hold where a player takes it.
Phrases containing a centre hold are marked down when a chart is laid out,
more strongly while the chart has more than 2.7 per 1000 notes. And what is
still over that limit at the end becomes plain touch notes
(`polish.centre_cap`), the holds the free hand has to cross most first.

| fourteen test songs | round 5 | round 6 | official |
|---|---|---|---|
| touch holds on the centre line per 1000 notes | 3.0 | 0.7 (highest chart 2.3) | 1.6 |
| notes the free hand plays during them, on the far side of the holding hand | 32 of 70 | 0 of 13 | 25% |
| the same during ring holds | 8.0% | 4.1% | 9.2% |

With the eight reads together the simulator has the same hand as the player
on 474 of 518 moments (91.5%; 474 of 505, 93.9%, without the thirteen
spare-finger touches): every hold (116 of 116), 63 of 64 opening notes, 143 of
160 slide moments, 78 of 91 touch moments, 74 of 87 in the centre-hold
questions. How sure it is still tells how often it is right: 96% when the two
hands' costs are 0.4 to 1.0 apart, 89% from 0.15 to 0.4, and little better
than a coin under 0.15 (16 of 29).

### Result

The fourteen held-out songs, regenerated (`data/gen_r29`), against round 5
(`data/gen_r25`). Everything is measured with the simulator as it now stands,
so the round-5 column is not what round 5 reported for itself.

| | round 5 | round 6 | official |
|---|---|---|---|
| **hold, then other notes** | | | |
| free hand plays beyond the holding hand, share of its notes | 13.9% | 3.9% | 8.2% |
| the same during holds of 0.75 s or more | 20.2% | 3.4% | 7.1% |
| touch holds on the centre line per 1000 notes | 3.0 | 0.7 | 1.6 |
| while one hand holds, the other's move is quick and far | 0.0% | 0.0% | 1.8% |
| **touch notes** | | | |
| into a touch note within an 8th | 14.9% | 13.7% | 25.3% |
| the same, and from far away | 6.2% | 4.9% | 6.9% |
| an 8th or less and more than two buttons away | 3.0% | 3.2% | 8.8% |
| **left and right** | | | |
| charts with a section reading left-handed by over 5 bits | 7% | 0% | 12% |
| whole chart reads right-handed (independent grader) | 100% | 100% | 79% |
| first ten seconds read right-handed (independent grader) | 13 of 14 | 11 of 14 | 64% |
| openings the right hand plays under 40% of | 2 of 14 | 0 of 14 | 6% |
| all notes on the right half | 51.9% | 52.4% | 50.3% |
| **slides** | | | |
| slides travelling a beat or more | 10.1% | 19.2% | 22.2% |
| onsets that start while a slide travels (median chart) | 1.0% | 2.2% | 2.2% |
| slide left the hand far or crossed: needed again within an 8th | 0.0% | 0.0% | 2.7% |
| the same: the hand rests a beat or more | 44.4% | 45.3% | 39.8% |
| slides the tracing hand cannot reach in time | (5 of 3,103 before the last look) | 0 of 2,921 | 0.5% |
| **overall** | | | |
| level estimate minus the official chart's level | -0.23 | -0.17 | |
| close calls that trap the other hand, per 1000 moments | 1.8 | 2.2 | 3.8 |
| notes hidden under an arm, per 1000 | 2.2 | 1.9 | 4.4 |
| told apart from the official chart of the same song (0.5 = cannot) | 0.68 | 0.65 | |
| serious rule problems | 0 | 0 | |

(The count of unreachable slides covers the fourteen test songs and the nine
PEREK seeds together, before and after `polish.slide_room`.)

PEREK. Nine seeds were generated with the final settings and graded on every
check above. All nine read right-handed as a whole chart, none has a slide its
hand cannot reach, none has more than one centre hold. Their estimates run
from 12.6 to 13.0. Two were set aside for openings that read left-handed in
the first 10 or 20 seconds, one for starting on the left, two for openings
with over 60% of notes on the right, one for unusual positions in the opening.
Of the three left, seed 3 has the calmest holds and touch notes and the most
natural opening, and is the chart in `out/PEREK.adx`.

| PEREK | round 5 | first pass of this round | final |
|---|---|---|---|
| notes | 1,196 | 1,111 | 1,028 |
| level estimate | 12.6 | 12.9 | 12.9 |
| slides / holds / touch notes, share of notes | 9.7 / 6.1 / 12.5% | 15.6 / 7.7 / 9.3% | 13.2 / 8.3 / 8.7% |
| free hand beyond the holding hand | 6.2% | 20.7% | 2.8% |
| the same during long holds | 0.0% | 33.3% | 4.3% (1 of 23) |
| centre holds; free-hand notes on their far side | 0 | 5; 6 of 10 | 1; none |
| into / out of a touch note within an 8th | 27.8 / 16.2% | 12.0 / 9.1% | 2.9 / 0.0% |
| touch within an 8th from more than two buttons away | 4.3% | 5.2% | 1.2% |
| slides travelling a beat or more | 4% | 7% | 12% |
| slide left the hand far or crossed: rests a beat or more | 36.4% | 25.7% | 46.9% |
| the same: needed again within an 8th | 0% | 0% | 0% |
| opening: notes on the right / played by the right hand | 57 / 52% | 55 / 57% | 58 / 57% |
| opening reads right-handed, percentile among official charts | 96 | 67 | 96 |
| first 20 seconds, the same | 81 | 35 | 93 |
| whole chart, the same | 28 | 6 (reads better mirrored) | 46 |
| notes hidden under an arm, per 1000 | 0.0 | 5.4 | 1.0 |
| hardest move for a hand (limit 1.0 for a slide) | 0.93 | 0.91 | 0.91 |
| checker rows outside the official range, of 38 | 5 | 6 | 5 |
| serious rule problems | 0 | 0 | 0 |

The middle column is the chart delivered when this round was interrupted. It
had the new mix of slides and holds and, with it, the problems this round then
found: five centre holds with the free hand sent across them, a third of the
notes during long holds on the wrong side of the holding hand, and a chart
that as a whole read better mirrored.

The five checker rows the final chart is outside of are all on the easy side:
its busiest second has 6 notes (official charts: 9 to 25), a hand reaches the
far side's middle buttons in 1.0% of moves (1.0 to 5.5%), there is more room
before its hardest moves than in official charts, none of its close calls
makes the next moves hard (0.7 to 9.6%), and 11.8% of its slides travel a beat
or more (11.9 to 43.3%). Official charts are themselves outside on a median of
5 rows.

The export was checked as before: the chart in the package is the graded one
note for note (1,028 notes), the package holds the player's cover picture
unchanged, the audio is the original file byte for byte, and a second export
produced identical contents.

### Honest limits of round 6

- **Nobody has played these charts.** Every number above comes from a
  simulator and from blind reads of other people's videos. The simulator has
  the player's hand on 474 of 518 filmed moments. Of the 44 it misses, 13 are
  the spare-finger touches beside a centre hold; the other 31 are slides (16)
  and touch notes (10) for the most part, the two things the complaints were
  about.
- **PEREK is a level 13 chart, not a 13+.** It reads 12.9, and across nine
  seeds 12.6 to 13.0. That is what charters make of such a song (101 of 121
  official charts without fast runs are level 13), and the app says so, but it
  is not what was asked for.
- **Centre holds rest on two videos**: two charts, two players, seventeen
  holds. The by-gut choice fits all seventeen; that looking
  ahead is wrong rests on the two holds where the rules differ.
- **Generated charts are now tamer than official ones around holds**: the
  free hand crosses the holding hand on 3.4% of notes during long holds
  (official 7.1%), there are 0.7 centre holds per 1000 notes (official 1.6),
  and where the free hand's notes sit relative to a held button differs from
  official charts more than in round 5 (16% of notes against 12%). It errs on
  the comfortable side, as before; a player who likes crossing patterns gets
  fewer.
- **Openings got slightly worse on the test songs by the independent
  grader**: 11 of 14 read right-handed in the first ten seconds (round 5: 13).
  One is at the 5th percentile: a slide star on the left with the right hand
  sweeping six touch notes across from the left side. The right hand plays 74%
  of it, so it is not left-led, and mirroring it would make it so; the
  grader and the generator's own model disagree about it. A long slide in an
  opening leaves everything else to one hand, and nothing checks for an
  opening one hand plays too much of.
- **The share of long slides varies from song to song** (9 to 47%; two of
  fourteen outside the official 12 to 43%), and PEREK's is at the low end
  (12%).
- **Two hand habits the simulator cannot model**: a chain of slides swept by
  one hand while the other taps the stars, and slow overlapping circles, where
  it ends up needing a third hand. Both players did both on 噛み係.
- **`SIM_STAR_LIN` is off.** It fits the videos better by four moments, and
  every reference range was built without it.
- **Reference ranges were built before the look-ahead was switched off.** The
  switch changes 0.07% of hand choices in official charts and the one
  reference rebuilt since is identical to three decimals; the others were not
  rebuilt.
- **Two fixes change what a charter wrote**: holds let go early (never below
  40% of their length) and centre holds turned into touch notes.
- **Two players agree with each other on 96% of 113 moments on two charts.**
  That is still two charts, both level 13.

## Round 7: what a song without fast runs can be, openings looked at when finished, and where the hand is a coin flip

Round 6 ended with a list of things it was not sure of. This round takes
them one at a time: the level PEREK reads at, openings that one hand plays
too much of, the slides and touch notes the hand simulator gets wrong, and
holds in the middle of the screen, which rested on one video.

### Why PEREK is a 13 and not a 13+

Round 6 found that charters give songs without fast runs level 13 far more
often than 13+ (101 against 20). "Without fast runs" there meant that the
fastest fifth of the gaps between notes is 8th notes or slower. That leaves a
lot of room: such charts still have short bursts.

| official DX charts, 13 to 15 (883) | 13 | 13+ | 14 | 14+ |
|---|---|---|---|---|
| all | 349 | 308 | 163 | 61 |
| fastest fifth of gaps is 0.17 s or slower | 101 | 20 | 1 | 0 |
| under 5% of gaps faster than 0.17 s | 12 | 3 | 0 | 0 |
| under 2% of gaps faster than 0.17 s | 4 | 2 | 0 | 0 |

In the 121 "slow" charts a median of 12.5% of the gaps (level 13) and 14.2%
(13+) are still faster than 0.17 s: their fastest twentieth is 16th notes
(0.097 s and 0.089 s). PEREK's audio has no 16th-note material and its chart
has 1.1% of gaps under 0.17 s. Charts like that are six of 883. The two that
are 13+ get there with slides, not notes: どんぐりGAME (2.9 notes a second,
43% slides, 7.4% of its notes start while a slide is travelling) and
ルミネイション (2.2 notes a second, 24% slides, 8.8%).

What would lift PEREK's reading, by the level estimator, taking the chart's
own features and replacing some of them with what official slow 13+ charts
have:

| PEREK's features, with ... | reads |
|---|---|
| as generated (seed 3) | 12.86 |
| share of slides, holds, touches, pairs and notes during slides of the median slow 13+ chart | 12.97 |
| the same at the 75th percentile of slow 13+ charts | 13.14 |
| every feature of the median slow 13 chart | 13.17 |
| every feature of the median slow 13+ chart | 13.49 |

The single features that move it most are the busiest six seconds (+0.23)
and the densest moments (+0.17), which are the 16th-note bursts, and notes
played while a slide travels (+0.12 to +0.19). So a 13+ on this song needs
either bursts the music does not have, which is what "the timing is off"
meant in the first place, or 7 to 9% of its notes played during slides,
which is three to six times what the chart has now and is the thing the
complaints about slides were about. Neither is charting the song as it is.

The estimator itself reads these charts low: out of sample, official slow
13s read 12.95 (median; their constants average 13.22) and slow 13+ charts
13.25 (constants 13.76). PEREK at 12.6 to 13.0 over nine seeds is a typical
slow 13.

The file used to say 13+ regardless. It now carries the level the chart
reads nearest to, at or under the one asked for, when the song could not
carry it (`generate.shown_level`; the estimate is raised by 0.3 for songs
without fast runs, which is how much the estimator under-reads official
ones). PEREK is labelled 13, the app says so, and the checker compares it
with level-13 charts: against those the exported chart is outside the
official range on 2 of 38 rows, where against 13+ charts it was
outside on 5.

### Openings, looked at when the chart is finished

Round 6 reported that 11 of the 14 test songs opened the right way round by
the grader, against 13 the round before, and called it a step back. It
needed its baseline: well-liked official charts pass the same test 64% of the
time, which would be 9 of 14. What was wrong was narrower, and it was two
things.

**Either hand can be left out.** The check on who plays the opening only
looked for the left hand playing most of it. Official charts are symmetric
here:

| the first ten seconds of 283 well-liked DX charts | |
|---|---|
| right hand plays (median; 80% of charts) | 50%; 43 to 58% |
| right hand plays under 40% | 6.0% of charts |
| right hand plays over 60% | 6.0% |
| over 70% | 2.5% |
| the first note goes to the right hand | 83% |

One test song opened with the left hand on a long slide while the right
hand swept six touch notes round the screen: 74% to the right hand, and its
mirror image would have been 74% to the left. Mirroring cannot mend an
opening like that. `polish.open_even` does: when one hand plays under 40% or
over 62% of the opening, the slide or hold that keeps the idle hand away
while three or more notes go to the other becomes a plain tap (a touch hold a
plain touch), if that brings the hands nearer to even, adds no rule problem
and no move that is both harder and more than brisk. The sweep is then split
between the hands.

**The opening was judged before it was finished.** The generator decides
which way round the opening goes while it lays the phrases out, over ten
seconds, and the polish stages move notes afterwards. Its own handedness
model, asked again about the finished chart, already said what the
independent grader said:

| finished chart | generator's model, 5 s / 10 s (bits; under 0 = better mirrored) | grader's percentile, 5 s / 10 s | first note |
|---|---|---|---|
| test song 1049 | -0.87 / -0.75 | 1 / 5 | left hand |
| test song 394 | -2.07 / -0.23 | 24 / 40 | left hand |
| PEREK seed 7 | -0.61 / -1.04 | 10 / 7 | right hand |
| PEREK seed 5 | +0.09 / +0.26 | 66 / 82 | left hand |
| the other 19 charts | +0.17 or more | 33 to 98 (10 s) | right hand |

So the finished opening is now graded: the lower of the five- and ten-second
readings, less half a bit if the first note goes to the left hand
(`polish.opening_bits`). Two things act on it.

- `polish.open_way`, late in the polish: if that figure is under zero,
  everything up to the first rest five seconds or more into the chart is
  mirrored as a block, provided the opening then reads better by 0.2 bits,
  leaves neither hand out (the lopsided-opening repair is tried on the mirror
  image too), breaks no more rules, hides no more notes and asks no more of
  the hands, at the join included.
- In `generate._stitch`, after the layout: if a hand is still left out or the
  figure is still under zero, the chart is laid out again with the opening
  mirrored and the better of the two is kept. On its own this was not enough:
  for PEREK seed 7 the second layout came out of the polish reading worse
  than the first (-2.40 against -1.04 bits), because the stages after the
  layout do not treat a phrase and its mirror image alike.

On the fourteen test songs all openings now read the right way round (11 in round 6), none has either hand under 40%, and the share on the right runs from 50 to 57% (47 to 63% before). PEREK's nine seeds start with the right hand in eight.

### Slides: where the hand is a coin flip, and where it is not

"Right on 89% of slide moments" hides two very different cases. On most
slides the simulator traces with the hand that tapped the star. On the rest
it taps with one hand and traces with the other, because the other is nearer
or freer when the star starts to move. Against the nine blind reads, with the
star rule on:

| the tracing hand, 103 slides asked about | slides | simulator right |
|---|---|---|
| simulator keeps the star's hand | 82 | 79 (96%) |
| simulator changes hands | 21 | 13 (62%) |

(Before the star rule it changed hands on 26 of the 103 and was right on 13
of those: the rule removed five wrong changes of hand.) Where it still
changes hands, the players changed on 13 and kept the star's hand on 8.
Whether keeping the star's hand would have been easy does not tell which: of
the 11 slides where it would have been, the players kept it on 5; of the 10
where the simulator finds it hard or impossible, they still kept it on 3. It
is not each player's whim either: on the six such slides that both players
of a chart were asked about, the two did the same thing every time (and the
simulator had three of the six).
Something about the pattern decides it that the simulator does not see (one
hand sweeping through a chain of slides is one case), and nine videos are not
enough to learn it from.

So the traces it has wrong are not spread thinly over all slides. Eight of
the eleven are on this one recognisable kind of slide, where the simulator
cannot say which hand a player will use. `tools/slide_hands.py` counts them:

| | well-liked DX | round 6 | round 7 | PEREK |
|---|---|---|---|---|
| slides the simulator taps with one hand and traces with the other, % | 15.2 | 14.6 | 13.0 | 13.2 |
| per 1000 notes | 19.9 | 19.0 | 18.6 | 17.5 |

Generated charts have about as many of them as official charts. That is the
honest statement about slides: on four slides in five the tracing hand is
known (96%); on the fifth it is not, in official charts and in these alike.

### Touch notes beside a held one: a spare finger

All 13 moments the simulator had wrong on TECHNOPOLIS 2085 were one thing: a
touch note right beside a touch hold (B4 or B5, 0.26 of the screen's radius
from E5) taken by the hand that is holding. `SIM_SPARE=0.4` lets a hand
parked on a hold take a touch note within that reach. With it the nine
reads come to 533 of 568 moments (93.8%; 104 of 108 on that chart; the other
reads are unchanged). It is off by default: AstroDX is played with one finger
of each hand, so charts are made and checked without it, the limit on centre
holds keeps the pattern rare, and no generated chart asks for three things
to be held at once (the simulator would flag it; none is flagged).

Of the eight touch-note moments that leaves, four are on the centre line,
which either hand reaches equally: a touch on C that both players of one
chart took with the same hand, not the simulator's (cost gap 0.22), and E5
twice. Those are the close calls that round 5 already plays both ways.

### Long slides, song by song

Round 6 brought the share of slides that travel a beat or more from 13% to
the official 24 to 26% on average. Song by song it still ran from 9% to 47%,
and the chart exported for PEREK had 12%: fewer than nine official charts in
ten. The search is steered towards phrases with long slides; nothing made
sure of the chart that is finally kept.

`polish.slide_stretch` does, from below. When under 20% of a finished
chart's slides are long (the 30th percentile of official charts), short
slides are given a full beat of travel where that costs nothing: nothing at
all starts in the time added, the tracing hand still has a full beat of rest
afterwards, no rule is broken and no move gets harder. A slide that takes
longer over the same path is easier to trace, not harder.

| | long slides before | after | slides lengthened | level estimate | hardest move | notes during slides |
|---|---|---|---|---|---|---|
| test song 1161 | 9.0% | 19.0% | 10 | 13.56, unchanged | 0.99, unchanged | 1.4%, unchanged |
| test song 522 | 10.2% | 20.4% | 11 | 13.17 | 0.79 | 1.0% |
| test song 206 | 11.7% | 20.2% | 8 | 13.31 | 0.95 | 0.6% |
| PEREK seed 3 | 11.8% | 20.6% | 12 | 12.86 | 0.91 | 1.4% |
| PEREK seed 4 | 16.9% | 20.3% | 6 | 12.75 | 0.93 | 0.8% |

Over the fourteen test songs the share now runs from 19% to 47%, median 24%
(official: median 26%, 80% of charts between 12 and 43%). The one chart
above the official range is left as it is: shortening a slide makes it
harder.

### A third chart with holds in the middle, and the star rule switched on

Round 6 took the one look-ahead rule out of the hand simulator on the
strength of two videos. A third chart was read blind the same way:
クロノイデア MASTER (level 14), a fixed camera high behind the player's right
shoulder, 15 questions, 42 moments that can be scored. The reader, who never
sees the simulator's answer, reported:

- Touch holds on or beside the centre line (E5 twice, E1, E8, E4 twice, A5):
  each taken by a hand that was free, kept to the end, never swapped. One on
  E1 was kept for five seconds while the other hand played below it.
- Three times the left **thumb** took a touch hold right beside the one that
  hand's fingers were already keeping (B7 beside E8, E5 beside E6, C beside
  E1), twice while the right hand was idle. That is the spare finger again,
  now on holds: three touch holds at once, which two fingers cannot do.
- A ring hold on 4 taken by the **left** hand reaching under the right arm,
  because the right hand had tapped a star on 2 and was tracing it.
- The hand that taps a star traced it on 11 of 12 slides.

| simulator | クロノイデア (42) | centre-hold questions, three charts (94) | all nine reads (560) |
|---|---|---|---|
| by gut, as round 6 left it | 34 | 80 | 508 |
| the same with the look-ahead for centre holds (0.8) | 32 | 75 | 503 |
| by gut with the star rule (0.15) | 38 | 80 | 516 |
| star rule and look-ahead | 36 | 75 | 511 |

**Centre holds.** On the third chart the look-ahead is wrong again where it
differs (E1 and E5 at 118 to 119 s): three charts, three players, 75 against
80 of 94. Hands are chosen by gut for these holds too.

**The star rule.** A hand that has tapped a star, and could not be back on it
by the time the slide starts, is a little less willing to take another note
first. Round 5 found it on six reads (4 moments of 342 from wrong to right,
none the other way) and left it off, as too little to rebuild every reference
range for. クロノイデア had not been looked at when the value 0.15 was set, so
it is a fair test, and it is 38 against 34. What it gets right there is
exactly what the reader described: the left hand reaching under for the hold
on 4 while the right hand keeps its slide, a pair of slides played with
crossed hands, and a star on 7 traced across the top by the hand that tapped
it. Over all nine reads:

| strength of the rule | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 | 0.50 |
|---|---|---|---|---|---|---|---|
| moments right, of 560 | 508 | 512 | 513 | 516 | 516 | 517 | 516 |

Any strength beats none, and at 0.15 no video is worse than without it (four
videos of three charts are better). A cost on the other hand taking over a
trace, the alternative, still loses (512, 512 and 509 for 0.3, 0.6 and 1.0).
So the rule is **on** from this round (`SIM_STAR_LIN=0` switches it off), at
the value chosen before the test. Every reference range that comes from the
simulator was rebuilt with it (the old ones are kept in
`data/refs_starlin0/`): of the checker's 46 ranges at level 13, four moved by
more than 2% (crossed hands, typical, 6.4% to 6.8%; reaches to the far side's
middle buttons 2.3% to 2.1%), and in official charts the slides traced by the
hand that did not tap the star fell from 18.3% to 15.2%. All test songs
and PEREK were generated again with it.

The four moments still wrong on クロノイデア are the two thumb holds, a touch
hold on A5 that the reader could not see clearly, and a touch note on E5,
on the centre line.

With the nine reads together the simulator has the player's hand on 516 of
560 moments (92.1%): every hold (120 of 120), 71 of 72 opening notes, 155 of
173 slide moments, 90 of 101 touch moments. Sixteen of the 44 misses are
spare-finger notes (13 on TECHNOPOLIS 2085, 3 here), which a
one-finger-per-hand player would have to play differently anyway; without
them it is 516 of 544 (94.9%). Two players on the same chart use the same
hand on 109 of 113 moments (96%), and where they agree the simulator is
right on 102 (94%). How sure it is still tells how often it is right:

| cost gap between the two hands | under 0.05 | 0.05 to 0.15 | 0.15 to 0.4 | 0.4 to 1.0 | over 1.0 |
|---|---|---|---|---|---|
| simulator right | 6 of 12 | 14 of 18 | 44 of 50 (88%) | 167 of 173 (97%) | 285 of 307 (93%) |

### Result

| | well-liked DX | round 6 | round 7 |
|---|---|---|---|
| openings that read the right way round (10 s; official charts: 64%) | | 11 of 14 | 14 of 14 |
| opening: notes on the right (range over the songs) | 51% (80%: 44 to 60) | 53% (47 to 63) | 53% (50 to 57) |
| opening: right hand plays (range) | 50% (43 to 58) | 51% (43 to 74) | 49% (41 to 57) |
| opening: first note on the right | 71% | 12 of 14 | 13 of 14 |
| slides that travel a beat or more (range) | 26% (12 to 43) | 24% (9 to 47) | 22% (17 to 35) |
| notes that start while a slide travels | 2.2% | 2.2% | 2.1% |
| touch holds on the centre line, per 1000 notes | 1.6 | 0.7 | 0.4 |
| during a hold: notes beyond the holding hand | 8.3% | 3.6% | 4.9% |
| where the free hand plays during a hold: notes that would have to move to match official charts | | 16% | 6% |
| close calls that lead the other hand into an impossible move | 1.7% | 0.9% | 1.1% |
| notes under an arm, per 1000 | 4.3 | 1.9 | 2.5 |
| notes no free hand can reach, per 1000 | 0 | 0 | 0 |
| told apart from the official chart of the same song (0.5 = cannot) | | 0.68 | 0.68 |
| level estimate against the official chart | | -0.17 | -0.13 |

PEREK, nine seeds: 12.70 to 13.13, eight of them labelled 13. Seeds 6 and 8
are inside every official range at their level (38 rows), seeds 1 and 2 outside
one, seed 3, the one exported, outside two. The exported chart was seed 3
of an earlier pass of this round, made before the star rule was switched on.

### Limits

- The openings are judged by a model trained on official charts; "the right
  way round" means it reads more like an official opening than its mirror
  image does, which is true of 64% of official openings too.
- The level estimator reads slow charts low by 0.3 to 0.5. The label uses a
  correction measured on official slow charts; on a single chart it is a
  guess to within about a third of a level.
- On the fifth of slides that the simulator taps with one hand and traces
  with the other, it is right 62% of the time. The same goes for official
  charts; it says nothing about which is better to play.
- The star rule was tested on one video it had not been tuned on. Nine blind
  reads is still a small sample, and every one is of an official chart.

## Round 8: a chart that was played, and patterns as wholes

### What came back

After round 7 the person this is for played the PEREK chart (level 13, seed
3) in AstroDX, and sent a screen recording of 44 seconds of it. In their
words, shortened:

- the first thirty seconds after the first drop make the player "tilt their
  body to follow the tempo", and the hands have to switch to the other side
  very fast. Their idea of what to learn: a fast switch is fine when the last
  few seconds were quiet; when they were already fast and twisting, there
  should not be more of it;
- "the 2 1 2 1 tapping feels awkward and a bit too fast": chord, single,
  chord, single at 8th-note speed. Use less of it. In the intro it "jumps at
  weird directions" and is "repetitive, awkward, and boring". The one at the
  start of the recording, which mixes in holds and easy slides, is very good;
- "the fast umiyuri pattern" in the middle is too fast to follow: use a
  slower one or none;
- the rest of the recorded part, and above all the taps going round the
  circle while a slide travels, is what they like most in any song.

The recording has no hands in it, but AstroDX shows the accuracy a player can
still reach. Matched to the song's audio (cross-correlation, the next best
place scores half as high), it covers seconds 83 to 127 of the chart. The
read-out stands at 100% until second 104 and loses 8 points between 104 and
109, which is the umiyuri chain, and nothing after it. The part they liked
lost nothing.

Every check the chart had passed looks at single moves: how far, how fast, a
hand out of place. None of the four complaints is about a single move.

### Four patterns, measured

`autochart/feel.py` finds them, `tools/feel.py` compares charts. Official
DX charts, all of them at each level (not only the well-liked ones; those
read the same):

| | official 13 (349) | official 13+ (308) | official 14, 14+ (224) | the chart played |
|---|---|---|---|---|
| onsets inside 2-1-2-1 runs (six or more, gaps of 0.26 s or less), median and 10 to 90% of charts | 1.5% (0 to 9.0) | 2.2% (0 to 8.6) | 1.6% (0 to 6.5) | **35.5%** |
| the longest such run, onsets | 7 (0 to 14) | 7 (0 to 15) | 7 (0 to 16) | **32** |
| onsets in runs of one button, four or more at stream speed | 0% (0 to 4.5) | 0.6% (0 to 4.7) | 1.1% (0 to 5.8) | **10.0%** |
| inside 2-1-2-1 runs: presses by a hand on the other hand's half, per onset | 0.24 (0.06 to 0.44) | 0.24 (0.05 to 0.40) | 0.23 (0.06 to 0.41) | 0.31 |
| five-second windows with more other-half presses or same-side chords than nine official windows in ten of that many notes | 9.5% (1.7 to 24.8) | 12.9% (2.8 to 24.3) | 15.4% (7.1 to 30.1) | 8.8% |
| slide chains: fastest trace, screen radii per second | 13.0 (9.5 to 16.9) | 14.5 (11.2 to 18.5) | 15.4 (12.3 to 22.5) | 15.1 |

**2-1-2-1 and one-button runs** are where the chart is off the map. PEREK's
beat puts a chord on every quarter and a note on every 8th, and the placement
model, which hears each slot on its own, writes exactly that. The test songs
of rounds 6 and 7 are at the official median for both; nine more seeds of
PEREK have 13 to 37% of their onsets in such runs.

**Where the good run and the bad ones differ** is in the hands, not the
rhythm:

| 2-1-2-1 runs | presses on the other hand's half, per onset | chords with both hands on one half |
|---|---|---|
| 24.3 s, "awkward" (10 onsets) | 0.80 | 5 of 5 |
| 26.6 s, "awkward" (15) | 0.53 | 5 of 7 |
| 90.2 s, "very good" (16, with breaks and a slide) | 0.12 | 2 of 8 |
| official 13, 662 runs: 25 / 50 / 75 / 90% of runs | 0.08 / 0.25 / 0.40 / 0.50 | 0 / 40 / 67 / 100% |

In the disliked runs one hand repeats a button on its own side while the
other comes over to the same side for every chord (4, 2+4, 4, 1+4), and two
beats later the pair moves to the other half. That is the tilt: in the five
seconds from 24 s, 15 presses on the other hand's half and 9 chords with both
hands on one half, where official windows with as many notes have a median of
4 and 1 (98.6th and 99.5th percentile).

**Their idea about recent load is a preference, not what charters do.** For
five-second windows of 28 to 40 onsets at level 13, presses on the other
hand's half (median / 75th / 90th percentile):

| the five seconds before were | calm (under 14 onsets) | busy, hands square | busy and already twisting |
|---|---|---|---|
| | 6 / 8 / 11 | 5 / 8 / 10 | 7 / 10 / 13 |

Official charts that twist keep twisting. The generator holds its charts to
the stricter rule anyway: after a busy stretch over the median, the next
five seconds may not go over the official median either.

**Umiyuri** (ウミユリ配置) is the slide chain of ウミユリ海底譚 MASTER, level 13:
each star is tapped while the slide before it is still waiting or moving,
with a tap in between, the two hands a beat apart. The original is at 120
BPM: a star every 0.50 s, each trace 0.25 s long at 8 to 9.2 radii a second,
and the same two slides over and over. The chain that cost the player 8
points is at 148 BPM, every slide on different buttons, traces of 0.15 s at
12.3 to 15.1 radii a second. It was borrowed at half-measure grain from a
faster-sliding chart and played 16% faster than where it came from. Official
level-13 chains trace at a median of 10.0 radii a second, level-13+ at 11.1.

### What the generator does now

`autochart/ease.py`, in the polish just before the opening is settled; the
lines come from `data/feel_ref.json`, by level.

1. **Thin 2-1-2-1** until its share and longest run are within the official
   90th percentile (9%, 14 onsets; a run with holds and slides in it may be a
   quarter longer). The runs kept are the mixed ones with the squarest hands.
   In the others every second chord loses a note, the one on the weaker beat,
   and the note its neighbours do not repeat.
2. **Vary one-button runs** down to the official 75th percentile (1.6% of
   onsets): 4 4 4 4 becomes 4 4 3 3, or 3 3 4 4, or 4 3 3 4, whichever joins
   its neighbours without making a new run.
3. **Keep the hands on their halves**: in a 2-1-2-1 run over 0.25 presses on
   the other hand's half per onset or 40% same-side chords, and in any five
   seconds over the official 75th percentile for that many notes (the median
   after a busy, twisting stretch), the notes concerned move to their mirror
   place, repeated ones together.
4. **Slow slide chains** to the official median trace speed of the level
   where the time allows: the trace gets longer, on an eighth-of-a-beat grid,
   as long as the hand's jump to its next note does not become the faster
   part. (Changed in round 9: it took the hand's rest.)

Every step is taken only if nothing gets worse: no harder move, no rule
broken, no note hidden, no hand crossed over a hold.

### The chart they played, revised instead of replaced

They said of the recorded part "i really like this part out of every song".
A fresh generation would lose it: the search starts over and stitches
something else. So `python -m autochart.revise` applies the four steps to a
finished chart and leaves the rest note for note. For PEREK that changes 120
of 1,028 notes, 20 of them in the ten seconds after the first drop; the
2-1-2-1 at 87 to 93 s and the circle taps during the slide at 99 to 101 s
are untouched.

| PEREK, level 13 | as played | revised |
|---|---|---|
| notes | 1,028 | 984 |
| onsets in 2-1-2-1 runs | 35.5%, longest 32 | 8.2%, longest 16 (the run they liked) |
| one button four or more times running | 10.0% | 1.1% |
| the five seconds from the drop (24 s): other-half presses, same-side chords | 15, 9 | 2, 2 |
| fastest trace in a slide chain | 15.1 | 11.3 radii a second |
| the umiyuri chain at 103 s: traces | 0.15 s, 12.7 radii a second | 0.20 to 0.25 s, 9.1 |
| level it reads at | 12.86 | 12.92 |
| checker: rows outside the official range | 5 of 44 | 4 of 44 |

Two of the remaining rows outside are on the easy side (the busiest second, close
calls), one is the run they liked (16 onsets against 14), and the fourth is
how usual the note positions are, 2.24 bits a note against a range up to
2.23. That one moved because the thinned chords lose their most expected
notes: the notes that stay are not in stranger places, they are the less
predictable part of the same ones.

Two side effects were looked for, because thinning chords and slowing slides
could both cause them. One hand left to tap alone: runs of presses by one
hand 0.24 s apart or less are no longer than before (longest 9, was 11;
official level-13 median 10, 80% of charts 6 to 19), and the right hand has
twice as many of them as the left. Less rest after a slide: this one is
real. The first measurement said official chains ask the same; it counted a
hand that goes on to trace its next slide as needed, and was wrong (round 9).

### The generator, on songs it had not seen

The fourteen held-out test songs and nine seeds of PEREK, generated again with
the four steps inside the generator (median of charts, 10 to 90% in brackets):

| | official 13 | official 13+ | round 7 | round 8 | PEREK seeds, round 7 | round 8 |
|---|---|---|---|---|---|---|
| onsets in 2-1-2-1 runs, % | 1.5 (0 to 9.0) | 2.2 (0 to 8.6) | 3.7 (0.2 to 9.5) | 4.5 (0 to 7.7) | 24.6 (20.4 to 35.9) | 5.2 (4.7 to 8.3) |
| longest such run, onsets | 7 (0 to 14) | 7 (0 to 15) | 9 (2 to 18) | 9 (0 to 14) | 21 (16 to 25) | 12 (10 to 15) |
| one button four or more times running, % | 0 (0 to 4.5) | 0.6 (0 to 4.7) | 0.9 (0.6 to 2.1) | 0.7 (0 to 1.8) | 6.2 (2.1 to 10.2) | 2.0 (2.0 to 2.4) |
| umiyuri-kind chains: trace, radii a second | 9.7 (6.9 to 13.0) | 10.6 (7.4 to 13.4) | 10.9 (9.4 to 13.4) | 9.4 (8.0 to 10.6) | 9.9 (9.4 to 10.3) | 9.3 (9.0 to 9.9) |
| worst five seconds: presses on the other hand's half | 12 (8 to 16) | 14 (10 to 20) | 10.5 (9 to 14) | 7 (6 to 12) | 12 (8 to 14) | 6 (6 to 7) |
| five-second windows over the official 90% line for tilt, % | 9.5 | 12.9 | 4.0 | 0 | 6.0 | 0 |

So 2-1-2-1 was PEREK's problem, not the generator's in general: the test songs
were at the official level before and still are.

The first pass over these songs showed two faults, both in the generator and
not in the four steps:

- The steps ran after the opening had been settled and could tip it again
  (test song 394: +3.2 bits to -2.5). They now run before it.
- The tuning loop stopped at the first pass that read the right level, even
  when that pass broke a pacing limit and could not be used, and fell back on
  an easier one (test song 522 came out at 12.80). It now looks between the
  two: 13.16.

What the older checks say about the same charts:

| | round 7 | round 8 |
|---|---|---|
| level estimate against the official chart | -0.13 | -0.14 |
| told apart from the official chart (0.5 = cannot) | 0.68 | 0.68 |
| openings that read the right way round | 14 of 14 | 12 of 14 (the other two at 0.00 and -0.01 bits) |
| opening: right hand plays (range) | 49% (41 to 57) | 50% (33 to 58) |
| natural hand is not the comfortable one, per 100 notes (official 6.6) | 5.0 | 4.4 |
| into touches within an 8th and far away (official 6.9%) | 6.7% | 4.1% |
| out of touches within an 8th and far away (official 9.1%) | 3.4% | 2.1% |
| during a hold: notes beyond the holding hand (official 8.3%) | 4.9% | 7.3% |
| slide ends on the hand's own side, hand needed within an 8th (official 2.2%) | 3.4% | 6.8% |
| slide ends far or crossed, hand needed within an 8th (official 2.9%) | 0 | 0 |
| notes no free hand can reach; serious rule problems | 0; 0 | 0; 0 |

Two rows went the wrong way. The slide row is the slower chains; round 9 puts
it right.
The 33% opening is a slow one, nine notes in its first ten seconds, which is
under the ten notes the check on a left-out hand asks for.

Of PEREK's nine new seeds, two read 13.2 and are labelled 13+, the rest 13.
They are outside the official range on 1 to 9 of the 44 checker rows
(official charts: a median of 6). The row they share is on the easy side: a
hand stays on its own half for 87 to 89% of moves, where the official range
ends at 88%.

### Limits

- The four lines are drawn from one player's feedback on one chart. The
  official numbers say where charts in general stand, not what another player
  finds awkward.
- The revised chart has not been played.
- The notes of a slide chain are as dense as before: 4.9 onsets a second in
  the umiyuri part. If that is still too much, the next thing to take out is
  the tap between.
- The 2-1-2-1 limit is the share that nine official charts in ten stay
  under. A song that wants more of it (PEREK does) gets the same limit.

## Round 9: the rest after a slide, and openings that lean left

Two of the player's four standing concerns were not met by round 8, and its
own tables showed it: a hand needed again too soon after a slide, and one
test opening that the left hand played two thirds of.

### An 8th of rest for the hand that traced

`tools/slide_rest_ref.py`, chart by chart: the share of slides after which the
tracing hand has to press a note within an 8th.

| | all slides | in slide chains | other slides |
|---|---|---|---|
| official 13 (30,414 slides) | 1.9% (median chart 0, 90th percentile 5.4) | 1.1% | 2.2% |
| official 13+ (27,442) | 1.9% | 1.1% | 2.3% |
| official 14, 14+ (19,134) | 3.4% | 3.7% | 3.2% |
| round 7, test songs | 1.5% | 1.2% | 1.7% |
| round 8, test songs | 3.1% | **6.7%** | 1.2% |
| PEREK as played | 1.6% (2 slides) | 0 | 2.6% |
| PEREK, round 8 | 4.8% (6 slides) | **8.2%** | 2.6% |
| round 9, test songs | 0.1% | 0.2% | 0.1% |
| PEREK, round 9 | 0 | 0 | 0 |

Round 8 slowed the traces by making them longer, and took the time from the
rest after them. Charters of umiyuri chains do not: they keep the 8th. What
gives is the path. 5 to 8 round the edge is 2.36 screen radii; straight
across it is 1.85, so at the same two 16ths it is a fifth slower. Now:

- `ease.chain_ease` may make a slide longer, or a straight line to the same
  button, but never so long that the 8th after it is lost.
- `ease.hand_rest`, for every slide that still leaves less: a straight line;
  less travel time, as long as the trace stays under the official 75th
  percentile; the plain tap that rushes the hand goes; a straight line to
  another button on the hand's own half, the one nearest its next note; no
  slide, a tap. The first that gives the rest without making a move harder.

On PEREK six slides became straight, one ends elsewhere (60.8 s) and one tap
went: the 16th at 20.98 s, right before the drop, which the hand that had
just traced also had to follow with a star. The fastest trace in its chains
fell from 11.3 to 9.9 radii a second at the same time.

### Openings that lean

The check on a hand left out of the opening asked for ten notes in ten
seconds; a slow song can have nine. It now asks for six, for the left-heavy
case only. And the balance of the opening's notes was held to the official
range, acting under 46% on the right. Official openings are centred (51%),
but the player asked for a slight lean to the right, so it now acts under
50% and aims for 52%.

### Result

The same fourteen songs and nine PEREK seeds, generated again:

| the four concerns | official | round 8 | round 9 |
|---|---|---|---|
| 1. while one hand holds, the other's move is quick and far | 1.8% | 0 | 0 |
| 1. notes beyond the holding hand | 8.3% | 7.3% | 8.4% |
| 2. into touches within an 8th and far away | 6.9% | 4.1% | 6.1% |
| 2. out of touches within an 8th and far away | 9.1% | 2.1% | 3.3% |
| 3. first note goes to the right hand | 83% of charts | 13 of 14 | 14 of 14 (PEREK seeds: 9 of 9) |
| 3. right hand plays, first ten seconds (range over the songs) | 50% (43 to 58) | 50% (33 to 58) | 53% (45 to 67) |
| 3. openings that read the right way round | 64% of charts | 12 of 14 | 12 of 14 |
| 4. tracing hand needed within an 8th after a slide | 1.9% | 3.1% | 0.1% (2 of 1,366) |
| told apart from the official chart (0.5 = cannot) | | 0.68 | 0.68 |

2-1-2-1, one-button runs and tilt stay where round 8 put them. No serious rule
problem in any chart. Thirteen of the fourteen read within 0.2 of the level
aimed at; the other is 0.23 under (a song without fast runs).

The two openings the grader would rather see mirrored are a coin flip (-0.01
bits) and the slow song above (-0.10): its right hand now plays six of the
first nine notes, two of them on the left half, because its mirror image
gives the left hand the same lopsided share.

### Limits

- Everything above is measured. The chart has not been played, and the
  player's hands have twice found what the measurements missed. These numbers
  say that the faults they described are gone by the definitions used here.
- Rest after a slide is now rarer to miss than in official charts (0.1%
  against 1.9%): charters use a rushed hand as difficulty now and then, and
  the generator no longer does.
- Straight lines replace some arcs in fast chains, so those chains are a
  little less varied to look at.

## Round 10: when the player does not use the hands the simulator expects

Every check of the four concerns rests on which hand takes which note. The
simulator is right on about nineteen moments in twenty in the blind video
reads, and on 62% of the slides it taps with one hand and traces with the
other. "PEREK has no rushed slide" therefore meant: none, if the player does
what the simulator does.

### Loose play

`tools/loose_play.py` plays a chart many times. Each time, the notes either
hand could take (a margin under 0.25), and the slides tapped by one hand and
traced by the other, go to the other hand three times in ten, and everything
after follows from that. Per 1000 presses, as the simulator plays it, then the
mean over loose plays, then the worst play in twenty:

| | rushed and far beside a hold | rushed and far into or out of a touch | hand pressed again within an 8th of a slide | no free hand |
|---|---|---|---|---|
| official 13, well liked (60 charts) | 0.7, 0.7, 4.5 | 1.6, 1.8, 9.4 | 3.6, 4.0, 15.2 | 8.1, 8.1, 25.5 |
| PEREK as played | 0, 0, 0 | 0, 0.4, 1.0 | 2.0, 2.4, 2.9 | 0 |
| PEREK, round 9 | 0, 0, 0 | 0, 0.5, 1.0 | 0, 1.1, 3.1 | 0 |
| PEREK, round 10 | 0, 0, 0 | 0, 0, 0 | 0, 0.3, 1.0 | 0 |
| test songs, round 9 | 0, 0, 0 | 0.6, 0.9, 2.5 | 0.2, 1.1, 4.9 | 0 |

Holds are safe whatever the player does. The rest was not: in 57% of plays of
PEREK the right hand took the touch at the bottom centre at 126.3 s and had to
be on button 2 an 8th later, and three slides at 156 to 158 s rushed the hand
if the one that tapped the star traced it too.

The same chart was also played under other hand rules: no star rule, a spare
finger, other settings for holds, for resting hands and for looking ahead at
holds. None of those rushes anything in PEREK. Two do: a player who plans
eight moves ahead gets two rushed slides in the round-9 chart, and one who
nearly always traces with the star's hand four. (In the round-10 chart: one
and two. A ninth setting, tracing every slide a tenth of a second early, makes
a tenth of the notes unreachable in every version and says nothing.)

### What the generator does about it

`ease.either`, last in the polish and in `autochart.revise`: every close call
is tried with the other hand. If that rushes a hand after a slide, or far into
or out of a touch, or beside a hold, the slide gets shorter or straight (the
slower trace of those that help as much), or the touch or tap moves to a place
on its hand's own half, if nothing else gets worse.

`polish.open_turn`: an opening one hand plays most of, where the mirror image
only hands the same share to the other hand, has a stretch of one to five
moments in it turned left to right. Test song 576, which no earlier stage could
help (33% to the right hand in round 8, 67% in round 9), comes to 56%.

The test songs were regenerated with this, but the player's second recording
arrived while they were being graded; the grades are in round 11.

## Round 11: the player's second recording

On 2026-12-15 the player sent 60 seconds of screen recording with nine
comments. The chart in it is the round-8 one (the tap at 20.98 s that round 9
removed is there); in this minute round 9 differs by that tap alone. The
picture runs 0.32 s behind the chart's clock (gold flashes against note times),
so the player's 0:24 is the chart's 23.7 s.

The score counter falls four times, at about 20.0, 26.7, 45.0 and 45.6 s of
video. Each time a slide that travels half a beat (0.2 s) is under way, from its
star to its end, or ended less than half a second before.

### The comments, measured

`tools/video2_ref.py`; medians, official level 13 (108 well-liked charts).

| what the player said | measure | official | PEREK played | PEREK new |
|---|---|---|---|---|
| intro hold spin, holds going up then a tap (0:00, 0:31) | longest run of back-to-back single holds | 3 | 9 | 1 |
| | share of holds in runs of 3 or more | 4% | 22% | 0% |
| slide endings too fast (0:14, 0:40) | slides under 0.25 s | 74% | 75% | 59% |
| the tap that ends the slide should be on the beat (0:43) | slides that end on a beat | 29% | 17% | 36% |
| the second slide catches me off guard (0:17) | second star during another slide's trace, per 100 | 0 | 0.7 | 0 |
| tap at the end of the slide, splash (0:19) | tap on the end button before the arrival | 11% | 12% | 5% |
| | tap beside the end button as it arrives | 7% | 12% | 2% |
| too many taps (0:24 to 0:30, 0:33 to 0:41) | onsets in unbroken runs of eight 8ths or more | 39% | 51% | 37% |
| left hand for everything, then right (0:51, 0:55) | single notes in one-hand blocks of 3 or more | 20% | 37% | 19% |
| | same button twice within an 8th | 13% | 17% | 6% |

Two kinds. PEREK was outside or at the edge of what charters do on the hold
runs, the one-hand blocks and the taps beside a slide's end: faults no earlier
check looked for. On slide length and number of taps it was an ordinary level
13, and the changes follow the player's taste, not the official charts.

The one-hand blocks are partly my doing: the round-8 stage that moves notes to
their hand's own half (against the tilt) took them from 36% to 37%, and the
test songs stood at 26%.

### Which 8ths the song plays

Attack strength at each 8th of the bar (drums low, mid, high, and harmony):
PEREK plays beats 1, 2 and 4 and the last two offbeats; the "and" of beat 1 is
nearly silent (high band 0.15 to 0.45 against 0.9 to 1.2 on the beat). The
chart had a note there 80% of the time in the sections at 0:21 and 0:45.

### Stages (`autochart/flow.py`)

`hold_runs`, `short_holds`, `second_star`, `on_beat`, `breathe`, `share_out`
and `share_spots`, `unsplash`, `natural`, `open_lean`; `FLOW=0` turns them off.
`revise` takes `--keep` (seconds nothing may touch: what the player praised)
and `--calm` (seconds where it goes further than the official charts ask).

What did not work at first:

- Thinning the whole song to four 8ths in a row cost a full level (12.9 to
  11.9). Now only the criticised minute is thinned like that, the rest to the
  official share.
- Laying out the taps by reach alone made the positions odd (2.40 bits a note,
  official charts up to 2.23). Letting the placement model settle every note
  over 2 bits sent them all to buttons 4 and 5; with a line at 3 bits the shapes
  stay varied (2.26).
- Sharing notes evenly took the openings' lean to the right (right hand 53% to
  49%, one song 40%). `open_lean` and a guard in `share_spots` keep it.
- For the intro spin I first wrote hold, tap, hold, tap down both sides: 2.87
  bits a note. The same spin as plain taps is the most usual shape of eight
  tried (1.82).

### The same on the 14 test songs (`data/gen_r41`)

Medians. The stages were written on PEREK; only the rules for openings and for
where streams start were changed after seeing these songs.

| | official 13 | round 9 | round 11 |
|---|---|---|---|
| slides under 0.25 s, % | 74 | 76.79 | 66.80 |
| slides that end on a beat, % | 29 | 21.35 | 33.41 |
| second star during another slide's trace, % | 0 | 1.75 | 0.00 |
| tap on the end button before the arrival, % | 11 | 12.59 | 5.87 |
| tap beside the end button as it arrives, % | 7 | 6.73 | 3.11 |
| longest run of back-to-back single holds | 3 | 2.00 | 2.00 |
| onsets in runs of eight 8ths or more, % | 39 | 57.06 | 39.15 |
| single notes in one-hand blocks of 3 or more, % | 20 | 26.00 | 18.12 |
| same button twice within an 8th, % | 13 | 13.44 | 8.62 |

The four older concerns, round 9 then round 11: rushed and far beside a hold 0%,
0% (official 1.8%); quick and far into a touch 6.1%, 3.4% (6.9%), out of one
3.3%, 3.4% (9.1%); hand needed within an 8th after a slide 0.1%, 0.2% (1.9%).
Openings: the right hand plays 50% or more of every one (lowest before: 45%),
and 14 of 14 read the right way round (12 before).

Worse than round 9: streams start on the right 47% of the time (62% before,
official 58%, range 44 to 75); a first version had it at 41%, so runs now set
off on the right and long ones are cut where that leaves the right hand next.
The charts are a little easier to tell from official ones (0.71 against 0.68
by note). Two level-13 songs read 12.7 to 12.8.

### What this costs, and what is still open

PEREK now reads 12.5. Official level-13 charts read 12.8 to 13.6 (5th
percentile to 90th), so it plays easier than its label. That is the price of
fewer taps and longer slides.

The player has seen the first minute of the round-8 chart only. The stages ran
on the rest of the song by the same rules, without the stronger thinning.

## Round 12: the player's own fingers

The second recording shows touches: a grey dot wherever a finger is on the
glass. `tools/finger_dots.py` turns the dots into contacts and gives each note
one (208 of 247 notes in the minute; a dot under a hit flash is lost, so a note
without one is not a miss). Until now the simulator had never been held against
them.

### What the fingers say about the simulator

- Two fingers down together: 39 pairs, the simulator has two hands in 38. Only
  6 of the 39 are notes struck at different times, so this proves little.
- Holds are kept to the end: let go 0.00 to 0.09 s early (median of 28, with or
  without joining lost dots). The simulator assumed 0.1 s.
- On one button the player's finger was never off the glass for less than
  0.083 s (33 repeats). In the intro hold spin the next finger was mostly down
  after 0.00 to 0.05 s: two hands taking turns around the circle, which crosses
  them. The simulator had one hand do 5-6-7 alone and saw nothing odd.

`HOLD_FREE` is now 0.05. Moments where the player must have used the other
hand fall from 12 to 6; hand-cam reads 519 of 560 right (516 before). Official
reference values barely move and were kept.

### Timing by kind of move (spread around the beat)

| | notes | spread | off by over 0.05 s |
|---|---|---|---|
| all | 208 | 0.040 s | 16% |
| within 0.45 s after a slide | 29 | 0.057 s | 21% |
| while a hold is down | 7 | 0.038 s | 14% |
| within 0.6 s of a touch | 4 | 0.028 s | 0% |

After a slide is where this player is least steady, in line with the score
losses in round 11. Holds and touches are too few here to say anything.

### Charts under the corrected rule

Share of moves that are hard (effort over 0.6); official 13 to 14, well liked.

| | official | round 11 | round 12 | PEREK sent |
|---|---|---|---|---|
| other hand, while one holds | 21% | 4.1% | 6.6% | 0% |
| same hand, straight after a hold | 8.3% | 3.2% | 2.6% | 0% |
| other hand, straight after a hold | 6.7% | 3.5% | 1.2% | 0% |

PEREK rebuilt under the new rule differs in 35 notes and measures the same, so
the file sent in round 11 stands. Presses on the other hand's half in its first
minute: 26 in the chart that was played, 2 now; after 1:00 still about 3 to 4
per 10 s (whole chart 58 per 1000; official median 141).

### Fast runs start on the right again

`share_out` now counts the first note of a fast run also when plain 8ths lead
into it, and `lead_right` mirrors a whole run that starts on the left where
nothing gets harder. On the 14 test songs (`data/gen_r42`): 56% start on the
right (47% in round 11, official 58%). One-hand blocks 18.9% (18.1%), right hand
50% or more of every opening, rushed slides 1 of 1,254. One opening of 14 now
reads better mirrored, narrowly (41st percentile of official charts).

## Round 13: hand switches over the whole song, and a test of the hold rule

### Quick switches to the other side

A press that sends a hand onto the other hand's half in under 0.45 s and over
more than the ring's radius. PEREK as played had 26; round 11 had 21, all after
1:01, because only the criticised minute had been worked on so closely. Two of
them were holds (3:13: right hand on 5, left hand on 7, then 2 and 4).
`flow.stay_home` moves such a tap or hold, with its partner or the tap before
it, to where the hands are, choosing the least unusual way that makes no other
measure worse.

| | official 13 | round 12 | round 13 |
|---|---|---|---|
| PEREK, switches in the song | | 21 | 4 |
| PEREK, per 1000 presses | 56 (27 to 88) | 23 | 4 |
| 14 test songs, median per 1000 notes | | 29 | 11 |
| 14 test songs, highest | | 55 | 16 |

Of PEREK's four, three are in the part the player praised and stay. 20 notes
changed, none before 1:01 and none in the praised parts. Official charts use such
switches far more; holding them this low is the player's taste.

Side effects on the test songs (`data/gen_r44`): fast runs start on the right 54%
of the time (56%), the charts are slightly easier to tell from official ones
(0.72 against 0.70). Everything else is level.

### The hold rule on a video it had not seen

Round 12 changed when a hand may leave a hold (0.05 s before its end, was 0.1),
on the player's own recording. To test it: the well-liked chart where the two
rules disagree most densely is Last Samurai (13+, one of the player's own
examples), 0:40 to 0:57, holds back to back with slides between. A reader who was
not told either prediction read 44 notes from a hand-cam play
(youtube.com/watch?v=wLquyiuHPJA, all perfect; four landmarks agree to 0.01 s).

| hold let go | right |
|---|---|
| 0.2 s early | 26 of 44 |
| 0.1 s early (old rule) | 18 of 44 |
| 0.05 s early (now) | 44 of 44 |

The player swaps hands on every note, also when that sends a hand across, and
lifts off a hold at its written end (`data/video_read_last_samurai.json`). With
the nine earlier plays: 563 of 604 moments.

## Rounds 14 to 17: readability, phrases instead of notes, and a 13+ that stays playable

**What the player said.** Round 13's first minute was "too easy ... like level 12 or 12+". Round 15, played and
recorded (video = chart seconds + 2.89, about 100.65%), was a "huge improvement", with five comments: the basic umiyuri
figure repeated is dull (two places), the crowded part at chart 39-44 is great and reads like a 13.9, a double tap that
comes before its slides start is a wrong cue, and a wide star-tap-slide hop is annoying after a tiring stretch. They asked
for a 13+ again: "more compact but still playable".

**Readability** (`autochart/clear.py`, `tools/clear_ref.py`): slides stacked on one place, stars that appear while the eyes
follow another slide's end, notes hidden by an arm, touches going up and down the same spot. Moves the note that causes the
problem, or turns a star into a tap.

**Whole phrases** (`autochart/rewrite.py`): thin or disliked bars are written from one- and two-bar phrases of well-liked
DX charts of similar tempo (10,551 at 148 BPM, 229 charts), turned to fit the hands that arrive, repeated music getting the
same phrase turned over.

**What makes a 13+** (well-liked official charts, 13+ against 13): 5.55 notes a second against 4.87; 4.18 separate moments
a second against 3.67; busiest five seconds 7.6 against 6.7; chords 27% against 30%; calm stretches the same. So: more
moments, not more chords, and the calm stays calm. Near 148 BPM their 16ths come two or three at a time, mostly with the
hands taking turns.

**Rules from the review** (`autochart/compact.py`), with what official charts do:

| | official | the disliked spots |
|---|---|---|
| chained stars that repeat the figure before | 24% | 100% |
| both buttons of a double star tapped again early | 5% | yes |
| a single star's button tapped again early | 6% (median) | 18% in the first try at round 17 |

`recue` moves such early taps one button aside, `settle` removes jumps of both hands after a busy five seconds, the same hand
twice on a 16th and quick far hand switches; `fill` and `flicks` add notes where the music plays them, and only where nothing
that a player complained about gets worse.

**Round 17, the PEREK they have now:** 1,176 notes, 5.4 a second, 3.9 moments a second, reads 13.05 (round 15: 1,064 notes,
12.43); one readability flag, no rule problems. The two praised parts are note for note the same. It still sits outside the
official range on 13 of the checker's 43 rows, nearly all on the gentle side (hand effort 0.27 against 0.54): the player's
comfort was put first.

**The estimator and this player disagree.** The part they call a 13.9 reads 12.4 when looped. The estimator learned from
charts whose difficulty is in 16ths; dense 8ths with slides on top read low. Their word counts more.

## A song whose tempo moves

Hava Nagila is a live recording: 147 to 157 BPM, a free opening that speeds up from 65 to 130 beats a minute, and five
slowing hits at the end. One fixed BPM strays by up to 0.86 s. `autochart/tempo.py` follows the 8ths (dynamic programming
around a local tempo, then a local straight-line fit), straightens the audio to a steady 154 BPM for charting only, and
writes the real tempo into the chart bar by bar. The notes land within 5 ms of the attacks in every tenth of the song.
It only acts when the followed beat fits at least 2.5 times better than a fixed one: 12 times better here, at most 1.8 times
on 48 steady songs.

It does not follow a speed-up like that opening. `python tools/attacks.py CHART.adx` lists bars whose notes have nothing under
them; that is how the opening, the drum build, the silence before the last hits and eight overfull bars were found and then
written by hand.

## Round 18: notes on the grid that still miss the beat, and trills

**What the player said.** Hava Nagila: perfect, except two slides drawn on one line in opposite directions. PEREK: the added
left-right-left runs are right for a 13+, "but there are some times that feels off and not match the beat"; add trills where
they fit, with something calm before, as in 迷える音色は恋の唄.

**Silent beats** (`autochart/beat.py`). PEREK's groove alternates between two bars; in the second the song leaves beat 3 almost
silent and hits the half beat after it. A slot is quiet when its attack is under 0.33 and under half of a neighbour's.

| | official 13 and 13+ (48 with audio), 10th / 50th / 90th | PEREK 17 (criticised) | Hava Nagila (perfect) | PEREK 18 |
|---|---|---|---|---|
| doubles or slides on quiet slots | 0 / 0 / 5.5% | 19% | 2.4% | 3% |
| single or any notes on quiet slots | 0 / 0 / 19% | 42% | 43% | 36% |
| notes on loud slots | 81 / 87 / 92% | 93% | 96% | 95% |

What is left in PEREK 18 is inside the parts the player asked to keep. That this is what felt off is an inference from these
numbers; the player has not confirmed it.

**16ths.** Ten of PEREK 17's 35 sat on almost nothing. The weakest tenth now has 0.53 under it (0.32 before).

In general the cut is softer: under official charts 0 to 3% of the 16ths (median) sit under 0.30 and 12 to 27% under 0.42. The app
removes the first kind always and the second only past 35% (`beat.floor`). With the strict cut two of the 14 test songs lost 65 and 81
notes and 0.4 of a level; with the soft one the median goes from 13.46 to 13.38 and no song loses more than 0.16. Only PEREK had the silent-beat
problem: 13 of the 14 songs had no double or slide on a quiet slot before the rule.

**Trills** (two buttons taking turns on 16ths, 211 well-liked charts): 85% of 13+ charts have one, median four a chart; five notes
in the middle case; neighbouring buttons 62%, two apart 27%; right hand first 62%. The 16ths under 260 of them hit at 0.47 to 0.71 (middle
half). In 迷える音色 the first trill follows two seconds at 4.0 notes a second in a chart that averages 5.7, then four bars at 8 to 9, then calm.
PEREK has five such places (bars 42, 45, 70, 114, 117; 0.61 to 0.73); their lead-ins are at 3.5 to 5.0 notes a second.

**One line** (`compact.one_line`): official charts do it on 1.2% of slides (median), so it is this player's taste, not a rule of
charting.

## Round 19: holds, touches and slide ends, one moment at a time

Round 18's own edits had put taps within an 8th of touches. Five were taken back.

| PEREK | round 17 (last played) | round 18 | round 19 | official 13+ |
|---|---|---|---|---|
| quick switches into / out of touches | 9 / 9 | 11 / 10 | 9 / 8 | |
| tracing hand needed within 0.25 s after a crossing slide | 18% | 20% | 5% | 52% (median) |
| side touches that fall to the opposite hand | 5 | 5 | 2 (both in a pair beside the centre) | |
| hardest move if every side touch is taken by the hand of its side | 1.32 | 1.32 | 0.58 | |

**Where the hand model is weak.** Split by note in nine hand-cam reads: holds 113 of 114, taps 187 of 191, touches 51 of 72 (corrected in round 20: 70 of 82 once the spare finger is allowed). 14 of
33 misses are in TECHNOPOLIS 2085, where a hand on a centre hold takes the neighbouring touch with a spare finger (PEREK has no such place). Away
from the centre line players used the hand of that side for 55 of 63 touches.

**A tenth read, 迷える音色は恋の唄** (`XvVhhLzcVOA`, read before the answers were printed, by the same reader who built the model, so not an
independent one): 15 of 19. Both hold presses and the centre touch between a star and its slide were right. Three misses are one moment: the
player hit star 7 with the left hand and traced the slide to 3 with the right. Doing that on every crossing slide is hard in all charts
(28 hard moves in PEREK, 52 in Hava Nagila), so nothing was changed for it. All ten reads: 534 of 579.

**In the app.** `compact.touch_side` moves such a touch to the free hand's side (68 to 52 on the 14 songs; the rest are mostly in chords), and
`compact.fill` adds no tap within an 8th of a touch. The rest after crossing slides was already gentler than official (38% against 52%).

## Round 20: an independent read, and where the player lost points

**Correction to round 19.** "Touches only 51 of 72" understated the model. Most of those misses are one arcade habit: a hand on a centre hold
takes the neighbouring touch with a spare finger. With that allowed (`SIM_SPARE=0.4`) the same ten plays give touches 70 of 82 and 551 of 587 in all.
It stays off for charts, because AstroDX is played with one finger per hand.

**An independent read: NightTheater 13+** (`s-17g3rF8ZU`, ALL PERFECT; read blind by a separate reader who was not shown the simulator's answers):
60 of 70, against 92% on the ten plays read by the model's own author. Holds 7 of 8, taps 15 of 18, touches 23 of 28, stars 5 of 6, traces 8 of 8. The brief gave the
camera side wrong (it is on the player's left); the reader noticed, and all answers use the corrected side. One slide both hands share is left out.
All eleven: 594 of 649, with the spare finger 611 of 657, touches 93 of 110.
- A touch off the centre line was taken by the hand of that side 22 times of 25. On the centre line it was split (the model was wrong on two of three).
- A rule "touches close together are one sweep of one hand" was tried: one more moment right of 657, no move changed in PEREK, Hava Nagila or 14 songs. Taken out again.

**What if the other hand takes the touch?** `tools/touch_flip.py` gives every touch to the other hand. It gets hard for 7 of 64 in PEREK (11%), 1 of
36 in Hava Nagila, and 14% in the middle official 13/13+ chart (171 charts, quarter to three quarters 5% to 24%). Two of PEREK's seven were on the centre line, where the
hand is a coin toss, outside the liked parts: song 3:18 E5 -> E4 (0.66 instead of 1.09 with the other hand) and 3:33 E5 -> E7 (clearly the left
hand's side; left goes E8, E7, E6 while the right goes 2, 3, 4). That is all round 20 changes. Song 1:43 E5 is in a liked part and stays.

**Where the player lost points.** `tools/score_drops.py` reads the falling score in a recording. Round 15, whole song (100.65%): 11 drops, six of them
breaks that were only slightly off. The other five: three single taps a little off (song about 0:47-0:50, 0:51, 0:57) and two larger ones at 2:39 and
2:46-2:48, both in chains of slides. None of 79 touches, none of 26 notes played during a hold. The slides just before both larger drops are no longer in
the chart. The 69-second recording of the opening: one tap and one break slightly off, nothing on holds or touches. Points show what was missed, not
what felt awkward, and round 15 is an older chart.

**Notes on the end of crossing slides** (57% in PEREK, official range up to 55%): Hava Nagila, which the player calls perfect charting, has 87%. The other
hand plays them. Left as it is.

## Round 21: slides that pull the hand straight back

**A mistake in round 20.** The touch moved to E4 at song 3:18 sat right beside button 3, where the left hand's slide ended at the same moment. The
touch checks did not see it, because they look at the touching hand only. Fixed here by the slide (5 -> 8 instead of 5 -> 7 -> 3).

**The measure.** `compact.rushed_back`: a slide ends on the other side of the screen and the same hand is needed back on its own side within 0.35 s.

| share of slides | pull the hand straight back | change side |
|---|---|---|
| official 13/13+, well liked (210 charts), 10/25/50/75/90% | 19 / 25 / 32 / 38 / 44 | 60 / 67 / 74 / 79 / 83 |
| Hava Nagila ("perfect charting") | 15 | 71 |
| the app before, middle of 14 songs | 28 | 66 |
| the app with every such slide changed | 4 | 43 |
| the app with the rule as it is now | 15 | 54 |
| PEREK round 17 / 20 / 21 | 14 / 5 / 1 | 45 / 43 / 39 |

So official charts do it a lot and the player asks for less. Changing every one leaves too few slides that cross the screen, hence the limit:
`compact.stay_home` starts with the hand that has the least time and stops at 15% (`RUSHED`). Same star, same timing, another end button. It runs for
levels up to 14, in `generate.py` and `revise.py`. On 14 songs no level moved by more than 0.02 and no check got worse; one song's hardest move fell from 1.57 to 0.74.

**PEREK.** Six spots, all outside the liked parts (song time): 1:51 3->1, 2:30 2->4, 2:40 3 v 1 with the chord before it on 2 and 7 instead of 7 and 8, 3:03 the second
of two slides is a tap, 3:17 5->8. Three taps that sat on the end of a side-changing slide went where the music is weak: 0:49, 2:41, 2:51. Side-changing slides with a
note on their end: 57% -> 50% (official range 18 to 55%). One slide still pulls the hand back, at 0:44 in a liked part. 1,163 notes, estimate 12.52.

**The opening, note by note.** Right hand 6 of the first 11 presses (5 s) and 12 of the first 21 (10 s), no press by the hand of the other side, hardest move 0.17. The mirror image
fits official openings less well over 5 s and over 10 s.

**If the hand model is wrong.** Where either hand could play, the other hand leads to a hard move in 0.7% of cases (official median 4.7%) and never to an impossible one.

## Round 22: taps in unusual places

**Correction.** After round 21 I told the player every check for their four concerns was in the official range. One was not: how unusual the note positions are
(a grader the generator never uses), 2.30 bits a note, official range 1.77 to 2.23. Round 17 had 2.22; the 150 notes new since then read 2.53 against 2.27 for the rest.
Hava Nagila, "perfect charting", reads 2.25, so that was the aim, not the official middle.

**PEREK.** 24 taps outside the liked parts went to a more usual button on the same side: 2.25. Same times, same hands for every note, nothing else worse. Two more
moves were undone by eye: one broke a trill (1:15), one put two notes on one button before a trill (3:06). The checks had not seen either.
Still outside on the hard side: this row (2.25), slides that travel a beat or more 43.8% (up to 43.3), longest chord-single run 16 (15.3).

**In the app.** `flow.natural` ran before the steps that add and move notes; it now runs again after them (`last=True`), leaves trills alone and may not make anything in
`compact._judge` worse. Without that guard it added far jumps on 7 of 14 songs; with it none got worse in any check, and the grader falls by 0.01 to 0.07 on every song.
Seven of the 14 are still over 2.23 (highest 2.39).

## Round 23: the tenth review (2026-12-16), a recording of round 22

Video = chart seconds + 3.40 (found by fitting button flashes; round 22 fits best of rounds 13 to 22).  The player
named nine spots.  What was behind them:

- 1:05 "star too close to the end of the 2 break slide endings": the next star landed exactly as a pair of one-beat slides
  ended.  Official good 13/13+: the next star comes less than a beat after such a pair in 5% of cases; the app did it in
  17-20%.  It was the only such place in PEREK.  Now one beat of air.  Rule: `compact.eyes_free`.
- 0:22, 2:29, 2:35 "sudden fast tempo switch for 2 beats": a lone 16th on a soft hit (0.52-0.66) with no other 16ths around.
  Official: 3.1% of 16ths are alone; round 22 had 19%.  One more like it, at 0:33, was changed unasked.
  Rule: `compact.level_pace` (hit under 0.60, no other 16th within two bars).
- 2:03-2:08 umiyuri, "the 1 tap that goes to a different place": `tools/umi_place.py`, 2188 taps between chained stars in
  well-liked DX charts: the tap is 0 or 1 button from where its own hand was in 88%, on that hand's side in 90%.  Falling's
  grammar is star, neighbour, star button again as the slide starts.  PEREK jumped two and three buttons.  Rewritten with
  the same times.
- 3:10 "start from left": 16th runs on two mirrored buttons now start right (`compact.right_first`).  Official charts are at
  54% right, so this is the player's taste, not official practice.
- 3:16-3:20: one hand alone for five 8ths during the other's slide, then a fast start; a hold with triplets for one hand;
  a tap beside a touch.  `tools/judge_marks.py` reads the GOOD marks: buttons 7 and 6 at 3:18 and 4 at 3:20.

Ending rewritten from 3:14 (bars 118 to 135) on the song's own attacks.  Also eased, because points were lost there:
1:24 (a 1 for the left hand), 2:42 (two off-beat slides, the largest loss of the play) and 3:05 (slide 6 to 2).
Round 23: 1,122 notes, reads 12.42 (round 22: 12.52), no rule problems, bits per note 2.23 (in range), hardest move 0.58.
Outside on the hard side: longest chord-single run 16 (15.3); outside on the gentle side: slides that travel a
beat or more 49% (43.3%).  Not yet played.

Sixteen generated songs: nothing worse but one more pulled-back slide on one song, levels down by at most 0.1.

## Round 24: every lost point of the round-22 play, note by note (2026-12-16)

`tools/loss_map.py` reads the falling counter in every frame and the GREAT / GOOD ring at the buttons: 48 losses up to 3:18
(the counter disappears there).  Round 23 had already changed 18 of those places, round 24 changes 11 more.  Of the rest, two matched the player's
own complaints and two smaller ones looked like them; the beats stay, only buttons and slide shapes change:

- 2:46-2:50 (bars 99-102): six losses in four seconds.  The right hand had to take 8 and the left hand 1, and a slide
  started off the beat.  Now each hand stays on its side.
- 2:18 (bar 83): centre touch, then the far tap 8 an 8th later while the other hand's slide ran underneath: GOOD, late.
  The touch is a tap now and the slide stays on the right.
- 2:16 (bars 81-82): right hand 1 to 3 in an 8th.  1:53 (bar 68): a 16th run that started on the left.
- 0:51 (bars 29-30): a star beside the end of the slide before it: GOOD, early.

Left alone: 19 places, 18 of them 0.2 to 0.3 units (one slightly early or late tap, or a break that was not critical).  The
other is a full miss on the hold 6 at 0:46.9, inside the part the player praised.
1,122 notes, reads 12.42, the same moments as round 23; checks as in round 23.  Not yet played.

## What players enjoy, level by level: the 2026-12-23 rework (Opus 5.6)

The player asked for deeper research on charts that feel nice to play, said newer
findings win over older ones, and asked for all nine songs to be charted again in
a new folder. Where this section disagrees with an older one, this one counts.

### Data
- Votes from diving-fish (`vote_result`, 1,306 songs), pattern tags from dxrating,
  play counts from `chart_stats`. Popularity and votes barely agree (r = .31), so
  `tools/liked.py` joins both: popularity for the level, plus the vote after level
  and fame are taken out.
- Liked at 13/13+: many slides (z +5.8), a pattern you work out by reading (+4.3),
  easy for its number (+3.3), chained slides (+3.2), umiyuri (+2.1).
- Liked at 14/14+: chained slides (+2.3), many slides (+2.3). Disliked: long steady
  beats (-2.5), jacks (-2.1).
- Build of liked charts: shorter bursts, more twin stars, some hand crossing,
  more different slide shapes, longer traces, slides ending on a half or whole
  beat, wide doubles, slightly fewer notes, loud and quiet parts that differ.

### What players write (about 175 pages)
- Japanese: notes that follow a sound or the lyrics, big body motion at a moderate
  speed, a motif shown simply and then grown, spins that land with the music.
  Disliked most: a slide that swallows another star, very fast or crossing trills, an ending
  far above the rest, breaks in odd places, monotony.
- English, Korean, Taiwanese: more swipes, jumps and swing; the same pattern for
  more than 4 bars bores; repeat the movement when the music repeats; rest every
  4 to 8 beats.
- Chinese: even difficulty, natural hand order, one fresh idea, star chains.
  Median notes/breaks: 13 768/32, 13+ 860/39, 14 1000/54, 14+ 1092/76. Same-button
  8ths after a slide misfire from about 145-150 BPM.
- Comfort per level: 13 medium trills and umiyuri are fine, fast trills are not;
  13+ one readable idea at a time; 14 plain streams and wide arm movement; 14+ big
  rotations; 15 a puzzle whose fingering can be found.
- Limits: Reddit, 5ch, X, Tieba, DCinside and Bilibili comments could not be read;
  no Indonesian or Malaysian opinions were found; "fun" often means "scores well";
  most named charts have one opinion each.

### Old rules this replaces
| old rule | now |
|---|---|
| no crossing at all | a little is liked; still none between twin slides in KONSPIRASI, where the player asked |
| hands stay on their own side | wide movement is liked at a moderate speed |
| slow, safe slides | many slides, chains, more shapes |
| twin slides always mirrored | mirrored, parallel and turning twins mixed |
| umiyuri nearly banned | allowed, not repeated |
| hardly any touch or EX | a few touches, EX on fast turns |
| breaks rare | 15 to 25 a minute at 13/13+, on the biggest hits |

What the player said after playing a chart still beats all of this.

### How the nine charts were made
`tools/recharts.py` picks 2 to 4 bar passages of liked official charts by beam
search: accents against the song's hits, density against loudness, liked score,
awkward spots, hands reaching the next passage in time. Music that returns gets the
same passage mirrored. No passage is used in two songs. Parts the player praised are
kept note for note. `tools/finalcheck.py`, `tools/judge.py`, `tools/kon_cross.py`
check the result, `tools/shipnew.py` packs it into `recharted/`.

| chart | label | plays like | notes |
|---|---|---|---|
| PEREK | 13+ | 13.1 | 1,064 |
| Hava Nagila | 13+ | 13.1 | 821 |
| KONSPIRASI | 13+ | 13.3 | 1,218 |
| jeans | 13+ | 13.3 | 970 |
| NACKAL | 13+ | 13.2 | 718 |
| EEEE A | 13 | 13.3 | 475 |
| Levitate | 14 | 13.8 | 835 | 
| girls.exe | 14 (14.3) | 13.8 | 989 |
| Senggol Bacok Rewel Cipok | 15 | 14.8 | 596 |

Popular 13+ charts measure 13.5 to 13.6 on the same scale, so the 13+ songs are at the light end.
None of these has been played yet.

### The preview
(Replaced the same day by AstroDX's own motion, see "The demo" at the end of this file.)
Motion follows MajdataView: note speed `107.25 / (71.4184491 * (s + 0.9975)^-0.9856)`
units a second with the ring at 4.8, so at 7.5 a tap appears 0.49 s before its hit, grows on
the small circle at 1.225 and flies out in the last 0.29 s. A touch shows for 0.47 s and
its petals close in the last 0.37 s. Slide tracks fade in 0.32 s before the star is hit.
Track shapes follow MaiMuriDX (`pp`/`qq` circle 0.462 of the ring, one more turn for
`1pp4` and `1pp5`; `s`/`z` corners at 0.414).

Sources: https://www.diving-fish.com/api/maimaidxprober/vote_result,
https://www.diving-fish.com/api/maimaidxprober/chart_stats, https://dxrating.net/,
https://note.com/halphy/n/n4ef2e39b9a36, https://note.com/siganaiplayer/n/n7e6991e6cc04,
https://note.com/4rtxxx/n/n762c47969e46, https://keionkakimasen.hatenablog.com/entry/2024/12/25/111359,
https://keionkakimasen.hatenadiary.com/entry/2025/05/15/210000,
https://tonevoadventcalendar.hatenablog.com/entry/2023/12/25/204116,
https://tonevoadventcalendar.hatenablog.com/entry/2025/12/20/175959,
https://taka-quee.hatenablog.com/entry/2023/12/10/000519, https://hackmd.io/@penguin71630/maimai-guide,
https://game.watch.impress.co.jp/docs/interview/20121228_580595.html,
https://siamesederp.github.io/MercuryMapper-Tutorial/Charting, https://www.bilibili.com/video/BV1p4421Q722,
https://github.com/LingFeng-bbben/MajdataView, https://github.com/Minepig/MaiMuriDX

## Open problems

- **It errs on the comfortable side.** Generated charts leap and cross less
  than official ones and their hardest moments are easier. Official charts use
  deliberate crossovers and bursts as their difficulty; the generator removes
  what it cannot justify.
- **Rhythm.** Official charts of these levels use 32nds and triplets as
  accents; the placement model cannot place 32nds and finds under half of real
  triplets, so generated charts are built from 8ths and 16ths. The placement
  model hears each slot on its own, which is also why a song with a beat on
  every quarter gets a chord on every quarter (round 8).
- **Songs without fast material cannot reach high levels honestly.** PEREK is
  an 8th-note song at 148 BPM; nine seeds read 12.7 to 13.1, and official
  charts of such songs are level 13 in 101 of 121 cases (round 6). Getting
  higher would have to come from harder patterns rather than more notes, and
  the two official 13+ charts that do it play 7 to 9% of their notes during
  slides (round 7).
- **Slides the simulator cannot call.** It keeps a star's hand for the trace
  on four slides in five and is right on 96% of those; on the fifth, where it
  changes hands, it is right 62% of the time (round 7). A chain of slides
  swept by one hand is the recognisable case.
- **Spare fingers.** Official charts expect a touch, or a touch hold, beside a
  held one to be taken by a spare finger of the holding hand (16 of the 44
  moments the simulator gets wrong). With one finger of each hand that cannot
  be done; generated charts avoid it, and the simulator cannot be used to
  judge official charts on it without `SIM_SPARE`.
- **The level estimate moves by about 0.3 between similar charts**, and by
  0.5 on a song with few fast notes.
- **One player, one chart.** Everything a person has said about playing a
  generated chart comes from PEREK (round 8); the fixes of rounds 8 and 9 have
  not been played.

## Reproducing

```
python tools/research_play.py official     # official ranges -> data/play_stats.json
python tools/cell_hands.py                 # hand comfort of every library phrase
python tools/train_handlm.py feats         # placement-model features (charts + mirror images)
python tools/train_handlm.py fit           # two steering models, one grader, reference numbers
python tools/transition_study.py           # sides, holds, touches, slides without the simulator
python tools/flow_own.py                   # what the tracing hand gets after a slide
python tools/touch_edges.py                # time into and out of touch notes
GEN_DIR=gen_r3 python tools/research_play.py gen 14        # chart held-out songs
python tools/round3_eval.py "round 3=data/gen_r3"          # the round-3 table (also writes data/flow_ref.json)
python tools/video_cues.py <chart id> <video offset> hold  # moments worth checking against a hand-cam video
python -m autochart.check "out/PEREK/maidata.txt"
```

Round 4 (everything is measured with the by-gut simulator; `SIM_BEAM=20`
gives the old one, whose reference files are kept in `data/refs_planned/`):

```
python tools/video_blind.py <chart id> landmarks           # times to align a video by
python tools/video_blind.py <chart id> <video offset>      # the questions, without answers
python tools/hand_fit.py                                   # score data/video_reads.json; "sweep" tries settings
python tools/orient_test.py fit                            # mirror test
python tools/blind_spots.py                                # blind-spot references
python tools/intuitive.py                                  # natural-hand references
GEN_DIR=gen_r11 python tools/research_play.py gen 14       # the 14 held-out songs, final settings
S="round 2=data/gen_hands" T="round 3=data/gen_r3" U="round 4=data/gen_r11"
python tools/round3_eval.py "$S" "$T" "$U" "PEREK r4=out/PEREK/maidata.txt"
python tools/blind_spots.py "$S" "$T" "$U"; python tools/intuitive.py "$S" "$T" "$U"; python tools/orient_test.py "$S" "$T" "$U"
python tools/tell_apart.py data/gen_r11                    # what gives generated charts away
```

Round 5:

```
VB_SET=v3 python tools/video_blind.py <chart id> <offset>  # questions including the forearm ones
python tools/hand_fit.py                                   # five reads; prints the forearm fit when there are answers
python tools/orient_test.py fit                            # mirror test + the generator's handedness model and its grader
python tools/either_hand.py                                # close-call references
python tools/openings.py                                   # opening references
GEN_DIR=gen_r25 python tools/research_play.py gen 14       # the 14 held-out songs, final settings
S="round 2=data/gen_hands" T="round 3=data/gen_r3" U="round 4=data/gen_r11" V="round 5=data/gen_r25"
for t in round3_eval blind_spots intuitive orient_test either_hand openings; do python tools/$t.py "$S" "$T" "$U" "$V" "PEREK r5=out/PEREK/maidata.txt"; done
python tools/tell_apart.py data/gen_r25
SIM_HOLD_LOOK_ALL=1 SIM_HOLD_LOOK=99 python tools/hand_fit.py   # look-ahead on every hold: 67 of 82
```

Round 6 (the simulator no longer looks ahead anywhere; `SIM_HOLD_LOOK=0.8`
gives the round-5 one, whose hold-crossing reference is kept in
`data/refs_holdlook/`):

```
python tools/slow_ref.py                                   # official charts of songs without fast runs
python tools/check_ref.py                                  # how many checker rows official charts are outside
python tools/slide_time_ref.py                             # long slides, notes during slides, centre holds
VB_SET=v4 python tools/video_blind.py <chart id> <offset>  # questions including the centre-hold ones
python tools/hand_fit.py                                   # eight reads
python tools/two_players.py                                # two players on the same chart
GEN_DIR=gen_r29 python tools/research_play.py gen 14       # the 14 held-out songs, final settings (ONLY=id,id picks songs)
V="round 5=data/gen_r25" W="round 6=data/gen_r29" P="PEREK r6=out/PEREK/maidata.txt"
for t in round3_eval blind_spots intuitive orient_test either_hand openings hold_cross slide_ends touch_reach centre_holds slide_time_ref; do python tools/$t.py "$V" "$W" "$P"; done
python tools/tell_apart.py data/gen_r29
SIM_HOLD_LOOK=0.8 python tools/centre_holds.py "$V" "$W"   # what the look-ahead was hiding
SIM_STAR_LIN=0.15 python tools/hand_fit.py                 # the star rule that is switched off: 4 more moments right
```

Round 7 (the star rule is on in the simulator from here; `SIM_STAR_LIN=0`
gives the round-6 one, whose references are kept in `data/refs_starlin0/`):

```
python tools/hand_fit.py                                   # ten reads: 534 of 579; eleven: 594 of 649
SIM_STAR_LIN=0 python tools/hand_fit.py                    # without the star rule: 508
SIM_HOLD_LOOK=0.8 python tools/hand_fit.py                 # with the look-ahead for centre holds: 511
SIM_SPARE=0.4 python tools/hand_fit.py                     # with a spare finger: 533 of 568; eleven reads: 611 of 657
python tools/touch_flip.py out/PEREK/maidata.txt           # every touch by the other hand
python tools/score_drops.py REC.mp4 OUT.png                # where a recording loses points
python tools/slide_hands.py                                # slides tapped with one hand and traced with the other
# every reference that comes from the simulator, rebuilt:
python tools/research_play.py official; python tools/cell_hands.py
for t in round3_eval blind_spots intuitive either_hand openings slide_hands; do REDO=1 python tools/$t.py; done
rm data/hold_cross_ref.json data/slide_ends_ref.json data/touch_reach_ref.json
for t in hold_cross slide_ends touch_reach check_ref; do python tools/$t.py; done
GEN_DIR=gen_r31 python tools/research_play.py gen 14       # the 14 held-out songs, final settings
W="round 6=data/gen_r29" X="round 7=data/gen_r31" P="PEREK r7=out/PEREK/maidata.txt"
for t in round3_eval blind_spots intuitive orient_test either_hand openings hold_cross slide_ends touch_reach centre_holds slide_time_ref slide_hands; do python tools/$t.py "$W" "$X" "$P"; done
python tools/tell_apart.py data/gen_r31
```

`data/gen_r30/` holds the same fourteen songs made with this round's
generator but the round-6 simulator (star rule off), for comparison.

Round 8 (the four pattern stages, `autochart/ease.py`; `EASE=0` switches them
off):

```
REDO=1 python tools/feel.py                                # official charts by level, data/feel_ref.json
python tools/feel.py show out/PEREK/maidata.txt            # one chart's runs, chains and worst five seconds
python -m autochart.revise "out/PEREK"                     # the four stages on a finished chart
GEN_DIR=gen_r36 python tools/research_play.py gen 14       # the 14 held-out songs, final settings
python tools/feel.py "round 7=data/gen_r34" "round 8=data/gen_r36"
python tools/check_ref.py                                  # how many of the 44 checker rows official charts are outside
```

Round 9: the same with `GEN_DIR=gen_r37`, and

```
python tools/slide_rest_ref.py "round 9=data/gen_r37"      # rest after slides, in chains and outside them
```

`data/perek_round7_maidata.txt` is the chart that was played;
`data/perek_round8_maidata.txt` and `data/perek_round9_maidata.txt` are its
revisions, the second being the one exported.

## Sources

- Minepig, "Maimai 无理综述" series (bilibili): judgement
  (opus/970660281077202961), definitions (cv37910324), inner screen
  (cv38210687), multi-press (cv38676190), stacking and tail collision
  (cv38944095)
- MajdataEdit `MuriCheck` and `SyntaxCheck`:
  https://github.com/LingFeng-bbben/MajdataEdit
- MajdataPlay judgement docs: https://docs.majdata.net/en/majdataplay/judgment/tap
- Player hand conventions: https://gamerch.com/maimai/534658
- Hand-cam videos used for the simulator check (YouTube ids): INTERNET OVERDOSE
  MASTER `GhYBurA2sRE`, BULK UP MASTER `tNtw8IMspIE`, 強風オールバック MASTER
  `doMqVO2Pvko`; read blind in round 4: ラグトレイン MASTER `pnKt1-sq2io`,
  エゴロック MASTER `nwfY-YCPN4k`, 噛み係 MASTER `kQqGY2HrjhM` (head-mounted
  camera); in round 5: ラグトレイン MASTER, a second player `0D9NvWV0_-0`,
  リモコン MASTER `BhKyBB6Xoiw`; in round 6: 噛み係 MASTER, a second player
  `h_IOpION8Wk`, 魔ジョ狩リ MASTER `TpZ8obRhYmo` (centre holds), TECHNOPOLIS 2085 MASTER
  `gxlQFVBI4S4` (centre holds)
; in round 7: クロノイデア MASTER `YcOBtqmeEJI` (touch holds near the centre
  line, the test of the star rule)
- The umiyuri arrangement (round 8): https://gamerch.com/maimai/bbs/2/16485

## The demo: how AstroDX plays a song (2026-12-23)
"Watch it played" copies AstroDX instead of MajdataView. Two sources: the scripts AstroDX publishes
(`Scripts/` in github.com/2394425147/astrodx, no licence, so the behaviour is reproduced and no code is
copied) and the player's own AstroDX screen recordings, measured frame by frame (60 fps recording of
2026-12-15; two later ones give the same speed).

| what | value | from |
|---|---|---|
| note speed | 9.8 units a second (ring at 4.8) | recordings: 9.75, 9.75, 10.0 |
| a tap | appears 0.56 s before its hit, grows 0.22 s at radius 1.42, flies 0.34 s | recording |
| slide arrows | fade 0 to 80% over the last 0.2 s before the star is hit, then 100%; one every 0.45 units | script, recording |
| arrows going out | per sensor passed, not one by one | script |
| the star | grows and fades in at the button during the wait, then runs at even speed | script |
| a touch | appears 0.45 s before, full after 0.15 s, petals snap shut in about the last 0.2 s, white frame on the beat | recording |
| hit | orange ring 0.38 to 0.78 units in 0.25 s, 8 small stars; break: two crossing gold rings | recording |
| slide end | yellow JUST arrow for 0.3 s | recording |
| firework | rainbow disc to 4.1 units in 0.3 s, gone after 0.5 s | recording |
| judgement text | turned to face its button; criticals show none with the player's settings | recording |
| middle of the screen | "SSS BORDER" = what can still be lost before 100% (starts at 1.0000%) | recording |
| achievement | tap/touch 1, hold 2, slide 3, break 5, shared out to 100%; plus 1% over the breaks (critical 1, perfect 0.75 or 0.5, great 0.4, good 0.3) | script |
| fast curves (`p`,`q`,`pp`,`qq`,`s`,`z`) | circle 0.383 of the ring; `pp`/`qq` circle 1.2 times that, centre at 0.466 | script |

The recordings do not show the speed setting. The demo takes 9.8 units a second to be setting 7.5, the
number the player asked for, and scales from there; MajdataView's formula would give 12.4 at 7.5.

Added on top of AstroDX: the two fingers, taken from the player simulator (`hands_of` in `app.py`,
`planFingers` in `static/index.html`). They are the simulator's guess, right on about 85 to 90% of the notes
where it was compared with real players. When a hand taps a note exactly as its star leaves another
button, the finger taps first and catches the star on its way.

"Save this playthrough as a video" (`static/film.js`) draws every picture for its own moment, 60 a
second, and `finish_film` in `app.py` adds the song and hit sounds. Measured on a finished file: song and hit sounds
5 ms late (the limiter), hits light up on the first picture after the beat.

Sources: https://github.com/2394425147/astrodx, https://github.com/2394425147/astrodx/releases,
https://wiki.astrodx.com/en/settings-tips, https://hackmd.io/@penguin71630/B1YHVAPnn

## When to go heavy and when to let go (2026-12-23)

The player, about ln(guis·tics): "some parts that is escalating just becomes easier [...] in general get better at when things escalate and when things need to chill", with Break The Speakers MASTER as the example (https://www.youtube.com/watch?v=msP47cjXuaM), "not the pattern but compare the audio".
Measured bar by bar on 235 official charts, 13+ to 14+, whose audio is in `data/audio`. Load = hand work a second: presses, breaks, tracing hands, and presses that follow the last one within 175 ms count extra. Tool: `tools/energy.py`.

### What charters listen to
- **How busy the sound is, not how loud.** New sound arriving (spectral flux) follows the load best: .52 at 13+, .58 at 14, .50 at 14+. High sounds .41 / .53 / .48, loudness .44 / .43 / .35, bass .39 / .39 / .26.
- **Where the song is.** The same sound gets more load late in the song than in the middle.
- With everything together the load of a song it has not seen is foretold at .55 (13+), .64 (14), .55 (14+). The rest is the charter's own choice.

### How load moves (14 and 14+)

| | low / middle / high |
|---|---|
| sound steps up between two phrases of 4 bars: load changes by (share of the song mean) | -0.05 / **+0.33** / +0.87 (10, 50, 90%) |
| sound steps down | -1.10 / **-0.63** / +0.01 (10, 50, 90%) |
| loudest quarter of phrases against the quietest | 1.72 / 2.05 / 2.51 times (quarters) |
| through a build, start to end | 0.60, 0.77, 0.92, 1.02, 1.11 (middle) |
| the 4 bars before a drop, then the 3 after | 1.10, 1.14, 1.14, 1.00, then 0.55, 0.41, 0.41 (middle) |

- In three songs out of four the chart never gets lighter when the sound steps up between phrases.
- Going down is twice as steep as going up: climb over 8 bars, let go within one.

### Break The Speakers (BELiZHEL, 185 BPM, official chart 14+)
- Load follows the highs (.70) and how busy it is (.68), hardly the bass (.11). Bars 16-17 have the strongest bass of the song and 84-87 more than the average; they get 0.8 and 0.6 of the mean: loud but sustained is a rest.
- The heaviest spots are two bars at the very end of a build: bars 38-39 (2.0), 62-63 (1.9), 90-91 (1.8), 96-97 (1.9, the finale). Straight after: 0.5 and then almost nothing, 0.4, 1.5 (it is already the last climb).
- Rests are whole phrases, not single bars: two bars at a time, 40-55 stays under 0.8 and 64-67 at 0.4.
- Heard through the video in the page, nothing downloaded; bar 0 is at 11.07 s of the video. The video may carry the player's own tap sounds, so its .68 and .70 are a little flattered. The rule rests on the 235 clean tracks.

### Rules
1. Before writing, run the wanted load and mark builds, peaks, drops and rests.
2. In a build every 2 bars weigh at least as much as the 2 before. Add in this order: 8ths, pairs on the hits, 16th runs, a spin at the end.
3. The heaviest bar is the last one before the drop. Then cut to about half or less at once, for as long as the sound stays thin.
4. A loud held chord or bass without new hits is a rest. A quieter part full of small hits is not.
5. When the source chart (Cytus, Taiko) is flat where the song climbs, follow the song.
6. Quiet parts take their interest from placement and note type, not from more notes.

`python tools/energy.py check KEY CHART.txt [first bar number]` prints both curves and lists each 2-bar step where the chart goes against the sound; `python tools/energy.py learn` relearns the weights (45 s).
L (`out/L`) was checked too: .76, 2.28 times, no step against the sound; left as it is.

## Technical slides

How authored charts place slides, to guide the slides the composer adds to section-paced charts. Three sources:
the motif library (50,989 simple slides of 1,191 charts, levels 13 to 14.9, one- and two-bar patterns), passages of
six chart videos and a few tutorials read without sound, and what players and charters write.

The library has no BPM, no left or right hand and no compound shapes, so it cannot speak on those. It shows what is
common, not what is fun.

| | authored | added slides before | paced drafts before | paced drafts now |
|---|---|---|---|---|
| same or mirrored route as the slide up to 2 beats before (chance 18%) | 55% | 19% | 39% | 54% |
| straight across the ring | 26% | 10% | 4% | 9% |
| a tap beside the star | 24% | 2% | 18% | 27% |
| ends on a hit | 37% | 60% | 56% | 55% |
| a hit on the star's button as it leaves | 34% | 72% | 73% | 68% |

"Added slides" are only those the composer adds; "paced drafts" are all slides in the seven labelled songs at 13+ and
14, seed 0. "Same or mirrored" counts in the library are for the next slide in the same pattern.

- **What decides a route** is how common it is, then the slide before it, then a slide at the same time. Where the
  next hit falls mostly rules out ending on that button. Carrying on the movement of the taps before the star, and
  chaining the next star from the end button, are near chance, so neither is a rule.
- **Free hand:** a hit at the landing lies on the side the star does not sweep 86% of the time (chance 50%).
- **Groups:** about half of all slides have another star within a beat; 76% of stars sit on a beat.
- **Seen in videos:** a tap that launches the star; loops of a launching tap and the next star on the mirrored
  button ([Umiyuri](https://www.youtube.com/watch?v=9ngvnYT4ydc)); one hand tracing a chain while the other presses
  the stars, closed by a longer arc ([Fantasia](https://www.youtube.com/watch?v=H-3E94u01oY)); stars that keep
  coming back to one button ([Last Kingdom](https://www.youtube.com/watch?v=L5_dcvy49rA)); whole phrases answered in
  mirror ([Fragrance](https://www.youtube.com/watch?v=4rovR-EZctE)).
- **Players write** that slides eating a nearby note are what they dislike most
  ([one example](https://keionkakimasen.hatenadiary.com/entry/2021/01/10/120000)), and that slides which untwist the
  body or launch in time with the taps feel good ([one player](https://note.com/halphy/n/n4ef2e39b9a36)).

Built: route weights, answers, groups, the free hand's side and single slides out of chords
(`composer/src/astrodx/where/slide_style.py`). Not built: whole loops and one-hand chains as patterns of their own.
Landings on a hit barely moved, because at these densities most half-beat landings have one. Two of these
charts have been played since: the amount of slides is fine, the rest is in the next section.

## Follow the music and the hands

2027-01-01. Two section-paced charts, Aoi - βlαnoir (14) and FORTALiCE (13+), were played. Verdict: the amount of slides
is fine, but "too hectic, quiet parts become dense and peak parts are sometimes empty, notes feel too random and
unplayable". Every average had been inside the official range. What was behind it:

- **The notes were late.** The section analyzer's start time sat 46 ms behind the music in FORTALiCE and 20 ms in Aoi
  (47 and 40 ms in Aragami and Versus; Verflucht, Manic and OiL were within 7). librosa centred frames that were
  centred already, and the structure models' downbeats, tens of milliseconds off, replaced the beat found from the
  attacks. On a shifted grid plain eighths also look like triplets, so 29% of FORTALiCE's bars mixed triplets and
  sixteenths.
- **A label set the density of every bar under it.** A build that drops to near silence stayed full.
- **Nothing preferred a run a hand can follow.** Rolls chosen from the library were later broken by moving a tap onto
  a star's button.

What authored charts do (motif library, levels 13+ to 14+, three quick single hits in even time, and 1,163 charts for
the bars):

| | authored | the charts that were played | now |
|---|---|---|---|
| bars mixing triplets and sixteenths | about 0% | 15% | 0% |
| rolls on to the next button | 21-30% | 8% | 19% |
| turns to a third button and uneven leaps | 31-38% | 54% | 36% |
| bar hits against the attacks heard in the bar (rank correlation) | | 0.59 | 0.66 |
| bar hits against loudness | | 0.58 | 0.67 |
| hits in the fullest quiet bar | | 6 | 4 |

The last two columns are means of the seven labelled songs at 13+ and 14, seed 0. A quiet bar here has under half the
loudness and half the attacks of the song.

Built:

- Start times are measured at the attacks. The models say which beat starts a bar, the attacks say when. A start time
  15 ms or more off the music is reported. The four label files were moved by the measured error.
- A bar's sound shapes its section's share, within limits; the hits a quiet bar gives up are dropped. A bar takes at
  most 1.2 times its share when the climax is full, so quiet parts of slow songs stay quiet.
- One feel per phrase, straight or triplet, and much the same rhythm in its bars.
- Patterns are weighed by how their quick hits move; long rolls, worn-out patterns and slides that would be lost cost.
- Light beats get half of their own section's share, not a flat 0.4, so they are never a hole in a peak.
- A star whose button is hit again within 0.125 s becomes a tap.

Still open: fewer full rests than most authored charts of 13+ (FORTALiCE goes 51 s without one, authored 16 to 30),
which follows from keeping peaks full. The peak to quiet ratio is above the authored 1.7 to 2.5 in most songs (up to
3.4). These charts were played next: still not enough, see [Rests and hand-overs](#rests-and-hand-overs).

## Rests and hand-overs

2027-01-01. Verdict on the charts above: "still not enough, not every beat needs to have notes, know when to rest", and
the start and end of a pattern should lead into the next. A slide may end at button 6 with the right hand if the next
pattern starts so that the right hand belongs there.

### What authored charts and players do

Two-bar rhythms of the motif library, straight sixteenths:

- About one beat in six has no hit on the beat: 8 to 9% are empty and 8 to 9% are hit off the beat only. Ours: 4 to 7%.
- Notes bunch into runs and then stop. At level 14, 44% of gaps are sixteenths (ours 33%).
- At 6 to 8 hits a bar, one two-bar window in four holds a whole beat of silence. Eight beats alike are 4% of windows.

Six hand-cam videos at 13 to 14, and shorter looks at two more, stepped through by eye, 17 transitions noted:

- A slide that ended crossed was followed by that hand's next slide from about the same button, leading home, or by
  0.65 s or more without a note for that hand. None was followed by a quick tap on the far side.
- One hand resting on a hold while the other walks is much more common than both hands resting. Both rest at the ends of
  phrases, for half a beat to a beat, and not at every one.

### Built

- `when/rhythms.py` takes whole two-bar rhythms from charts near the level, in place of positions one by one. A rhythm
  is chosen for how it sits on the attacks, how near it comes to the hits each bar asks for, how common it is, whether
  the phrase has played it, and its shape: bare beats and a breath at the end of a phrase count for it, eight equal
  beats and stray bursts against it. Bars that ask for very different numbers of hits do not share a rhythm.
- Paced charts aim at 0.9 of the average notes per second of their level. Very dense bars come out up to a tenth short of
  their share on top of that, which was left alone because the charts were called hectic twice.
- `where/layout.py` weighs whole hand-overs when it turns and mirrors a pattern: the time a move needs against the time
  there is, whose half the button is on, and whether the arms cross. A slide may end on the far side at no cost; what
  costs is a hit for that hand in the next 0.65 s that is not a slide from there, or the other hand reaching past it.
  Added slides choose among the first four authored routes by the same cost.

### Measured

Eleven of the fourteen labelled charts (seven songs at 13+, four at 14; Manic, OiL and Verflucht 14 were not remade),
seed 0. Hands are those of the simulated player in `autochart/`.

| | before | now | authored |
|---|---|---|---|
| joins between patterns with arms crossed | 9.9% | 7.6% | 3.7% |
| joins more unusual than nine in ten authored ones | 14.3% | 10.5% | 10% |
| slides ending deep on the far side | 27% | 21% | 19% |
| quick press on the far side after such a slide | 24% | 25% | 27-29% (none in the videos) |
| empty beats, 13+ / 14 | 7% / 4% | 17% / 12% | 9% / 8% |
| beats hit off the beat only (`..x.`), 13+ / 14 | 0.1% / 0.1% | 11% / 6% | 8% / 7% |
| longest stretch without a rest, FORTALiCE 13+ | 51 s | 20 s | 16-30 s |

The authored hand figures are estimates: the library stores patterns turned one by one, so 814 chains of overlapping
patterns were put back together and given one rotation each.

Still open:

- Crossed arms at joins are still twice as common as in authored charts. In a test with fixed rhythms they fell to 6.0%.
- After a slide that ends deep, the other hand reaches past its own half as often as before: 57 times in about 600
  slides in the test with fixed rhythms.
- Six hits in the eleven charts land on a button a slide has just swept over (one in Aoi 14, none in FORTALiCE 13+).
  The charts before had one in fourteen.
- Level 14 charts are now estimated at 13.4 to 13.6 and 13+ at 13.1 to 13.5. They are lighter than their label.
- Level 14 has 29% of gaps in sixteenths against 44%: runs are still rarer than in authored charts.
- Nobody has played these charts yet.

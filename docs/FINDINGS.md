# What makes a chart good: both projects' findings, side by side

The composer (`composer/`) and the autochart engine (`autochart/`) were built separately, from different charts, by
different methods. Where they reach the same number, it can be trusted more than either alone. Where they differ, the
table says which one has been in front of a player.

Sources: the composer's figures are from its code and the [README](../README.md); the engine's are from
[RESEARCH.md](RESEARCH.md), measured on 1,372 charts of level 13 to 15, on 235 of them together with their audio, and on
one person's comments and recordings after playing generated charts on AstroDX.

## Where they agree

| Topic | Composer | Autochart engine |
|---|---|---|
| Notes per second at 14 | 6.7, the average of authored Master charts | 6.6 in the middle chart of 197 (half of them 6.1 to 7.2) |
| Quiet parts must be much lighter | targets: low 0.5, high 1.0, peak 1.4 of the base density | the loudest quarter of a chart carries 1.7 to 2.5 times the load of the quietest |
| Builds ramp up | density 0.75 to 1.15 through a build | load 0.60 to 1.11 through a build, steeper than the composer's |
| Pairs | at most 27% of hit times | 23% of moments at 14, 26% at 13+ (middle charts) |
| Holds | about 10% of the hits | 7% of the notes |
| Patterns run in phrases | patterns change on four-bar lines | a phrase runs on until the music changes, and returns with it; the same pattern for more than four bars bores |
| Hands need time after a slide | half a beat clear around the landing pad up to 160 BPM, one beat above | the tracing hand gets a full beat after 40% of slides, and less than an 8th after only 2% |
| Slide pairs do not cross | never | not between twin slides; crossing hands now and then is liked |
| One button again and again | runs capped at 6 | four or more in a row are 1.6% of moments or less; never twice within 160 ms for this player |
| The music decides | attacks and subdivisions of the audio place the hits | charters follow how much new sound arrives (.50 to .58) more than how loud it is (.35 to .44) |

## Where they differ, or only one side looked

| Topic | What was found | Used by |
|---|---|---|
| Loud is not busy | A held chord or a loud bass without new hits is a rest; a quieter part full of small hits is not. | engine; the composer's `break` and `low` tiers start from volume |
| Before and after a drop | The heaviest bar is the last one before the drop (1.14 of the song's mean), then load halves at once (0.55, 0.41). | engine |
| Rests | The longest stretch without a light two seconds is about 25 s in popular 13+ charts and about 40 s in popular 14s. | engine; see the comparison below |
| Tapping a waiting star's button | Filler, and disliked in long runs. Tap it again only as its slide starts. | engine |
| Transfer spins | A spin with a pair right after it forces the other hand to take over. In the middle 14+ chart 38% of spins do it; the player wants few. | engine |
| Which pattern on which sound | A ringing crash: breaks and two stars (3 times as often as usual). Snare: stars and pairs. Kick alone: runs. The quietest quarter: touches and holds. Pitch does not choose the button. | engine |
| Which hand | Players take each note with the hand that is easiest right now, without planning ahead: this explains 516 of 560 moments in hand-cam videos. The right hand leads openings. | engine |
| Song sections | Two of three bars are named as a person would name them. Low, mid, high and peak shift from song to song. | composer |
| Section starts | Finding them caps agreement at 81% even with perfect names. | composer |
| Straight or triplet | One beat holds sixteenths or triplets, never both. | composer |
| Harder patterns raise the level | Patterns from charts at most 0.3 levels above the target, phrases at most 0.5 below. | composer |
| A chart cannot always reach a level | A song without fast runs comes out near 13 unless notes are invented that nothing in the music plays. | engine |

## The composer's drafts under the engine's checks

Five songs, 2026-12-24, one draft each: `compose` with automatic timing, seed 0, its trained timing model and a pattern
library mined from the engine's charts, without sections. Reference: official charts are outside four or five ranges.

| Song | Notes | Plays like | Follows the music | Loudest ÷ quietest quarter | Longest time without a light 2 s | Measures outside | Serious rule problems |
|---|---|---|---|---|---|---|---|
| 1 (13+) | 1064 | 13.5 | 0.77 | 4.43× | 50 s | 8 of 41 | 0 |
| 2 (14) | 1023 | 13.6 | 0.33 | 1.18× | 68 s | 7 of 41 | 1 |
| 3 (13+) | 749 | 13.4 | 0.76 | 2.33× | 42 s | 12 of 40 | 3 |
| 4 (14) | 880 | 14.1 | 0.70 | 2.95× | 91 s | 11 of 40 | 2 |
| 5 (13+) | 1422 | 13.7 | 0.77 | 1.79× | 51 s | 10 of 40 | 7 |

What the drafts do well: four of the five follow the music at least as closely as official charts do (.47 to .68 in the
middle half of 14 and above; on song 2 a chart made by hand reached only .37 as well), they play close to the level asked
for, and at most seven notes in a chart break a rule. What stands out in all five is **rest**: 42 to 91 seconds pass
without a light moment, where popular charts of the same level and tempo stay at 24 to 42. All five also have fewer
slides a minute than those charts (16 to 28 against 36 to 49). Pacing by sections may well help with the first; it was
not tried here, because the models it needs were not installed.

This compares measurements, not enjoyment: none of these five drafts has been played.

## What a player said

From one person's comments after playing the engine's charts. They counted for more than any measurement.

- Too many taps without a break is what makes a chart feel over its level, not speed for a moment.
- A chart may not get easier while the song escalates, and has to let go when it calms down.
- Chord, single, chord, single in plain 8ths for bars on end is dull. Official 13s keep it under 9% of their moments.
- Every section should have its own idea, and the idea comes back when the music does.
- Slides are welcome when they end on the beat and leave the hand somewhere useful.
- Endings may be the hardest part, if the last hit lands with the song.

After playing two section-paced charts of the composer (2027-01-01): the amount of slides was fine, but the charts were
"too hectic", quiet parts dense, peaks sometimes empty, and notes "too random and unplayable". Every measure in the
table above had been inside the official range. What was behind it, and what changed, is in
[RESEARCH.md](RESEARCH.md#follow-the-music-and-the-hands).

On the next version, the same day: "still not enough". Not every beat needs a note; a chart has to know when to rest.
The end of each pattern has to lead into the next: a slide that leaves the right hand on the left half is fine when the
next pattern starts with that hand there. See [Rests and hand-overs](RESEARCH.md#rests-and-hand-overs).

## Open questions

- Apart from what play counts and votes say, "liked" and "disliked" here mean one player's opinion. Comments from more
  players would be worth more than more measurements.
- The engine's two level estimates disagree by up to three quarters of a level on some charts. `plays_like` learned from
  players' scores, `estimate` from the printed levels.
- Section names from the composer and the engine's load curve describe the same thing. Feeding the curve into the
  section tiers is worth trying: it needs no labelled songs, which is what the analyzer ran out of.
